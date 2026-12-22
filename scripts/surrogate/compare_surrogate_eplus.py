"""Paired closed-loop comparison of the EnergyPlus and surrogate environments.

Both environments are run with the same controller, weather (same seed, so the same
Ornstein-Uhlenbeck noise) and setpoint sequence. EnergyPlus runs the whole episode first; the
surrogate environment then starts from the EnergyPlus rows of the first day (initial history) and
is driven in closed loop by the controller from the second day on. The script prints error
metrics of the surrogate trajectory and episode totals (energy, comfort, reward) of both.

Examples:
    python scripts/surrogate/compare_surrogate_eplus.py --case 2 --controller rule --seed 7
    python scripts/surrogate/compare_surrogate_eplus.py --case 1 --controller sb3 \
        --model best_model.zip --algorithm PPO --setpoint-probability 0
"""

import argparse
import json
import time
from typing import Any, Callable, Dict, List, Optional

import gymnasium as gym
import numpy as np

import sinergym  # noqa: F401  (registers the environments)
from sinergym.utils.common import import_from_path
from sinergym.utils.wrappers import (
    DatetimeWrapper,
    NormalizeAction,
    NormalizeObservation,
    ReduceObservationWrapper,
)

ZONES = ['living', 'kitchen', 'bed1', 'bed2', 'bed3']
TEMPERATURES = [f'air_temperature_{z}' for z in ZONES]
SETPOINTS = [f'heating_setpoint_{z}' for z in ZONES]
FLOWS = [f'flow_rate_{z}' for z in ZONES]
COMPARED = (
    TEMPERATURES
    + [f'air_humidity_{z}' for z in ZONES]
    + [
        'heat_source_load_side_outlet_temp',
        'heat_source_load_side_inlet_temp',
        'heat_source_electricity_rate',
    ]
    + FLOWS
)
EXACT = [
    'month',
    'day_of_month',
    'hour',
    'outdoor_temperature',
    'outdoor_humidity',
    'wind_speed',
    'wind_direction',
    'diffuse_solar_radiation',
    'direct_solar_radiation',
] + SETPOINTS


# ---------------------------------------------------------------------------- #
#                                  Controllers                                 #
# ---------------------------------------------------------------------------- #


def rule_controller(env: gym.Env) -> Callable[[Dict[str, float]], np.ndarray]:
    """Valve open (maximum flow) when the zone is below its setpoint; supply water temperature
    from an outdoor reset curve."""
    base = env.unwrapped
    space = base.action_space

    def act(obs: Dict[str, float]) -> np.ndarray:
        action = []
        for i, name in enumerate(base.action_variables):
            if name == 'water_temperature':
                action.append(
                    np.clip(32.0 - 0.7 * obs['outdoor_temperature'], 25.0, 45.0)
                )
            else:
                zone = name.replace('flow_rate_', '')
                below = obs[f'air_temperature_{zone}'] < obs[f'heating_setpoint_{zone}']
                action.append(space.high[i] if below else 0.0)
        return np.asarray(action, dtype=np.float32)

    return act


def random_walk_controller(
    env: gym.Env, seed: int, sigma: float = 0.1
) -> Callable[[Dict[str, float]], np.ndarray]:
    """Bounded random walk in the normalized action space (smooth exploratory policy)."""
    space = env.unwrapped.action_space
    rng = np.random.default_rng(seed)
    state = {'u': rng.uniform(-1, 1, space.shape)}

    def act(obs: Dict[str, float]) -> np.ndarray:
        state['u'] = np.clip(state['u'] + rng.normal(0, sigma, space.shape), -1, 1)
        return (space.low + (state['u'] + 1) / 2 * (space.high - space.low)).astype(
            np.float32
        )

    return act


def agent_env(env: gym.Env, keep: List[str], mean=None, var=None) -> gym.Env:
    """Wrappers of a Sinergym agent: datetime encoding, observation reduced to `keep`,
    observation normalization and action normalization."""
    env = DatetimeWrapper(env)
    variables = env.get_wrapper_attr('observation_variables')
    env = ReduceObservationWrapper(
        env, obs_reduction=[v for v in variables if v not in keep]
    )
    assert env.get_wrapper_attr('observation_variables') == keep
    env = NormalizeObservation(env, mean=mean, var=var)
    if mean is not None:
        env.deactivate_update()
    return NormalizeAction(env)


# ---------------------------------------------------------------------------- #
#                                   Episodes                                   #
# ---------------------------------------------------------------------------- #


def setpoint_schedule(n_rows: int, probability: float, seed: int) -> np.ndarray:
    """Setpoints of each row: each zone changes with `probability` to U(19, 21) (paper)."""
    rng = np.random.default_rng(seed + 1000)
    sp = np.full((n_rows, len(ZONES)), 20.0)
    for r in range(2, n_rows):
        change = rng.random(len(ZONES)) < probability
        sp[r] = np.where(
            change, np.round(rng.uniform(19, 21, len(ZONES)), 2), sp[r - 1]
        )
    return sp


def run(
    env: gym.Env,
    policy: Callable,
    sp: np.ndarray,
    first_row: int,
    reset_options: Optional[Dict[str, Any]],
    seed: int,
    max_steps: Optional[int],
) -> Dict[str, Any]:
    """Run an episode recording the raw observations (rows `first_row` - 1 to the last row
    of the run period)."""
    base = env.unwrapped
    obs, info = env.reset(seed=seed, options=reset_options)
    rows, infos, rewards = [dict(base.last_obs)], [info], [np.nan]
    row = first_row - 1
    base.update_context(sp[row + 1])
    last_row = len(sp) - 1
    done, t0 = False, time.time()
    while not done and row < last_row:
        action = policy(obs, base.last_obs)
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        row += 1
        rows.append(dict(base.last_obs))
        infos.append(info)
        rewards.append(reward)
        if row + 1 < len(sp):
            base.update_context(sp[row + 1])
        if max_steps and len(rows) > max_steps:
            break
    names = list(rows[0])
    return {
        'names': names,
        'obs': np.array([[r[n] for n in names] for r in rows]),
        'infos': infos,
        'rewards': np.array(rewards),
        'seconds': time.time() - t0,
    }


def history_from_eplus(eplus: Dict[str, Any], columns: List[str], n: int) -> np.ndarray:
    ix = eplus['names'].index
    hour = eplus['obs'][:n, ix('hour')]
    history = np.zeros((n, len(columns)))
    for j, c in enumerate(columns):
        if c == 'hour_cos':
            history[:, j] = np.cos(2 * np.pi * hour / 24)
        elif c == 'hour_sin':
            history[:, j] = np.sin(2 * np.pi * hour / 24)
        else:
            history[:, j] = eplus['obs'][:n, ix(c)]
    return history


def totals(
    run_data: Dict[str, Any], rows: slice, step_hours: float
) -> Dict[str, float]:
    ix = run_data['names'].index
    obs = run_data['obs'][rows]
    elec = obs[:, ix('heat_source_electricity_rate')]
    temps = obs[:, [ix(c) for c in TEMPERATURES]]
    sps = obs[:, [ix(c) for c in SETPOINTS]]
    dev = np.abs(temps - sps)
    return {
        'energy_kWh': float(elec.sum() * step_hours / 1000),
        'degree_hours_outside_band': float(np.maximum(dev - 1.0, 0).sum() * step_hours),
        'comfort_violation_%': float(100 * (dev > 1.0).mean()),
        'mean_temperature': float(temps.mean()),
        'return': float(np.nansum(run_data['rewards'][rows])),
    }


# ---------------------------------------------------------------------------- #
#                                     Main                                     #
# ---------------------------------------------------------------------------- #


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--case', type=int, choices=[1, 2, 3], default=2)
    ap.add_argument('--deterministic-weather', action='store_true')
    ap.add_argument(
        '--controller', choices=['rule', 'random_walk', 'sb3'], default='rule'
    )
    ap.add_argument('--model', help='SB3 model (.zip) for --controller sb3')
    ap.add_argument('--algorithm', default='PPO', help='SB3/sb3_contrib algorithm name')
    ap.add_argument(
        '--mean',
        help='mean.txt of the agent observation normalization (30 or all E+ values)',
    )
    ap.add_argument(
        '--var',
        help='var.txt of the agent observation normalization (30 or all E+ values)',
    )
    ap.add_argument('--seed', type=int, default=7)
    ap.add_argument('--setpoint-probability', type=float, default=0.05)
    ap.add_argument('--steps', type=int, default=None, help='limit of surrogate steps')
    ap.add_argument('--out', help='save both trajectories (.npz)')
    args = ap.parse_args()

    suffix = (
        'continuous-v1' if args.deterministic_weather else 'continuous-stochastic-v1'
    )
    eplus_id = f'Eplus-radiant_case{args.case}_heating-stockholm-{suffix}'
    surrogate_id = f'Surrogate-radiant_case{args.case}_heating-stockholm-{suffix}'
    eplus_env = gym.make(eplus_id)
    surrogate_env = gym.make(surrogate_id)
    surrogate = surrogate_env.unwrapped
    first_row = surrogate._first_row
    n_rows = eplus_env.unwrapped.timestep_per_episode
    sp = setpoint_schedule(n_rows, args.setpoint_probability, args.seed)

    if args.controller == 'sb3':
        algorithm = import_from_path(
            f'stable_baselines3:{args.algorithm}'
            if args.algorithm in ('PPO', 'SAC', 'TD3', 'A2C', 'DDPG', 'DQN')
            else f'sb3_contrib:{args.algorithm}'
        )
        model = algorithm.load(args.model, device='cpu')
        keep = [
            v
            for v in DatetimeWrapper(surrogate_env).get_wrapper_attr(
                'observation_variables'
            )
            if v not in FLOWS + ['water_temperature']
        ]
        mean = np.loadtxt(args.mean) if args.mean else None
        var = np.loadtxt(args.var) if args.var else None
        if mean is not None and len(mean) != len(keep):
            # Statistics of the whole EnergyPlus observation (NormalizeObservation before
            # ReduceObservationWrapper, as in the training examples): keep the 30 variables
            full = DatetimeWrapper(eplus_env).get_wrapper_attr('observation_variables')
            if len(mean) != len(full):
                raise ValueError(
                    f'--mean/--var must have {len(keep)} or {len(full)} values, '
                    f'got {len(mean)}.'
                )
            index = [full.index(v) for v in keep]
            mean, var = mean[index], var[index]
        if mean is None:
            # Normalization statistics are not stored in the SB3 model: estimate them with an
            # EnergyPlus episode controlled by the agent (running statistics), then freeze.
            print('Estimating observation normalization with an EnergyPlus episode...')
            calib = agent_env(gym.make(eplus_id), keep)
            obs, _ = calib.reset(seed=args.seed + 1)
            done = False
            while not done:
                obs, _, term, trunc, _ = calib.step(
                    model.predict(obs, deterministic=True)[0]
                )
                done = term or trunc
            mean, var = calib.get_wrapper_attr('mean'), calib.get_wrapper_attr('var')
            calib.close()
        eplus_run_env = agent_env(eplus_env, keep, mean, var)
        surrogate_run_env = agent_env(surrogate_env, keep, mean, var)

        def policy(obs, raw):
            return model.predict(obs, deterministic=True)[0]

        eplus_policy = surrogate_policy = policy
    else:
        eplus_run_env, surrogate_run_env = eplus_env, surrogate_env
        if args.controller == 'rule':
            act = rule_controller(eplus_env)
        else:
            act = random_walk_controller(eplus_env, args.seed)
            act_s = random_walk_controller(eplus_env, args.seed)
        eplus_policy = lambda obs, raw: act(raw)  # noqa: E731
        surrogate_policy = (
            eplus_policy
            if args.controller == 'rule'
            else (lambda obs, raw: act_s(raw))  # noqa: E731
        )

    # --------------------------------- EnergyPlus -------------------------------- #
    print(f'Running {eplus_id}...')
    eplus = run(eplus_run_env, eplus_policy, sp, 1, None, args.seed, None)
    print(f'  {len(eplus["obs"])} rows in {eplus["seconds"]:.1f} s')

    # ---------------------------------- Surrogate -------------------------------- #
    if args.controller == 'random_walk':
        # Same action sequence: skip the actions EnergyPlus used before the first row
        for _ in range(first_row - 1):
            act_s(None)
    history = history_from_eplus(eplus, surrogate.surrogate.columns, first_row)
    options = {
        'initial_history': history,
        'initial_context': [float(v) for v in sp[first_row - 1]],
        'weather_variability': surrogate.default_options.get('weather_variability'),
    }
    print(f'Running {surrogate_id}...')
    sur = run(
        surrogate_run_env,
        surrogate_policy,
        sp,
        first_row,
        options,
        args.seed,
        args.steps,
    )
    print(f'  {len(sur["obs"])} rows in {sur["seconds"]:.1f} s')

    # ---------------------------------- Metrics ---------------------------------- #
    n = len(sur['obs'])
    e_rows = slice(first_row - 1, first_row - 1 + n)
    e_obs = eplus['obs'][e_rows]
    e_ix, s_ix = eplus['names'].index, sur['names'].index
    # Exogenous variables must match (the last row is left out: EnergyPlus does not apply a
    # context update in the last timestep of the run period)
    exact = {
        c: float(np.abs(e_obs[:-1, e_ix(c)] - sur['obs'][:-1, s_ix(c)]).max())
        for c in EXACT
        if c in sur['names']
    }
    rain_e = np.array([i.get('is_raining', False) for i in eplus['infos'][e_rows]])
    rain_s = np.array([i.get('is_raining', False) for i in sur['infos']])
    print(
        f'\nRows compared: {first_row} ... {first_row + n - 2} ({n - 1} surrogate steps)'
    )
    print(
        f'Max |EnergyPlus - surrogate env| of exogenous variables: {max(exact.values()):.2e}'
    )
    print(f'is_raining mismatches: {int((rain_e != rain_s).sum())} / {n}')
    print(f'\n{"variable":<36}{"RMSE":>10}{"bias":>10}{"E+ mean":>10}{"sur mean":>10}')
    metrics = {}
    for c in COMPARED:
        e, s = e_obs[1:, e_ix(c)], sur['obs'][1:, s_ix(c)]
        metrics[c] = {
            'rmse': float(np.sqrt(np.mean((s - e) ** 2))),
            'bias': float(np.mean(s - e)),
        }
        print(
            f'{c:<36}{metrics[c]["rmse"]:>10.4f}{metrics[c]["bias"]:>10.4f}'
            f'{e.mean():>10.4f}{s.mean():>10.4f}'
        )
    step_hours = 1 / eplus_env.unwrapped.runperiod['n_steps_per_hour']
    rows = slice(1, n)
    t_e = totals(
        {**eplus, 'obs': e_obs, 'rewards': eplus['rewards'][e_rows]}, rows, step_hours
    )
    t_s = totals(sur, rows, step_hours)
    print(f'\n{"episode totals":<36}{"E+":>12}{"surrogate":>12}{"diff %":>9}')
    for k in t_e:
        diff = 100 * (t_s[k] - t_e[k]) / abs(t_e[k]) if t_e[k] else float('nan')
        print(f'{k:<36}{t_e[k]:>12.2f}{t_s[k]:>12.2f}{diff:>9.1f}')
    ood = sum(i.get('surrogate_ood_inputs', 0) for i in sur['infos'])
    diverged = any(i.get('surrogate_diverged', False) for i in sur['infos'])
    print(f'\nSurrogate inputs out of training range: {ood}; diverged: {diverged}')

    if args.out:
        np.savez_compressed(
            args.out,
            eplus_obs=eplus['obs'],
            eplus_names=eplus['names'],
            surrogate_obs=sur['obs'],
            surrogate_names=sur['names'],
            first_row=first_row,
            setpoints=sp,
            metrics=json.dumps({'variables': metrics, 'eplus': t_e, 'surrogate': t_s}),
        )
        print(f'Trajectories saved in {args.out}')
    eplus_env.close()
    surrogate_env.close()


if __name__ == '__main__':
    main()
