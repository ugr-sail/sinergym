"""Training and evaluation of PPO agents with EnergyPlus, the surrogate model or both.

Control problem of run_ppo.py: Case 3 of the paper (repository case2: binary valve of each
radiant circuit and supply water temperature, ExtremeFlowControlWrapper), Stockholm with weather
noise, random setpoints in [19, 21] C (each zone changes with probability 0.05 per step),
MultiZoneRewardV2 with energy_weight 0.25, 30-minute control step, PPO hyperparameters of the
checkpoint best_model.zip. ``--case`` selects another repository case (case1, case3).

Training schemes (the simulator of each training episode):
    eplus           every episode with EnergyPlus
    surrogate       every episode with the surrogate
    sur_every_K     the surrogate every K episodes (the rest with EnergyPlus)
    eplus_every_K   EnergyPlus every K episodes (the rest with the surrogate)
Both simulators share the observation normalization statistics.

Commands:
    train      python rl_study.py train --scheme eplus_every_5 --episodes 60 --seed 1 --out DIR
               (--resume continues DIR from its last checkpoint up to --episodes)
    evaluate   python rl_study.py evaluate --run DIR --sims eplus surrogate --seeds 1000
    test       python rl_study.py test --run DIR --seeds 2001 2002 2003
    paired     python rl_study.py paired --model DIR/ckpt_060.zip --mean DIR/ckpt_060_norm.npz \
                   --seed 7 --out paired.npz
    timing     python rl_study.py timing --out timing.json
    agent      python rl_study.py --case case1 agent --model best_model.zip --mean mean.txt \
                   --var var.txt ...   (best_model.zip is a case-1 agent)
"""

import argparse
import glob
import json
import os
import sys
import time
from typing import Any, Callable, Dict, List, Optional

import gymnasium as gym
import numpy as np

import sinergym  # noqa: F401  (registers the environments)
from sinergym.utils.rewards import MultiZoneRewardV2
from sinergym.utils.wrappers import (
    DatetimeWrapper,
    ExtremeFlowControlWrapper,
    NormalizeAction,
    NormalizeObservation,
    ProbabilisticContextWrapper,
    ReduceObservationWrapper,
)

ZONES = ['living', 'kitchen', 'bed1', 'bed2', 'bed3']
# Repository case (case2 = paper Case 3: valves and supply water temperature)
CASE = 'case2'
ENV_IDS: Dict[str, str] = {}
#: Without ProbabilisticContextWrapper: every heating setpoint stays at the initial context of the
#: environment (20 C) during the whole episode (--fixed-setpoints).
FIXED_SETPOINTS = False


def set_case(case: str):
    global CASE
    CASE = case
    for sim, prefix in (('eplus', 'Eplus'), ('surrogate', 'Surrogate')):
        ENV_IDS[sim] = f'{prefix}-radiant_{case}_heating-stockholm-continuous-stochastic-v1'


set_case(CASE)
# The 30 observation variables of the agent (same order as in run_ppo.py)
KEEP = (
    ['month_cos', 'month_sin', 'day_cos', 'day_sin', 'hour_cos', 'hour_sin']
    + [
        'outdoor_temperature',
        'outdoor_humidity',
        'wind_speed',
        'wind_direction',
        'diffuse_solar_radiation',
        'direct_solar_radiation',
    ]
    + [f'air_temperature_{z}' for z in ZONES]
    + [f'air_humidity_{z}' for z in ZONES]
    + [f'heating_setpoint_{z}' for z in ZONES]
    + [
        'heat_source_load_side_outlet_temp',
        'heat_source_load_side_inlet_temp',
        'heat_source_electricity_rate',
    ]
)
REWARD_KWARGS = {
    'comfort_threshold': 1,
    'energy_variables': ['heat_source_electricity_rate'],
    'energy_weight': 0.25,
    'lambda_energy': 0.001,
    'lambda_temperature': 1,
    'temperature_and_setpoints_conf': {
        f'air_temperature_{z}': f'heating_setpoint_{z}' for z in ZONES
    },
}
PPO_KWARGS = dict(
    learning_rate=3e-4,
    n_steps=1024,
    batch_size=2048,
    n_epochs=10,
    gamma=0.95,
    gae_lambda=0.95,
    clip_range=0.2,
    ent_coef=0.0,
    vf_coef=0.5,
    max_grad_norm=0.5,
    normalize_advantage=True,
)


# ---------------------------------------------------------------------------- #
#                                 Environments                                 #
# ---------------------------------------------------------------------------- #


def make_env(
    sim: str,
    name: str,
    timesteps_per_hour: int = 2,
    setpoint_probability: float = 0.05,
    mean: Optional[np.ndarray] = None,
    var: Optional[np.ndarray] = None,
    update: bool = True,
) -> gym.Env:
    """Agent environment: run_ppo.py wrappers, with the observation reduced to the 30 agent
    variables before the normalization (same statistics for EnergyPlus and the surrogate)."""
    kwargs: Dict[str, Any] = dict(
        env_name=name, reward=MultiZoneRewardV2, reward_kwargs=REWARD_KWARGS
    )
    if sim == 'eplus':
        kwargs['building_config'] = {
            'timesteps_per_hour': timesteps_per_hour,
            'north_axis': 270,
        }
    env = gym.make(ENV_IDS[sim], **kwargs)
    env = DatetimeWrapper(env)
    if not FIXED_SETPOINTS:
        env = ProbabilisticContextWrapper(
            env,
            context_space=gym.spaces.Box(19.0, 21.0, shape=(5,), dtype=np.float32),
            update_probability=[setpoint_probability] * 5,
        )
    if CASE == 'case2':
        env = ExtremeFlowControlWrapper(env)  # binary valves (run_ppo.py)
    env = NormalizeAction(env)
    variables = env.get_wrapper_attr('observation_variables')
    env = ReduceObservationWrapper(
        env, obs_reduction=[v for v in variables if v not in KEEP]
    )
    assert env.get_wrapper_attr('observation_variables') == KEEP
    env = NormalizeObservation(env, automatic_update=update, mean=mean, var=var)
    return env


def subset_stats(values: np.ndarray, sim: str) -> np.ndarray:
    """Statistics of the 48 variables of the EnergyPlus pipeline (NormalizeObservation before
    ReduceObservationWrapper, as in run_ppo.py) -> the 30 agent variables."""
    values = np.asarray(values, dtype=np.float64)
    if len(values) == len(KEEP):
        return values
    env = gym.make(ENV_IDS['eplus'], env_name='stats-layout')
    full = DatetimeWrapper(env).get_wrapper_attr('observation_variables')
    env.close()
    assert len(full) == len(values), (len(full), len(values))
    return values[[full.index(v) for v in KEEP]]


class EpisodeStats:
    """Accumulates the metrics of an episode from the infos of the base environment."""

    def __init__(self, step_hours: float):
        self.step_hours = step_hours
        self.reset()

    def reset(self):
        self.ret = self.comfort = self.energy_term = self.energy_wh = 0.0
        self.violation = self.steps = self.outside = 0
        self.deg_hours = 0.0
        self.zone_outside = np.zeros(len(ZONES), dtype=int)
        self.ood = 0

    def add(self, reward: float, info: Dict[str, Any], obs: Dict[str, float]):
        self.ret += float(reward)
        self.comfort += float(info.get('comfort_term', 0.0))
        self.energy_term += float(info.get('energy_term', 0.0))
        self.energy_wh += float(obs['heat_source_electricity_rate']) * self.step_hours
        dev = np.array(
            [
                abs(obs[f'air_temperature_{z}'] - obs[f'heating_setpoint_{z}'])
                for z in ZONES
            ]
        )
        self.outside += int((dev > 1.0).sum())
        self.zone_outside += dev > 1.0
        self.ood += int(info.get('surrogate_ood_inputs', 0) > 0)
        self.deg_hours += float(np.maximum(dev - 1.0, 0).sum()) * self.step_hours
        self.steps += 1

    def summary(self) -> Dict[str, float]:
        return {
            'return': self.ret,
            'comfort_term': self.comfort,
            'energy_term': self.energy_term,
            'energy_kWh': self.energy_wh / 1000,
            'comfort_violation_pct': 100 * self.outside / max(1, 5 * self.steps),
            'degree_hours': self.deg_hours,
            'steps': self.steps,
            'zone_violation_pct': (100 * self.zone_outside / max(1, self.steps)).tolist(),
            'ood_steps': self.ood,
        }


class MixedEnv(gym.Env):
    """Chooses the simulator of each episode with `schedule(episode index)` and records the
    metrics and timing of every episode."""

    def __init__(self, envs: Dict[str, gym.Env], schedule: Callable[[int], str], log):
        self.envs = envs
        self.schedule = schedule
        first = next(iter(envs.values()))
        self.observation_space = first.observation_space
        self.action_space = first.action_space
        self.episode = -1
        self.completed = 0
        self.current: Optional[str] = None
        self.log = log
        self.stats = EpisodeStats(0.5)
        self.env_time = 0.0

    def reset(self, *, seed=None, options=None):
        self.episode += 1
        self.current = self.schedule(self.episode)
        env = self.envs[self.current]
        self.stats.reset()
        self._t0 = time.perf_counter()
        t = time.perf_counter()
        obs, info = env.reset(seed=seed, options=options)
        self._env_time = time.perf_counter() - t
        return obs, info

    def step(self, action):
        env = self.envs[self.current]
        t = time.perf_counter()
        obs, reward, terminated, truncated, info = env.step(action)
        self._env_time += time.perf_counter() - t
        self.stats.add(reward, info, env.unwrapped.last_obs)
        if terminated or truncated:
            self.completed += 1
            self.env_time += self._env_time
            record = {
                'episode': self.episode,
                'sim': self.current,
                **self.stats.summary(),
                'env_seconds': self._env_time,
                'wall_seconds': time.perf_counter() - self._t0,
            }
            self.log.write(json.dumps(record) + '\n')
            self.log.flush()
        return obs, reward, terminated, truncated, info

    def close(self):
        for env in self.envs.values():
            env.close()


def make_schedule(scheme: str) -> Callable[[int], str]:
    if scheme in ('eplus', 'surrogate'):
        return lambda i: scheme
    kind, k = scheme.rsplit('_', 1)
    k = int(k)
    if kind == 'sur_every':
        return lambda i: 'surrogate' if i % k == k - 1 else 'eplus'
    if kind == 'eplus_every':
        return lambda i: 'eplus' if i % k == k - 1 else 'surrogate'
    raise ValueError(scheme)


# ---------------------------------------------------------------------------- #
#                                   Training                                   #
# ---------------------------------------------------------------------------- #


def train(args):
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback

    torch.set_num_threads(1)
    os.makedirs(args.out, exist_ok=True)
    schedule = make_schedule(args.scheme)
    sims = sorted({schedule(i) for i in range(args.episodes)})
    name = os.path.basename(os.path.normpath(args.out))
    envs = {sim: make_env(sim, f'{name}-{sim}') for sim in sims}
    shared = next(iter(envs.values())).obs_rms
    for env in envs.values():
        env.obs_rms = shared  # one set of normalization statistics
    ckpts = sorted(glob.glob(os.path.join(args.out, 'ckpt_*.zip')))
    resume = ckpts[-1] if args.resume and ckpts else None
    log = open(os.path.join(args.out, 'episodes.jsonl'), 'a' if resume else 'w')
    mixed = MixedEnv(envs, schedule, log)
    previous = {'wall_seconds': 0.0, 'env_seconds': 0.0}
    if resume:
        # Continue a run from its last checkpoint (policy, optimizer and normalization)
        n0 = int(os.path.basename(resume)[5:8])
        stats = np.load(resume.replace('.zip', '_norm.npz'))
        shared.mean = stats['mean'].copy()
        shared.var = stats['var'].copy()
        shared.count = float(stats['count'])
        mixed.episode, mixed.completed = n0 - 1, n0
        info = os.path.join(args.out, 'training.json')
        if os.path.isfile(info):
            previous = json.load(open(info))

    class Budget(BaseCallback):
        def __init__(self):
            super().__init__()
            self.saved = 0

        def _save(self, n):
            path = os.path.join(args.out, f'ckpt_{n:03d}')
            self.model.save(path + '.zip')
            np.savez(path + '_norm.npz', mean=shared.mean, var=shared.var, count=shared.count)
            self.saved = n

        def _on_step(self) -> bool:
            n = mixed.completed
            if n != self.saved and (n % args.checkpoint_every == 0 or n >= args.episodes):
                self._save(n)
            return n < args.episodes

    if resume:
        model = PPO.load(resume, env=mixed, device='cpu')
    else:
        model = PPO(
            'MlpPolicy', mixed, seed=args.seed, device='cpu', verbose=0, **PPO_KWARGS
        )
    budget = Budget()
    budget.saved = mixed.completed
    t0 = time.perf_counter()
    model.learn(
        total_timesteps=10**9, callback=budget, reset_num_timesteps=resume is None
    )
    wall = previous['wall_seconds'] + time.perf_counter() - t0
    with open(os.path.join(args.out, 'training.json'), 'w') as f:
        json.dump(
            {
                'scheme': args.scheme,
                'seed': args.seed,
                'episodes': mixed.completed,
                'timesteps': int(model.num_timesteps),
                'wall_seconds': wall,
                'env_seconds': previous['env_seconds'] + mixed.env_time,
            },
            f,
        )
    log.close()
    mixed.close()


# ---------------------------------------------------------------------------- #
#                                  Evaluation                                  #
# ---------------------------------------------------------------------------- #


def run_policy(
    model,
    sim: str,
    seed: int,
    mean: np.ndarray,
    var: np.ndarray,
    name: str,
    timesteps_per_hour: int = 2,
    action_repeat: int = 1,
    record: bool = False,
) -> Dict[str, Any]:
    """One deterministic episode; the action is chosen every `action_repeat` steps."""
    env = make_env(sim, name, timesteps_per_hour, 0.05, mean, var, update=False)
    base = env.unwrapped
    stats = EpisodeStats(1.0 / timesteps_per_hour)
    t_start = time.perf_counter()
    obs, info = env.reset(seed=seed)
    t_reset = time.perf_counter() - t_start
    policy_time = env_time = 0.0
    decisions = steps = 0
    rows, done, action = [], False, None
    names = list(base.last_obs)
    while not done:
        if steps % action_repeat == 0:
            t = time.perf_counter()
            action, _ = model.predict(obs, deterministic=True)
            policy_time += time.perf_counter() - t
            decisions += 1
        t = time.perf_counter()
        obs, reward, terminated, truncated, info = env.step(action)
        env_time += time.perf_counter() - t
        done = terminated or truncated
        if sim == 'eplus' and truncated and info.get('timestep') == steps:
            break  # EplusEnv: extra step after the end of the simulation
        steps += 1
        stats.add(reward, info, base.last_obs)
        if record:
            rows.append(
                [base.last_obs[n] for n in names]
                + [reward, info.get('comfort_term', 0.0), info.get('energy_term', 0.0)]
            )
    wall = time.perf_counter() - t_start
    env.close()
    result = {
        'sim': sim,
        'seed': seed,
        'timesteps_per_hour': timesteps_per_hour,
        **stats.summary(),
        'decisions': decisions,
        'wall_seconds': wall,
        'reset_seconds': t_reset,
        'env_seconds': env_time,
        'policy_seconds': policy_time,
    }
    if record:
        result['names'] = names + ['reward', 'comfort_term', 'energy_term']
        result['rows'] = np.array(rows)
    return result


def load_stats(path: str):
    if path.endswith('.npz'):
        data = np.load(path)
        return data['mean'], data['var']
    raise ValueError(path)


def evaluate(args):
    import torch
    from stable_baselines3 import PPO

    torch.set_num_threads(1)
    out = os.path.join(args.run, 'eval.jsonl')
    done = set()
    if os.path.isfile(out):
        for line in open(out):
            r = json.loads(line)
            done.add((r['checkpoint'], r['sim'], r['seed']))
    ckpts = sorted(glob.glob(os.path.join(args.run, 'ckpt_*.zip')))
    if args.last_only:
        ckpts = ckpts[-1:]
    else:  # every `--every` episodes and the last checkpoint
        ckpts = [
            c
            for c in ckpts
            if int(os.path.basename(c)[5:8]) % args.every == 0 or c == ckpts[-1]
        ]
    name = os.path.basename(os.path.normpath(args.run))
    with open(out, 'a') as f:
        for ckpt in ckpts:
            n = int(os.path.basename(ckpt)[5:8])
            model = PPO.load(ckpt, device='cpu')
            mean, var = load_stats(ckpt.replace('.zip', '_norm.npz'))
            for sim in args.sims:
                for seed in args.seeds:
                    if (n, sim, seed) in done:
                        continue
                    r = run_policy(model, sim, seed, mean, var, f'{name}-eval-{sim}')
                    f.write(json.dumps({'checkpoint': n, **r}) + '\n')
                    f.flush()


def test(args):
    """Final test of selected checkpoints of a run: the last one and the best ones by the
    validation return in EnergyPlus and in the surrogate (eval.jsonl)."""
    import torch
    from stable_baselines3 import PPO

    torch.set_num_threads(1)
    evals = [json.loads(x) for x in open(os.path.join(args.run, 'eval.jsonl'))]
    last = max(e['checkpoint'] for e in evals)
    chosen: Dict[int, List[str]] = {}
    chosen.setdefault(last, []).append('final')
    for sim in ('eplus', 'surrogate'):
        cand = [e for e in evals if e['sim'] == sim]
        if cand:
            best = max(cand, key=lambda e: e['return'])['checkpoint']
            chosen.setdefault(best, []).append(f'best_{sim}')
    name = os.path.basename(os.path.normpath(args.run))
    out = os.path.join(args.run, 'test.jsonl')
    with open(out, 'w') as f:
        for n, selection in sorted(chosen.items()):
            path = os.path.join(args.run, f'ckpt_{n:03d}.zip')
            model = PPO.load(path, device='cpu')
            mean, var = load_stats(path.replace('.zip', '_norm.npz'))
            # The final agent in every simulator; the ones selected by validation in EnergyPlus
            sims = args.sims if 'final' in selection else ['eplus']
            for sim in sims:
                for seed in args.seeds:
                    r = run_policy(model, sim, seed, mean, var, f'{name}-test-{sim}')
                    record = {'checkpoint': n, 'selection': selection, **r}
                    f.write(json.dumps(record) + '\n')
                    f.flush()


def timing(args):
    """Wall time of a control decision (30 simulated minutes) without agent or wrappers:
    EnergyPlus at 2 and 12 timesteps per hour and the surrogate (network time included)."""
    import torch

    torch.set_num_threads(1)
    results = {}
    for sim, tph in [('eplus', 2), ('eplus', 12), ('surrogate', 2)]:
        kwargs: Dict[str, Any] = dict(env_name=f'timing-{sim}{tph}')
        if sim == 'eplus':
            kwargs['building_config'] = {'timesteps_per_hour': tph, 'north_axis': 270}
        env = gym.make(ENV_IDS[sim], **kwargs)
        net_time = [0.0]
        if sim == 'surrogate':
            transition = env.unwrapped.surrogate
            net = transition.net

            def timed(x, net=net):
                t = time.perf_counter()
                y = net(x)
                net_time[0] += time.perf_counter() - t
                return y

            transition.net = timed
        # Valves open (maximum flow) and 32 C supply water
        space = env.action_space
        names = env.unwrapped.action_variables
        action = np.array(
            [32.0 if n == 'water_temperature' else space.high[i] for i, n in enumerate(names)],
            dtype=np.float32,
        )
        for repeat in range(args.repeats):
            net_time[0] = 0.0
            t0 = time.perf_counter()
            env.reset(seed=args.seed + repeat)
            t_reset = time.perf_counter() - t0
            steps, done = 0, False
            t1 = time.perf_counter()
            while not done:
                _, _, terminated, truncated, info = env.step(action)
                done = terminated or truncated
                steps += 1
            t_steps = time.perf_counter() - t1
            decisions = steps / (tph // 2)
            record = {
                'sim': sim,
                'timesteps_per_hour': tph,
                'repeat': repeat,
                'steps': steps,
                'decisions': decisions,
                'reset_seconds': t_reset,
                'step_seconds': t_steps,
                'ms_per_decision': 1e3 * t_steps / decisions,
                'network_seconds': net_time[0],
            }
            print(record)
            results.setdefault(f'{sim}{tph}', []).append(record)
        env.close()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, 'w') as f:
        json.dump(results, f, indent=1)


def agent(args):
    """Evaluate a saved agent (e.g. best_model.zip with its mean.txt/var.txt)."""
    import torch
    from stable_baselines3 import PPO

    torch.set_num_threads(1)
    model = PPO.load(args.model, device='cpu')
    if args.mean.endswith('.npz'):  # checkpoint of rl_study.py train
        mean, var = load_stats(args.mean)
    else:
        mean = subset_stats(np.loadtxt(args.mean), 'eplus')
        var = subset_stats(np.loadtxt(args.var), 'eplus')
    os.makedirs(args.out, exist_ok=True)
    for sim in args.sims:
        tph, repeat = (12, 6) if sim == 'eplus12' else (2, 1)
        base_sim = 'eplus' if sim.startswith('eplus') else sim
        for seed in args.seeds:
            r = run_policy(
                model, base_sim, seed, mean, var, f'agent-{sim}', tph, repeat, record=True
            )
            rows, names = r.pop('rows'), r.pop('names')
            np.savez_compressed(
                os.path.join(args.out, f'{sim}_seed{seed}.npz'), rows=rows, names=names
            )
            with open(os.path.join(args.out, 'agent_eval.jsonl'), 'a') as f:
                f.write(json.dumps({**r, 'sim': sim}) + '\n')
            print(sim, seed, {k: r[k] for k in ('return', 'energy_kWh', 'wall_seconds')})


def paired(args):
    """Same agent, weather and setpoints in EnergyPlus and in the surrogate (closed loop), plus
    the open-loop error of the surrogate re-synchronized with EnergyPlus every k timesteps."""
    import torch
    from stable_baselines3 import PPO

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import compare_surrogate_eplus as cmp

    torch.set_num_threads(1)
    model = PPO.load(args.model, device='cpu')
    if args.mean.endswith('.npz'):  # checkpoint of rl_study.py train
        mean, var = load_stats(args.mean)
    else:
        mean = subset_stats(np.loadtxt(args.mean), 'eplus')
        var = subset_stats(np.loadtxt(args.var), 'eplus')
    kwargs = dict(reward=MultiZoneRewardV2, reward_kwargs=REWARD_KWARGS)
    tag = os.path.splitext(os.path.basename(args.out))[0]
    eplus_env = gym.make(ENV_IDS['eplus'], env_name=f'{tag}-eplus', **kwargs)
    sur_env = gym.make(ENV_IDS['surrogate'], env_name=f'{tag}-surrogate', **kwargs)
    surrogate = sur_env.unwrapped
    transition = surrogate.surrogate
    first_row = surrogate._first_row
    n_rows = eplus_env.unwrapped.timestep_per_episode
    sp = cmp.setpoint_schedule(n_rows, args.setpoint_probability, args.seed)

    def policy(obs, raw):
        return model.predict(obs, deterministic=True)[0]

    def agent_env(env):
        # make_env without ProbabilisticContextWrapper (setpoints of the schedule)
        env = DatetimeWrapper(env)
        if CASE == 'case2':
            env = ExtremeFlowControlWrapper(env)
        env = NormalizeAction(env)
        variables = env.get_wrapper_attr('observation_variables')
        env = ReduceObservationWrapper(
            env, obs_reduction=[v for v in variables if v not in KEEP]
        )
        return NormalizeObservation(env, automatic_update=False, mean=mean, var=var)

    eplus = cmp.run(agent_env(eplus_env), policy, sp, 1, None, args.seed, None)
    options = {
        'initial_history': cmp.history_from_eplus(eplus, transition.columns, first_row),
        'initial_context': [float(v) for v in sp[first_row - 1]],
        'weather_variability': surrogate.default_options.get('weather_variability'),
    }
    sur = cmp.run(
        agent_env(sur_env),
        policy,
        sp,
        first_row,
        options,
        args.seed,
        None,
    )

    def terms(run_data, key):
        return np.array([float(i.get(key, np.nan)) for i in run_data['infos']])

    # Open loop: EnergyPlus actions, flows and weather; the surrogate state is reset to the
    # EnergyPlus rows every k timesteps
    full = cmp.history_from_eplus(eplus, transition.columns, len(eplus['obs']))
    ix = transition.columns.index
    actions = full[:, [ix(c) for c in transition.actions]]
    exogenous = full[:, [ix(c) for c in transition.exogenous]]
    horizons = {}
    for k in args.horizons:
        k = k if k > 0 else len(full)
        pred = np.full((len(full), len(transition.state_columns)), np.nan)
        t0 = time.perf_counter()
        for a in range(first_row, len(full), k):
            transition.reset(full[a - transition.k : a])
            for t in range(a, min(a + k, len(full))):
                state, _ = transition.step(actions[t], exogenous[t])
                pred[t] = [state[c] for c in transition.state_columns]
        horizons[str(k)] = pred
        print(f'horizon {k}: {time.perf_counter() - t0:.1f} s')

    np.savez_compressed(
        args.out,
        eplus_obs=eplus['obs'],
        eplus_names=eplus['names'],
        eplus_rewards=eplus['rewards'],
        eplus_comfort=terms(eplus, 'comfort_term'),
        eplus_energy=terms(eplus, 'energy_term'),
        surrogate_obs=sur['obs'],
        surrogate_names=sur['names'],
        surrogate_rewards=sur['rewards'],
        surrogate_comfort=terms(sur, 'comfort_term'),
        surrogate_energy=terms(sur, 'energy_term'),
        surrogate_ood=np.array([i.get('surrogate_ood_inputs', 0) for i in sur['infos']]),
        first_row=first_row,
        setpoints=sp,
        state_columns=transition.state_columns,
        horizon_keys=list(horizons),
        **{f'horizon_{k}': v for k, v in horizons.items()},
    )
    eplus_env.close()
    sur_env.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        '--case',
        default='case2',
        choices=['case1', 'case2', 'case3'],
        help='repository case (case2 = paper Case 3)',
    )
    ap.add_argument(
        '--fixed-setpoints',
        action='store_true',
        help='no ProbabilisticContextWrapper: setpoints fixed at the initial context (20 C); '
        'use it with paired --setpoint-probability 0',
    )
    sub = ap.add_subparsers(dest='command', required=True)
    t = sub.add_parser('train')
    t.add_argument('--scheme', required=True)
    t.add_argument('--episodes', type=int, default=60)
    t.add_argument('--checkpoint-every', type=int, default=5)
    t.add_argument('--seed', type=int, default=1)
    t.add_argument('--out', required=True)
    t.add_argument(
        '--resume',
        action='store_true',
        help='continue from the last checkpoint in --out up to --episodes',
    )
    e = sub.add_parser('evaluate')
    e.add_argument('--run', required=True)
    e.add_argument('--sims', nargs='+', default=['eplus', 'surrogate'])
    e.add_argument('--seeds', nargs='+', type=int, default=[1000])
    e.add_argument('--last-only', action='store_true')
    e.add_argument('--every', type=int, default=10, help='episodes between evaluations')
    a = sub.add_parser('agent')
    a.add_argument('--model', required=True)
    a.add_argument('--mean', required=True, help='mean.txt or ckpt_NNN_norm.npz')
    a.add_argument('--var', help='var.txt (not needed with a .npz)')
    a.add_argument('--sims', nargs='+', default=['eplus', 'surrogate'])
    a.add_argument('--seeds', nargs='+', type=int, default=[2001])
    a.add_argument('--out', required=True)
    te = sub.add_parser('test')
    te.add_argument('--run', required=True)
    te.add_argument('--sims', nargs='+', default=['eplus', 'surrogate'])
    te.add_argument('--seeds', nargs='+', type=int, default=[2001, 2002, 2003])
    ti = sub.add_parser('timing')
    ti.add_argument('--repeats', type=int, default=3)
    ti.add_argument('--seed', type=int, default=5000)
    ti.add_argument('--out', required=True, help='.json file')
    p = sub.add_parser('paired')
    p.add_argument('--model', required=True)
    p.add_argument('--mean', required=True, help='mean.txt or ckpt_NNN_norm.npz')
    p.add_argument('--var', help='var.txt (not needed with a .npz)')
    p.add_argument('--seed', type=int, default=7)
    p.add_argument('--setpoint-probability', type=float, default=0.05)
    p.add_argument(
        '--horizons',
        nargs='*',
        type=int,
        default=[1, 2, 5, 10, 48, 336, 0],
        help='re-synchronization periods in timesteps (0: whole episode)',
    )
    p.add_argument('--out', required=True, help='.npz file')
    args = ap.parse_args()
    set_case(args.case)
    global FIXED_SETPOINTS
    FIXED_SETPOINTS = args.fixed_setpoints
    commands = {
        'train': train,
        'evaluate': evaluate,
        'test': test,
        'timing': timing,
        'agent': agent,
        'paired': paired,
    }
    commands[args.command](args)


if __name__ == '__main__':
    main()
