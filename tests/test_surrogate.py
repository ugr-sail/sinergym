"""Tests of the surrogate environment (SurrogateEnv) and its components."""

import os
from datetime import date

import gymnasium as gym
import numpy as np
import pytest
import yaml
from epw.weather import Weather

import sinergym
from sinergym.envs import EplusEnv, SurrogateEnv
from sinergym.simulators.surrogate import (
    EPLUS_HOT_WATER_DENSITY,
    RadiantHydraulics,
    SurrogateTransition,
    eplus_timestep_weather,
)
from sinergym.utils.common import convert_conf_to_env_parameters
from sinergym.utils.constants import PKG_DATA_PATH
from sinergym.utils.wrappers import (
    CSVLogger,
    DatetimeWrapper,
    NormalizeAction,
    NormalizeObservation,
    ProbabilisticContextWrapper,
    RadiantLoggerWrapper,
    ReduceObservationWrapper,
)

pytest.importorskip('torch')

SURROGATE_DIR = os.path.join(
    PKG_DATA_PATH, 'surrogates', 'radiant_residential_building_hp_heating'
)
CONF_DIR = os.path.join(PKG_DATA_PATH, 'default_configuration')
ZONES = ['living', 'kitchen', 'bed1', 'bed2', 'bed3']
FLOWS = [f'flow_rate_{z}' for z in ZONES]
MAX_VOLUME_FLOW = [3.53971e-05, 4.77988e-05, 2.6982e-05, 5.19201e-05, 4.4704e-05]


def env_kwargs(
    case: int, name: str, runperiod=(1, 10, 2022, 3, 10, 2022), stochastic=True
):
    """Constructor arguments of a surrogate environment from its default YAML."""
    path = os.path.join(
        CONF_DIR, f'radiant_residential_building_hp_heating_case{case}_surrogate.yaml'
    )
    with open(path) as f:
        conf = yaml.safe_load(f)
    configurations = convert_conf_to_env_parameters(conf)
    suffix = 'continuous-stochastic-v1' if stochastic else 'continuous-v1'
    kwargs = configurations[f'Surrogate-radiant_case{case}_heating-stockholm-{suffix}']
    kwargs['env_name'] = name
    kwargs['building_config'] = {**kwargs['building_config'], 'runperiod': runperiod}
    return kwargs


@pytest.fixture(scope='function')
def surrogate_env():
    env = SurrogateEnv(**env_kwargs(2, 'PYTESTsurrogate-case2'))
    yield env
    env.close()


# ---------------------------------------------------------------------------- #
#                                  Components                                  #
# ---------------------------------------------------------------------------- #


def test_transition_reproduces_validation():
    """The packaged network and the ported pipeline reproduce the validated open-loop RMSE
    of the test episode delivered with the surrogate."""
    transition = SurrogateTransition(
        os.path.join(SURROGATE_DIR, 'lstm_f0_eq_s0.pt'),
        os.path.join(SURROGATE_DIR, 'surrogate_config.json'),
    )
    episode = np.load(os.path.join(SURROGATE_DIR, 'episodio_ejemplo.npz'))
    X, start = episode['X'], int(episode['inicio'])
    assert list(episode['columnas']) == transition.columns
    ix = transition.columns.index
    i_act = [ix(c) for c in transition.actions]
    i_exo = [ix(c) for c in transition.exogenous]
    transition.reset(X[:start])
    predictions = []
    for t in range(start, len(X)):
        state, info = transition.step(X[t, i_act], X[t, i_exo])
        assert not info['diverged']
        predictions.append([state[c] for c in transition.state_columns])
    real = X[start:, [ix(c) for c in transition.state_columns]]
    rmse = np.sqrt(np.mean((np.array(predictions) - real) ** 2, axis=0))
    reference = dict(zip(episode['variables'], episode['rmse_esperado']))
    for column, value in zip(transition.state_columns, rmse):
        assert value == pytest.approx(reference[column], rel=0.01)


def test_transition_valve_rules():
    transition = SurrogateTransition(
        os.path.join(SURROGATE_DIR, 'lstm_f0_eq_s0.pt'),
        os.path.join(SURROGATE_DIR, 'surrogate_config.json'),
    )
    history = np.load(os.path.join(SURROGATE_DIR, 'historias_iniciales.npz'))['caso2'][
        0
    ]
    transition.reset(history)
    exogenous = dict(zip(transition.exogenous, history[-1, :6]))
    closed = {'water_temperature': 40.0, **{f: 0.0 for f in FLOWS}}
    tin = transition.history[
        -1, transition.columns.index('heat_source_load_side_inlet_temp')
    ]
    state, info = transition.step(closed, exogenous)
    assert info['valves_closed']
    assert state['heat_source_electricity_rate'] == 0.0
    assert state['heat_source_load_side_inlet_temp'] == tin
    assert state['heat_source_load_side_outlet_temp'] == tin
    opened = {**closed, 'flow_rate_living': 0.03}
    state, info = transition.step(opened, exogenous)
    assert not info['valves_closed']
    assert state['heat_source_load_side_outlet_temp'] == 40.0
    with pytest.raises(KeyError):
        transition.step({'water_temperature': 40.0}, exogenous)


def test_hydraulics():
    max_flow = EPLUS_HOT_WATER_DENSITY * np.array(MAX_VOLUME_FLOW)
    hydraulics = RadiantHydraulics(
        FLOWS, max_flow, ['flow_rate_bed3', 'flow_rate_bed2', 'flow_rate_bed1',
                          'flow_rate_living', 'flow_rate_kitchen'],
        'HalfFlowPower', 10.0,
    )  # fmt: skip
    setpoints = np.full(5, 20.0)
    cold = np.full(5, 18.0)
    # Commands above the maximum: capped, the excess goes to the branches below their maximum
    command = 1000.0 * np.array(MAX_VOLUME_FLOW)
    command[[1, 2]] = 0.0
    flows = hydraulics(command, cold, setpoints)
    excess = (command - np.minimum(command, max_flow)).sum()
    assert flows.sum() == pytest.approx(np.minimum(command, max_flow).sum() + excess)
    np.testing.assert_allclose(flows[[0, 3, 4]], max_flow[[0, 3, 4]])
    np.testing.assert_allclose(flows[[1, 2]], [excess / 5, excess / 5 + excess * 3 / 5])
    # Circuits that are not in heating mode (zone above setpoint + TR/2) get no flow
    warm = cold.copy()
    warm[0] = 25.0
    flows = hydraulics(np.array(max_flow), warm, setpoints)
    assert flows[0] == 0.0 and np.all(flows[1:] == max_flow[1:])
    # Internal control (no flow actions): proportional to the distance to the off temperature
    flows = hydraulics(None, np.array([25.0, 24.0, 20.0, 15.0, 10.0]), setpoints)
    np.testing.assert_allclose(flows, max_flow * np.array([0.0, 0.1, 0.5, 1.0, 1.0]))
    with pytest.raises(ValueError):
        RadiantHydraulics(FLOWS, max_flow, FLOWS[:3])


def test_weather_matches_energyplus():
    """Weather and calendar of each timestep are the ones EnergyPlus uses."""
    with open(
        os.path.join(CONF_DIR, 'radiant_residential_building_hp_heating_case2.yaml')
    ) as f:
        conf = yaml.safe_load(f)
    kwargs = convert_conf_to_env_parameters(conf)[
        'Eplus-radiant_case2_heating-stockholm-continuous-stochastic-v1'
    ]
    kwargs['env_name'] = 'PYTESTsurrogate-eplus-weather'
    kwargs['building_config'] = {
        **kwargs['building_config'],
        'runperiod': (1, 1, 2023, 3, 1, 2023),
    }
    env = EplusEnv(**kwargs)
    obs, info = env.reset(seed=3)
    rows, rain = [obs], [info['is_raining']]
    for _ in range(env.timestep_per_episode - 1):
        obs, _, _, _, info = env.step(env.action_space.sample())
        rows.append(obs)
        rain.append(info['is_raining'])
    weather_path = [
        os.path.join(env.episode_path, f)
        for f in os.listdir(env.episode_path)
        if f.endswith('.epw')
    ][0]
    env.close()
    weather = Weather()
    weather.read(weather_path)
    emulated = eplus_timestep_weather(weather, date(2023, 1, 1), date(2023, 1, 3), 2)
    rows = np.array(rows)
    names = env.observation_variables
    for name in ['month', 'day_of_month', 'hour']:
        np.testing.assert_array_equal(
            rows[:, names.index(name)], emulated.calendar[name]
        )
    for name, values in emulated.values.items():
        np.testing.assert_allclose(rows[:, names.index(name)], values, atol=1e-3)
    np.testing.assert_array_equal(np.array(rain), emulated.is_raining)


# ---------------------------------------------------------------------------- #
#                                  Environment                                 #
# ---------------------------------------------------------------------------- #


def test_registration():
    surrogate_ids = sinergym.ids(surrogate=True)
    for case in (1, 2, 3):
        for suffix in ('continuous-v1', 'continuous-stochastic-v1'):
            env_id = f'Surrogate-radiant_case{case}_heating-stockholm-{suffix}'
            assert env_id in surrogate_ids
            assert gym.spec(env_id).entry_point == 'sinergym.envs:SurrogateEnv'
    assert not any(i.startswith('Surrogate') for i in sinergym.ids())


def test_episode(surrogate_env):
    env = surrogate_env
    # 3 days: the agent controls from 2 October (first day is the initial history)
    assert env.timestep_per_episode == 2 * 48
    assert env.episode_length == env.timestep_per_episode * env.step_size
    obs, info = env.reset(seed=0)
    assert obs.shape == env.observation_space.shape
    assert info == {
        'time_elapsed(hours)': 24.0, 'month': 10, 'day': 1, 'hour': 23,
        'is_raining': info['is_raining'], 'timestep': 0,
    }  # fmt: skip
    assert env.is_running and not env.episode_done
    steps, truncated = 0, False
    while not truncated:
        obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
        steps += 1
        assert not terminated
        assert np.isfinite(obs).all() and np.isfinite(reward)
        assert {
            'surrogate_diverged',
            'surrogate_ood_inputs',
            'action',
            'timestep',
        } <= set(info)
    assert steps == env.timestep_per_episode
    assert (info['month'], info['day'], info['hour']) == (10, 3, 23)
    assert info['time_elapsed(hours)'] == 72.0
    assert env.episode_done and env.is_running
    # A step after the end returns the last observation, truncated
    obs2, _, _, truncated, _ = env.step(env.action_space.sample())
    assert truncated and np.array_equal(obs, obs2)
    with pytest.raises(ValueError):
        env.step(np.zeros(3, dtype=np.float32))


def test_observation_sources(surrogate_env):
    env = surrogate_env
    obs, _ = env.reset(seed=1, options={'history_index': 2})
    obs = env.get_obs_dict(obs)
    history = env.initial_histories[2]
    columns = env.surrogate.columns
    for name in ['air_temperature_living', 'heat_source_load_side_inlet_temp'] + FLOWS:
        assert obs[name] == pytest.approx(history[47, columns.index(name)], abs=1e-5)
    assert all(obs[f'heating_setpoint_{z}'] == 20.0 for z in ZONES)
    action = env.action_space.high.copy()
    action[-1] = 41.0
    obs, *_ = env.step(action)
    obs = env.get_obs_dict(obs)
    assert obs['water_temperature'] == 41.0
    assert (obs['month'], obs['day_of_month'], obs['hour']) == (10, 2, 0)


def test_context_applies_from_next_step(surrogate_env):
    env = surrogate_env
    env.reset(seed=2)
    env.update_context([21.0, 20.5, 19.0, 19.5, 20.0])
    obs, *_ = env.step(env.action_space.sample())
    obs = env.get_obs_dict(obs)
    assert (
        obs['heating_setpoint_living'] == 21.0 and obs['heating_setpoint_bed1'] == 19.0
    )
    env.update_context({'heating_setpoint_kitchen': 19.25})
    obs = env.get_obs_dict(env.step(env.action_space.sample())[0])
    assert (
        obs['heating_setpoint_kitchen'] == 19.25
        and obs['heating_setpoint_living'] == 21.0
    )


def test_determinism():
    kwargs = env_kwargs(2, 'PYTESTsurrogate-determinism')
    trajectories = []
    for _ in range(2):
        env = SurrogateEnv(**kwargs)
        rng = np.random.default_rng(0)
        obs, _ = env.reset(seed=5)
        rows = [obs]
        for _ in range(20):
            rows.append(env.step(rng.uniform(env.action_space.low, env.action_space.high)
                                 .astype(np.float32))[0])  # fmt: skip
        trajectories.append(np.array(rows))
        env.close()
    np.testing.assert_array_equal(trajectories[0], trajectories[1])


def test_warm_up_and_internal_control():
    """Case 1: flows by the emulated EnergyPlus control; run period starting after the
    initial history (rule-based warm-up)."""
    env = SurrogateEnv(
        **env_kwargs(1, 'PYTESTsurrogate-case1', runperiod=(10, 10, 2022, 11, 10, 2022))
    )
    assert env.action_variables == ['water_temperature']
    assert env.timestep_per_episode == 2 * 48
    obs, info = env.reset(seed=0)
    assert (info['month'], info['day'], info['hour']) == (10, 9, 23)
    assert info['time_elapsed(hours)'] == 0.0
    obs, *_ = env.step(np.array([45.0], dtype=np.float32))
    obs = env.get_obs_dict(obs)
    temperatures = np.array([obs[f'air_temperature_{z}'] for z in ZONES])
    assert np.isfinite(temperatures).all()
    env.close()


def test_wrappers_pipeline():
    """Wrappers of the training scripts (paper setting: random setpoints in [19, 21])."""
    env = SurrogateEnv(**env_kwargs(2, 'PYTESTsurrogate-wrappers'))
    env = DatetimeWrapper(env)
    env = ProbabilisticContextWrapper(
        env,
        context_space=gym.spaces.Box(19.0, 21.0, shape=(5,), dtype=np.float32),
        update_probability=[0.05] * 5,
    )
    env = NormalizeAction(env)
    env = NormalizeObservation(env)
    env = RadiantLoggerWrapper(env)
    env = CSVLogger(env)
    env = ReduceObservationWrapper(env, obs_reduction=FLOWS + ['water_temperature'])
    assert len(env.get_wrapper_attr('observation_variables')) == 30
    obs, _ = env.reset(seed=4)
    truncated = False
    while not truncated:
        obs, reward, _, truncated, _ = env.step(env.action_space.sample())
    assert obs.shape == (30,)
    env.reset(seed=4)  # writes the CSV files of the first episode
    episode_dir = os.path.join(env.get_wrapper_attr('workspace_path'), 'episode-1')
    assert os.path.isfile(os.path.join(episode_dir, 'monitor', 'observations.csv'))
    env.close()


def test_save_config(surrogate_env):
    path = os.path.join(surrogate_env.workspace_path, 'env_config.pyyaml')
    with open(path) as f:
        content = f.read()
    assert content.startswith('!SurrogateEnv') and 'surrogate_config' in content


def test_invalid_configuration():
    kwargs = env_kwargs(2, 'PYTESTsurrogate-invalid')
    with pytest.raises(ValueError):
        SurrogateEnv(**{**kwargs, 'surrogate_config': None})
    with pytest.raises(ValueError):
        SurrogateEnv(**{**kwargs, 'building_config': {'timesteps_per_hour': 4}})
    with pytest.raises(ValueError):
        SurrogateEnv(
            **{
                **kwargs,
                'variables': {
                    **kwargs['variables'],
                    'crf': ('Heat Pump Cycling Ratio', 'x'),
                },
            }
        )
