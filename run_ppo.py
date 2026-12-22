import logging
import time

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO

import sinergym
from sinergym.utils.logger import LoggerStorage, TerminalLogger
from sinergym.utils.rewards import MultiZoneRewardV2
from sinergym.utils.wrappers import (
    CSVLogger,
    DatetimeWrapper,
    ExtremeFlowControlWrapper,
    NormalizeAction,
    NormalizeObservation,
    ProbabilisticContextWrapper,
    RadiantLoggerWrapper,
    ReduceObservationWrapper,
)

# --------------------------------- SETTINGS -------------------------------- #

EXPERIMENT_NAME = 'test'

AGENT_DIR = 'agents/ppo/'

best_model_path = AGENT_DIR + 'best_model.zip'
mean_file_path = AGENT_DIR + 'mean.txt'
var_file_path = AGENT_DIR + 'var.txt'

OUT_FOLDER = AGENT_DIR + 'test'

ENV_ID = 'Eplus-radiant_case2_heating-stockholm-continuous-stochastic-v1'

ACTION_FREQ = 6  # 2 actions per hour
TEST_EPISODES = 3

# --------------------------------- LOGGER --------------------------------- #

terminal_logger = TerminalLogger()
logger = terminal_logger.getLogger(name='MAIN', level=logging.INFO)

# --------------------------------- WRAPPERS ------------------------------- #


def wrap_env(environment, mean_path=None, var_path=None):
    """
    Modifies the environment with various wrappers, including normalization and logging.
    Args:
        environment: The environment to wrap.
        mean_path: Path to the mean file for normalization (optional).
        var_path: Path to the variance file for normalization (optional).
    Returns:
        Wrapped environment.
    """
    environment = DatetimeWrapper(environment)
    environment = ProbabilisticContextWrapper(
        environment,
        context_space=gym.spaces.Box(low=19.0, high=21.0, shape=(5,), dtype=np.float32),
        update_probability=[0.05, 0.05, 0.05, 0.05, 0.05],
    )
    environment = ExtremeFlowControlWrapper(environment)  # case 2 only
    environment = NormalizeAction(environment)
    if mean_path and var_path:
        environment = NormalizeObservation(
            env=environment, automatic_update=False, mean=mean_path, var=var_path
        )
    else:
        environment = NormalizeObservation(environment)
    environment = RadiantLoggerWrapper(environment, storage_class=LoggerStorage)
    environment = CSVLogger(environment)
    environment = ReduceObservationWrapper(
        environment,
        obs_reduction=[
            'radiant_hvac_outlet_temperature_living',
            'radiant_hvac_outlet_temperature_kitchen',
            'radiant_hvac_outlet_temperature_bed1',
            'radiant_hvac_outlet_temperature_bed2',
            'radiant_hvac_outlet_temperature_bed3',
            'water_temperature',
            'flow_rate_living',
            'flow_rate_kitchen',
            'flow_rate_bed1',
            'flow_rate_bed2',
            'flow_rate_bed3',
            'heat_source_load_side_heat_transfer_rate',
            'heat_source_load_side_mass_flow_rate',
            'crf',
            'heat_cap_mod',
            'cop_plr_mod',
            'cop_temp_mod',
            'plr_current',
        ],
    )
    return environment


# ------------------------------ TRAIN ENVIRONMENT -------------------------- #

reward_kwargs = {
    "comfort_threshold": 1,
    "energy_variables": ["heat_source_electricity_rate"],
    "energy_weight": 0.25,
    "lambda_energy": 0.001,
    "lambda_temperature": 1,
    "temperature_and_setpoints_conf": {
        "air_temperature_bed1": "heating_setpoint_bed1",
        "air_temperature_bed2": "heating_setpoint_bed2",
        "air_temperature_bed3": "heating_setpoint_bed3",
        "air_temperature_kitchen": "heating_setpoint_kitchen",
        "air_temperature_living": "heating_setpoint_living",
    },
}

env_conf = {'timesteps_per_hour': 12, 'north_axis': 270}  # 12 timesteps per hour

# ---------------------------------- TESTING -------------------------------- #

best_model = PPO.load(best_model_path)

test_env = wrap_env(
    gym.make(
        ENV_ID,
        env_name=OUT_FOLDER,
        reward=MultiZoneRewardV2,
        building_config=env_conf,
        reward_kwargs=reward_kwargs,
    ),
    mean_path=mean_file_path,
    var_path=var_file_path,
)

for episode in range(TEST_EPISODES):

    seed = int(time.time() * 1000) % (2**32)

    obs, _ = test_env.reset(seed)
    ep_done, state = False, None
    total_reward = 0.0

    t = 0

    while not ep_done:
        if t % ACTION_FREQ == 0:
            action, state = best_model.predict(
                obs, episode_start=ep_done, state=state, deterministic=True
            )
        obs, reward, done, trunc, info = test_env.step(action)
        ep_done = done or trunc
        total_reward += float(reward)
        t += 1

    print(f'Ep. {episode + 1}: Total reward = {total_reward}')
