"""
Gymnasium environment whose transition function is a data-driven surrogate of an EnergyPlus
building instead of EnergyPlus itself.

The environment has the same constructor arguments, spaces, observation and action variable
names, info keys and reward functions as :class:`~sinergym.envs.EplusEnv`, so it is a drop-in
replacement for the wrappers, loggers and training scripts. The building model, the weather files
and the weather variability (Ornstein-Uhlenbeck noise) are handled by the same
:class:`~sinergym.config.ModelJSON` instance and random number generator as in ``EplusEnv``.
"""

import os
from datetime import date, timedelta
from typing import Any, Dict, List, Optional, Tuple, Union

import gymnasium as gym
import numpy as np
import yaml
from epw.weather import Weather

from sinergym.config import ModelJSON
from sinergym.envs.eplus_env import EplusEnv
from sinergym.simulators.surrogate import (
    EPLUS_HOT_WATER_DENSITY,
    EPW_WEATHER_COLUMNS,
    RadiantHydraulics,
    SurrogateTransition,
    TimestepWeather,
    eplus_timestep_weather,
    load_surrogate_network,
)
from sinergym.utils.constants import PKG_DATA_PATH
from sinergym.utils.rewards import *

#: EnergyPlus output variables that the environment computes from the weather file.
EPLUS_WEATHER_VARIABLES = {
    'Site Outdoor Air DryBulb Temperature': 'outdoor_temperature',
    'Site Outdoor Air Relative Humidity': 'outdoor_humidity',
    'Site Wind Speed': 'wind_speed',
    'Site Wind Direction': 'wind_direction',
    'Site Diffuse Solar Radiation Rate per Area': 'diffuse_solar_radiation',
    'Site Direct Solar Radiation Rate per Area': 'direct_solar_radiation',
}

#: EnergyPlus time variables (Data Transfer API names) supported as observations.
SUPPORTED_TIME_VARIABLES = (
    'year',
    'month',
    'day_of_month',
    'hour',
    'day_of_week',
    'day_of_year',
)

#: Directory of the surrogate models shipped with Sinergym.
SURROGATES_PATH = os.path.join(PKG_DATA_PATH, 'surrogates')


class SurrogateEnv(gym.Env):
    """Environment with a learned surrogate of a radiant heating building.

    One step is one EnergyPlus zone timestep. In each step the environment:

    1. applies the context (setpoints) updated after the previous step, as EnergyPlus does;
    2. turns the flows commanded by the agent into the flows EnergyPlus would report at the
       radiant circuits (:class:`~sinergym.simulators.surrogate.RadiantHydraulics`), or computes
       them with the EnergyPlus internal control when the flows are not actions;
    3. predicts the building state at the end of the timestep with the surrogate network
       (:class:`~sinergym.simulators.surrogate.SurrogateTransition`), using the weather of the
       timestep computed from the episode EPW file as EnergyPlus does;
    4. builds the observation and computes the reward with the configured reward function.

    The surrogate needs a window of real past rows. Each episode starts from one of the initial
    histories delivered with the surrogate (first simulated day of real episodes, starting at
    ``history_start``), so the agent controls the building from the day after that date. If the
    run period starts later, the days in between are simulated with a rule-based controller
    (valve open when the zone is below its setpoint, supply water at the default temperature).
    The episode is truncated at the end of the run period or as soon as the surrogate diverges.
    """

    metadata = {'render_modes': ['human']}

    #: Context value used before any context is set (no initial context).
    DEFAULT_SETPOINT = 20.0

    # Same loggers as EplusEnv (creating them again would duplicate their handlers)
    logger = EplusEnv.logger

    simple_printer = EplusEnv.simple_printer

    # ---------------------------------------------------------------------------- #
    #                            ENVIRONMENT CONSTRUCTOR                           #
    # ---------------------------------------------------------------------------- #

    def __init__(
        self,
        building_file: str,
        weather_files: Union[str, List[str]],
        weather_conf: Optional[Dict[str, Any]] = None,
        action_space: gym.spaces.Box = gym.spaces.Box(
            low=0, high=0, shape=(0,), dtype=np.float32
        ),
        time_variables: List[str] = [],
        variables: Dict[str, Tuple[str, str]] = {},
        meters: Dict[str, str] = {},
        actuators: Dict[str, Tuple[str, str, str]] = {},
        context: Dict[str, Tuple[str, str, str]] = {},
        initial_context: Optional[List[float]] = None,
        weather_variability: Optional[Dict[str, Tuple[Any, ...]]] = None,
        reward: Any = LinearReward,
        reward_kwargs: Dict[str, Any] = {},
        max_ep_store: int = 10,
        env_name: str = 'surrogate-env-v1',
        building_config: Optional[Dict[str, Any]] = None,
        seed: Optional[int] = None,
        surrogate_config: Optional[Dict[str, Any]] = None,
    ):
        """Environment with a surrogate model of the building.

        Args:
            building_file, weather_files, weather_conf, action_space, time_variables, variables,
            meters, actuators, context, initial_context, weather_variability, reward,
            reward_kwargs, max_ep_store, env_name, building_config, seed: Same meaning as in
                :class:`~sinergym.envs.EplusEnv`. The building model is not simulated: it
                provides the run period, the timestep and the parameters of the radiant
                circuits (maximum flows, control type, throttling range and splitter order).
                Observation variables are matched by name with the surrogate state columns,
                the radiant circuit flows, the supply water temperature and the context
                variables; outdoor variables are matched by EnergyPlus variable name.
            surrogate_config (Dict[str, Any]): Surrogate definition:

                * ``directory``: folder with the surrogate files, absolute or relative to
                  ``sinergym/data/surrogates``.
                * ``model``: network file (``.pt2`` or ``.pt``).
                * ``config``: surrogate configuration (JSON).
                * ``initial_histories``: ``.npz`` file with initial histories
                  ``(n, rows, columns)`` per key and their column names in ``columnas``.
                * ``history_keys`` (optional): keys of the ``.npz`` file to sample histories
                  from. Defaults to every history in the file.
                * ``history_start`` (optional): ``[month, day]`` of the first history row.
                  Defaults to ``[10, 1]``.
                * ``training_case`` (optional): case whose training ranges are used to count
                  inputs and outputs out of the training data (``info``). Defaults to all.
                * ``supply_water_temperature`` (optional): supply water temperature (C) when it
                  is not an action. Defaults to 35.
                * ``circuits``: one entry per radiant circuit, keyed by the surrogate flow column,
                  with ``radiant_system`` (ZoneHVAC:LowTemperatureRadiant:VariableFlow name),
                  ``zone_temperature`` (surrogate column that controls the circuit) and
                  ``setpoint`` (context variable name or constant heating setpoint).
                * ``splitter_order`` (optional): circuits in the order of the hot water demand
                  splitter outlets. Read from the building model by default.
        """

        self.simple_printer.info(
            '#==============================================================================================#'
        )
        self.logger.info('Creating Gymnasium environment (surrogate model).')
        self.logger.info(f'Name: {env_name}')
        self.simple_printer.info(
            '#==============================================================================================#'
        )

        if not surrogate_config:
            self.logger.critical('surrogate_config is required for SurrogateEnv.')
            raise ValueError('surrogate_config is required for SurrogateEnv.')

        # ---------------------------------------------------------------------------- #
        #                                     seed                                     #
        # ---------------------------------------------------------------------------- #
        self.seed = seed
        self.np_random = np.random.Generator(np.random.PCG64(self.seed))
        # Separate generator for the initial histories, so that np_random draws exactly the
        # same numbers as in EplusEnv (same weather noise and context sequences per seed)
        self._history_rng = self._new_history_rng(self.seed)

        # ---------------------------------------------------------------------------- #
        #                                 Definitions                                  #
        # ---------------------------------------------------------------------------- #
        self.building_file = building_file
        self.weather_files = weather_files
        self.weather_conf = weather_conf
        self.time_variables = time_variables
        self.variables = variables
        self.meters = meters
        self.actuators = actuators
        self.context = context
        self.surrogate_config = surrogate_config

        self.observation_variables = (
            self.time_variables + list(self.variables.keys()) + list(self.meters.keys())
        )
        self.action_variables = list(self.actuators.keys())
        self.context_variables = list(self.context.keys())

        # ---------------------------------------------------------------------------- #
        #                               Building modeling                              #
        # ---------------------------------------------------------------------------- #
        self.max_ep_store = max_ep_store
        self.building_config = building_config

        self.model = ModelJSON(
            env_name=env_name,
            json_file=self.building_file,
            weather_files=self.weather_files,
            variables=self.variables,
            meters=self.meters,
            max_ep_store=self.max_ep_store,
            building_config=self.building_config,
            weather_conf=self.weather_conf,
            np_random=self.np_random,
        )
        # Radiant parameters depend on the weather configuration
        self.model.apply_weather_conf()

        # ---------------------------------------------------------------------------- #
        #                                   Surrogate                                  #
        # ---------------------------------------------------------------------------- #
        self._load_surrogate(surrogate_config)
        self._setup_time_axis()
        self._setup_hydraulics(surrogate_config)
        self._setup_actions()
        self._setup_observation()

        # ---------------------------------------------------------------------------- #
        #                             Gymnasium attributes                             #
        # ---------------------------------------------------------------------------- #
        self.name = env_name
        self.episode = 0
        self.timestep = 0
        self.last_obs: Dict[str, float] = {}
        self.last_info: Dict[str, Any] = {}
        self.last_action: np.ndarray = np.array([], dtype=np.float32)
        self.last_context: np.ndarray = np.array([], dtype=np.float32)
        self.episode_dir: Optional[str] = None
        self._weather: Optional[TimestepWeather] = None
        self._row = -1
        self._done = True
        self._started = False
        self.history_index: Optional[int] = None
        self._current_context: Optional[np.ndarray] = None
        self._pending_context: Optional[np.ndarray] = None
        self._flows = np.zeros(len(self._circuits))
        self._water_temperature = self.default_water_temperature

        # ---------------------------------------------------------------------------- #
        #                          reset default options                               #
        # ---------------------------------------------------------------------------- #
        self.default_options: Dict[str, Any] = {}
        if weather_variability:
            self.default_options['weather_variability'] = weather_variability
        if initial_context:
            self.default_options['initial_context'] = initial_context

        # ---------------------------------------------------------------------------- #
        #                                    Spaces                                    #
        # ---------------------------------------------------------------------------- #
        self._observation_space = gym.spaces.Box(
            low=-5e7,
            high=5e7,
            shape=(len(self.observation_variables),),
            dtype=np.float32,
        )
        self._action_space = action_space

        # ---------------------------------------------------------------------------- #
        #                                    Reward                                    #
        # ---------------------------------------------------------------------------- #
        self.reward_kwargs = reward_kwargs
        self.reward_fn = reward(**reward_kwargs)

        self._check_env()
        self.save_config()

        self.logger.info('Environment created successfully.')

    # ---------------------------------------------------------------------------- #
    #                                 Setup helpers                                #
    # ---------------------------------------------------------------------------- #

    @staticmethod
    def _new_history_rng(seed: Optional[int]) -> np.random.Generator:
        if seed is None:
            return np.random.Generator(np.random.PCG64())
        return np.random.Generator(np.random.PCG64([int(seed), 0x5E7]))

    @staticmethod
    def _surrogate_file(directory: str, file_name: str) -> str:
        if os.path.isabs(file_name) and os.path.isfile(file_name):
            return file_name
        if not os.path.isabs(directory):
            directory = os.path.join(SURROGATES_PATH, directory)
        path = os.path.join(directory, file_name)
        if not os.path.isfile(path):
            raise FileNotFoundError(f'Surrogate file not found: {path}')
        return path

    def _load_surrogate(self, cfg: Dict[str, Any]) -> None:
        directory = cfg.get('directory', '')
        self._model_path = self._surrogate_file(directory, cfg['model'])
        self._config_path = self._surrogate_file(directory, cfg['config'])
        network = load_surrogate_network(self._model_path)
        self.surrogate = SurrogateTransition(
            self._model_path,
            self._config_path,
            case=cfg.get('training_case'),
            network=network,
        )
        s = self.surrogate
        self._i_state_in_row = [s.columns.index(c) for c in s.state_columns]

        # Initial histories
        histories_path = self._surrogate_file(directory, cfg['initial_histories'])
        with np.load(histories_path) as data:
            columns = [str(c) for c in data['columnas']]
            keys = cfg.get('history_keys') or [
                k
                for k in data.files
                if k != 'columnas' and data[k].ndim == 3 and data[k].dtype.kind == 'f'
            ]
            pool = np.concatenate([data[k] for k in keys], axis=0)
        order = [columns.index(c) for c in s.columns]
        self.initial_histories = pool[:, :, order].astype(np.float64)
        self.history_keys = list(keys)
        if self.initial_histories.shape[1] < s.min_start_row:
            raise ValueError(
                f'Initial histories have {self.initial_histories.shape[1]} rows; the surrogate '
                f'needs {s.min_start_row} rows before the first prediction.'
            )

        # Exogenous inputs: encoded hour and weather of the timestep
        for name in s.exogenous:
            if name not in ('hour_cos', 'hour_sin') and name not in EPW_WEATHER_COLUMNS:
                raise ValueError(f'Unsupported surrogate exogenous input: {name}.')

        self.default_water_temperature = float(
            cfg.get('supply_water_temperature', 35.0)
        )

    def _setup_time_axis(self) -> None:
        """Rows of the episode: row 0 is the first row of the initial histories."""
        rp = self.model.runperiod
        n = int(rp['n_steps_per_hour'])
        if 60 % self.surrogate.step_minutes or n != 60 // self.surrogate.step_minutes:
            raise ValueError(
                f'The surrogate works with {self.surrogate.step_minutes}-minute timesteps but '
                f'the building has {n} timesteps per hour (set building_config.timesteps_per_hour).'
            )
        self._steps_per_hour = n
        self._steps_per_day = 24 * n
        start = date(rp['start_year'], rp['start_month'], rp['start_day'])
        end = date(rp['end_year'], rp['end_month'], rp['end_day'])
        month, day = self.surrogate_config.get('history_start', [10, 1])
        history_start = date(start.year, int(month), int(day))
        if history_start > start:
            history_start = date(start.year - 1, int(month), int(day))
        self._history_start = history_start
        self._end = end
        self._first_row = max(
            self.surrogate.min_start_row,
            (start - history_start).days * self._steps_per_day,
        )
        self._n_rows = ((end - history_start).days + 1) * self._steps_per_day
        if self._first_row >= self._n_rows:
            raise ValueError(
                f'Run period {start} - {end} ends before the first timestep the surrogate can '
                f'simulate ({history_start + timedelta(days=self._first_row // self._steps_per_day)}).'
            )
        self._row_offset_hours = (start - history_start).days * 24.0
        if self._first_row > self.surrogate.min_start_row:
            self.logger.info(
                f'Episodes start on {start}: the surrogate is warmed up with a rule-based '
                f'controller from {history_start + timedelta(days=1)}.'
            )
        elif start == history_start:
            self.logger.info(
                f'The surrogate starts from real histories of {history_start}: the agent controls '
                f'the building from {history_start + timedelta(days=1)}.'
            )

    def _setup_hydraulics(self, cfg: Dict[str, Any]) -> None:
        s = self.surrogate
        circuits_cfg = cfg.get('circuits') or {}
        missing = [c for c in s.flow_columns if c not in circuits_cfg]
        if missing:
            raise ValueError(
                f'surrogate_config.circuits must describe the circuits {missing}.'
            )
        radiants = self.model.building['ZoneHVAC:LowTemperatureRadiant:VariableFlow']
        designs = self.model.building.get(
            'ZoneHVAC:LowTemperatureRadiant:VariableFlow:Design', {}
        )
        by_lower = {k.lower(): k for k in radiants}

        self._circuits = list(s.flow_columns)
        max_flow, control_types, ranges, radiant_names = [], [], [], []
        self._control_columns, self._setpoint_sources = [], []
        for col in self._circuits:
            c = circuits_cfg[col]
            name = by_lower.get(str(c['radiant_system']).lower())
            if name is None:
                raise ValueError(
                    f'Radiant system {c["radiant_system"]} not in building model.'
                )
            radiant = radiants[name]
            radiant_names.append(name)
            volume = radiant.get('maximum_hot_water_flow')
            if not isinstance(volume, (int, float)):
                raise ValueError(
                    f'{name}: maximum_hot_water_flow is {volume!r}; the surrogate environment '
                    'needs a numeric value (set it in weather_conf).'
                )
            max_flow.append(EPLUS_HOT_WATER_DENSITY * float(volume))
            design = designs.get(radiant.get('design_object', ''), {})
            control_types.append(design.get('setpoint_control_type', 'HalfFlowPower'))
            ranges.append(float(design.get('heating_control_throttling_range', 2.0)))
            if c['zone_temperature'] not in s.state_columns:
                raise ValueError(
                    f'{col}: zone_temperature {c["zone_temperature"]} is not a surrogate output.'
                )
            self._control_columns.append(c['zone_temperature'])
            setpoint = c['setpoint']
            if isinstance(setpoint, str):
                if setpoint not in self.context_variables:
                    raise ValueError(
                        f'{col}: setpoint {setpoint} is not a context variable.'
                    )
                self._setpoint_sources.append(self.context_variables.index(setpoint))
            else:
                self._setpoint_sources.append(float(setpoint))
        if len(set(control_types)) > 1 or len(set(ranges)) > 1:
            raise ValueError(
                'All radiant circuits must share setpoint control type and throttling range.'
            )

        splitter_order = cfg.get('splitter_order')
        if not splitter_order:
            splitter_order = self._splitter_order_from_building(radiant_names)
        self.hydraulics = RadiantHydraulics(
            circuits=self._circuits,
            max_mass_flow=max_flow,
            splitter_order=splitter_order,
            setpoint_control_type=control_types[0],
            throttling_range=ranges[0],
        )
        self._i_control = [s.state_columns.index(c) for c in self._control_columns]

    def _splitter_order_from_building(self, radiant_names: List[str]) -> List[str]:
        """Circuits in the order of the demand splitter that feeds the radiant branches."""
        building = self.model.building
        branch_of = {}
        for branch_name, branch in building.get('Branch', {}).items():
            for component in branch.get('components', []):
                if (
                    component.get('component_object_type', '').lower()
                    == 'zonehvac:lowtemperatureradiant:variableflow'
                    and 'hot water'
                    in component.get('component_inlet_node_name', '').lower()
                ):
                    branch_of[branch_name.lower()] = component['component_name'].lower()
        for splitter in building.get('Connector:Splitter', {}).values():
            outlets = [
                branch_of.get(b['outlet_branch_name'].lower())
                for b in splitter.get('branches', [])
            ]
            names = [r.lower() for r in radiant_names]
            if sorted(o for o in outlets if o) == sorted(names) and None not in outlets:
                return [self._circuits[names.index(o)] for o in outlets]
        self.logger.warning(
            'Hot water demand splitter not found in the building model: circuits order used '
            'instead (set surrogate_config.splitter_order).'
        )
        return list(self._circuits)

    def _setup_actions(self) -> None:
        s = self.surrogate
        self._action_flow_index: List[Optional[int]] = [None] * len(self._circuits)
        self._action_water_index: Optional[int] = None
        for i, name in enumerate(self.action_variables):
            if name in self._circuits:
                self._action_flow_index[self._circuits.index(name)] = i
            elif name == s.water_column:
                self._action_water_index = i
            else:
                raise ValueError(
                    f'Action variable {name} is not supported by the surrogate (valid: '
                    f'{self._circuits + [s.water_column]}).'
                )
        n_flow_actions = sum(i is not None for i in self._action_flow_index)
        if n_flow_actions not in (0, len(self._circuits)):
            raise ValueError(
                'Either all circuit flows or none of them must be actions.'
            )
        self._internal_flow_control = n_flow_actions == 0
        if self._internal_flow_control:
            self.logger.info(
                'Radiant flows are not actions: EnergyPlus internal flow control is emulated.'
            )

    def _setup_observation(self) -> None:
        """Source of every observation variable."""
        s = self.surrogate
        sources = []
        for name in self.time_variables:
            if name not in SUPPORTED_TIME_VARIABLES:
                raise ValueError(
                    f'Time variable {name} not supported (valid: {SUPPORTED_TIME_VARIABLES}).'
                )
            sources.append(('time', name))
        for name, (eplus_variable, _) in self.variables.items():
            if name in s.state_columns:
                sources.append(('state', s.state_columns.index(name)))
            elif eplus_variable in EPLUS_WEATHER_VARIABLES:
                sources.append(('weather', EPLUS_WEATHER_VARIABLES[eplus_variable]))
            elif name in self._circuits:
                sources.append(('flow', self._circuits.index(name)))
            elif name == s.water_column:
                sources.append(('water', None))
            elif name in self.context_variables:
                sources.append(('context', self.context_variables.index(name)))
            else:
                raise ValueError(
                    f'Observation variable {name} ({eplus_variable}) is not provided by the '
                    f'surrogate. Valid: outdoor variables {list(EPLUS_WEATHER_VARIABLES)}, '
                    f'surrogate outputs {s.state_columns}, flows {self._circuits}, '
                    f'{s.water_column} and context variables {self.context_variables}.'
                )
        if self.meters:
            raise ValueError('Meters are not supported by the surrogate environment.')
        self._obs_sources = sources

    # ---------------------------------------------------------------------------- #
    #                                     RESET                                    #
    # ---------------------------------------------------------------------------- #
    def reset(
        self, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Reset the environment.

        Args:
            seed (Optional[int]): Seed for the episode generator (ignored if the environment was
                created with a seed), as in EplusEnv.
            options (Optional[Dict[str, Any]]): ``weather_variability`` and ``initial_context``
                as in EplusEnv (if any of them is given, the default options are not used).
                ``initial_history`` (array ``(rows, columns)`` in the column order of the
                surrogate) or ``history_index`` (index in ``initial_histories``) choose the
                initial history; by default it is sampled at random.

        Returns:
            Tuple[np.ndarray, Dict[str, Any]]: Observation of the last timestep before the agent
            takes control and info dictionary.
        """
        if not self.seed:
            # Same semantics as EplusEnv for np_random (weather noise and wrappers)
            if seed is not None:
                self.np_random = np.random.Generator(np.random.PCG64(seed))
                self._history_rng = self._new_history_rng(seed)
            else:
                self.np_random = np.random.Generator(np.random.PCG64())
            self.model.np_random = self.np_random

        options = dict(options or {})
        history_options = {
            k: options.pop(k)
            for k in ('initial_history', 'history_index')
            if k in options
        }
        reset_options = options if options else self.default_options

        self.episode += 1
        self.timestep = 0

        self.simple_printer.info(
            '#----------------------------------------------------------------------------------------------#'
        )
        self.logger.info('Starting a new episode.')
        self.logger.info(f'Episode {self.episode}: {self.name}')
        self.simple_printer.info(
            '#----------------------------------------------------------------------------------------------#'
        )

        # Weather of the episode (same files and noise as EplusEnv)
        self.episode_dir = self.model.set_episode_working_dir()
        self.model.update_weather_path()
        weather_path = self.model.apply_weather_variability(
            weather_variability=reset_options.get('weather_variability')
        )
        weather = Weather()
        weather.read(weather_path)
        self._weather = eplus_timestep_weather(
            weather, self._history_start, self._end, self._steps_per_hour
        )
        self._episode_weather_path = weather_path

        # Context
        self._current_context = None
        self._pending_context = None
        if reset_options.get('initial_context'):
            self.update_context(reset_options['initial_context'])
        self._apply_pending_context()

        # Initial state
        history = self._initial_history(history_options)
        self.surrogate.reset(history)
        self._state = self._last_state()
        last = self.surrogate.last_row
        ix = self.surrogate.columns.index
        self._flows = last[[ix(c) for c in self._circuits]].copy()
        self._water_temperature = float(last[ix(self.surrogate.water_column)])
        self._row = self.surrogate.min_start_row - 1
        self._done = False
        self._started = True
        self._warm_up()

        obs = self._observation()
        info = self._time_info()
        info.update({'timestep': self.timestep})
        self.last_obs = obs
        self.last_info = info

        self.logger.info(f'Episode {self.episode} started.')
        return np.fromiter(obs.values(), dtype=np.float32), info

    def _initial_history(self, options: Dict[str, Any]) -> np.ndarray:
        if 'initial_history' in options:
            history = np.asarray(options['initial_history'], dtype=np.float64)
            if history.ndim != 2 or history.shape[1] != len(self.surrogate.columns):
                raise ValueError(
                    f'initial_history must be (rows, {len(self.surrogate.columns)}).'
                )
            if len(history) != self.surrogate.min_start_row:
                raise ValueError(
                    f'initial_history must have {self.surrogate.min_start_row} rows starting '
                    f'at {self._history_start} 00:00.'
                )
            self.history_index = None
            return history
        if 'history_index' in options:
            index = int(options['history_index'])
        else:
            index = int(self._history_rng.integers(len(self.initial_histories)))
        self.history_index = index
        return self.initial_histories[index][: self.surrogate.min_start_row]

    def _warm_up(self) -> None:
        """Rule-based control from the end of the history to the start of the run period."""
        n_warmup = self._first_row - self.surrogate.min_start_row
        if n_warmup <= 0:
            return
        for _ in range(n_warmup):
            setpoints = self._setpoints()
            if self._internal_flow_control:
                commanded = None
            else:
                below = self._state[self._i_control] < setpoints
                commanded = np.where(below, self.hydraulics.max_mass_flow, 0.0)
            self._advance(commanded, self.default_water_temperature)
            if self._done:
                self.logger.warning('Surrogate diverged during the warm-up period.')
                break

    # ---------------------------------------------------------------------------- #
    #                                     STEP                                     #
    # ---------------------------------------------------------------------------- #
    def step(
        self, action: np.ndarray
    ) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """Simulate one timestep with the surrogate.

        Args:
            action (np.ndarray): Action selected by the agent.

        Returns:
            Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]: Observation, reward,
            terminated, truncated and info, as in EplusEnv. The episode is truncated at the end
            of the run period or when the surrogate diverges (``info['surrogate_diverged']``).
        """
        self.timestep += 1
        terminated, truncated = False, False

        if not self._action_space.contains(action):
            self.logger.error(
                f'Invalid action: {action} (check type is np.ndarray with np.float32 values too)'
            )
            raise ValueError(
                f'Action {action} is not valid for {self._action_space} '
                '(check type is np.ndarray with np.float32 values too)'
            )
        if self._weather is None:
            raise RuntimeError('Call reset() before step().')

        if self._done:
            self.logger.debug(
                'Trying STEP in a finished episode, changing TRUNCATED flag to TRUE.'
            )
            truncated = True
            self.timestep -= 1
            obs = self.last_obs
            info = dict(self.last_info)
        else:
            self.last_action = action
            self._apply_pending_context()
            values = np.asarray(action, dtype=np.float64).ravel()
            if self._internal_flow_control:
                commanded = None
            else:
                commanded = np.array([values[i] for i in self._action_flow_index])
            water = (
                float(values[self._action_water_index])
                if self._action_water_index is not None
                else self.default_water_temperature
            )
            surrogate_info = self._advance(commanded, water)
            if surrogate_info['diverged']:
                self.logger.warning(
                    f'Surrogate diverged at {self._time_info()} (timestep {self.timestep}): '
                    'episode truncated.'
                )
            truncated = self._done
            obs = self._observation()
            info = self._time_info()
            info.update(
                {
                    'surrogate_diverged': bool(surrogate_info['diverged']),
                    'surrogate_ood_inputs': len(surrogate_info['inputs_out_of_range']),
                    'surrogate_ood_outputs': len(
                        surrogate_info['outputs_out_of_range']
                    ),
                }
            )
            self.last_obs = obs

        reward, rw_terms = self.reward_fn(obs)
        info.update({'action': np.asarray(action).tolist(), 'timestep': self.timestep})
        info.update(rw_terms)
        self.last_info = info

        return (
            np.fromiter(obs.values(), dtype=np.float32),
            reward,
            terminated,
            truncated,
            info,
        )

    def _advance(self, commanded: Optional[np.ndarray], water: float) -> Dict[str, Any]:
        """Simulate the next row."""
        row = self._row + 1
        setpoints = self._setpoints()
        flows = self.hydraulics(commanded, self._state[self._i_control], setpoints)
        s = self.surrogate
        action = {s.water_column: water, **dict(zip(self._circuits, flows))}
        weather = self._weather
        hour = weather.calendar['hour'][row]
        exogenous = {}
        for name in s.exogenous:
            if name == 'hour_cos':
                exogenous[name] = np.cos(2.0 * np.pi * hour / 24.0)
            elif name == 'hour_sin':
                exogenous[name] = np.sin(2.0 * np.pi * hour / 24.0)
            else:
                exogenous[name] = weather.values[name][row]
        _, info = s.step(action, exogenous)
        self._row = row
        self._state = self._last_state()
        self._flows = flows
        self._water_temperature = water
        if info['diverged'] or row >= self._n_rows - 1:
            self._done = True
        return info

    # ---------------------------------------------------------------------------- #
    #                                    Helpers                                   #
    # ---------------------------------------------------------------------------- #

    def _last_state(self) -> np.ndarray:
        return self.surrogate.last_row[self._i_state_in_row]

    def _setpoints(self) -> np.ndarray:
        context = self._current_context
        values = []
        for source in self._setpoint_sources:
            if isinstance(source, int):
                values.append(
                    self.DEFAULT_SETPOINT if context is None else float(context[source])
                )
            else:
                values.append(source)
        return np.array(values)

    def _apply_pending_context(self) -> None:
        if self._pending_context is not None:
            self._current_context = self._pending_context
            self._pending_context = None

    def _observation(self) -> Dict[str, float]:
        row = self._row
        weather = self._weather
        context = self._current_context
        obs = {}
        for name, (kind, key) in zip(self.observation_variables, self._obs_sources):
            if kind == 'time':
                value = weather.calendar[key][row]
            elif kind == 'weather':
                value = weather.values[key][row]
            elif kind == 'state':
                value = self._state[key]
            elif kind == 'flow':
                value = self._flows[key]
            elif kind == 'water':
                value = self._water_temperature
            else:
                value = self.DEFAULT_SETPOINT if context is None else context[key]
            obs[name] = float(value)
        return obs

    def _time_info(self) -> Dict[str, Any]:
        row = self._row
        calendar = self._weather.calendar
        return {
            'time_elapsed(hours)': (row + 1) / self._steps_per_hour
            - self._row_offset_hours,
            'month': int(calendar['month'][row]),
            'day': int(calendar['day_of_month'][row]),
            'hour': int(calendar['hour'][row]),
            'is_raining': bool(self._weather.is_raining[row]),
        }

    # ---------------------------------------------------------------------------- #
    #                       REAL-TIME BUILDING CONTEXT UPDATE                      #
    # ---------------------------------------------------------------------------- #
    def update_context(
        self, context_values: Union[np.ndarray, List[float], Dict[str, float]]
    ) -> None:
        """Update the context (e.g. setpoints). As in EplusEnv, the values apply from the next
        step on (an update right after reset applies from the first step).

        Args:
            context_values: Full vector in the order of ``context_variables`` or a dict with
                the variables to change.
        """
        if isinstance(context_values, dict):
            if self.last_context.size == 0:
                raise ValueError(
                    'Initial context is empty, please provide a valid initial context '
                    '(initial_context argument) before doing a partial context update, '
                    'or use the full vector update.'
                )
            base = self.last_context.astype(np.float32, copy=True)
            for var_name, value in context_values.items():
                if var_name not in self.context:
                    self.logger.warning(
                        f'Unknown context variable "{var_name}". Known variables are: '
                        f'{self.context_variables}'
                    )
                    continue
                base[self.context_variables.index(var_name)] = float(value)
            context_values = base

        values = np.asarray(context_values, dtype=np.float32).ravel()
        if len(values) != len(self.context):
            raise ValueError(
                f'Context values {list(values)} do not match context variables '
                f'{self.context_variables}.'
            )
        self._pending_context = values.copy()
        self.last_context = values.copy()

    # ---------------------------------------------------------------------------- #
    #                           Environment functionality                          #
    # ---------------------------------------------------------------------------- #

    def render(self, mode: str = 'human') -> None:
        """Environment rendering (not implemented)."""
        pass

    def close(self) -> None:
        """Close the environment."""
        self._done = True
        self._started = False
        self.logger.info(f'Environment closed. [{self.name}]')

    def save_config(self) -> None:
        """Save environment configuration as a YAML file."""
        with open(f'{self.workspace_path}/env_config.pyyaml', 'w') as f:
            yaml.dump(
                data=self.unwrapped, stream=f, default_flow_style=False, sort_keys=False
            )

    def _check_env(self) -> None:
        if len(self.action_variables) != self._action_space.shape[0]:
            raise ValueError(
                f'Action space has {self._action_space.shape[0]} variables but '
                f'{len(self.action_variables)} action variables were specified.'
            )
        initial_context = self.default_options.get('initial_context')
        if self.context_variables and not initial_context:
            self.logger.warning(
                f'No initial context: context variables are {self.DEFAULT_SETPOINT} until '
                'the first context update.'
            )
        if initial_context and len(initial_context) != len(self.context_variables):
            raise ValueError(
                f'Initial context values must match context variables '
                f'{self.context_variables}, got {initial_context}.'
            )
        for name, params in (
            self.default_options.get('weather_variability') or {}
        ).items():
            if not isinstance(params, tuple) or len(params) not in (3, 4):
                raise ValueError(
                    f'Invalid weather variability for {name}: {params}. It must be a tuple '
                    'of 3 or 4 elements.'
                )

    def set_seed(self, seed: Optional[int]) -> None:
        """Set seed for random number generators.

        Args:
            seed (Optional[int]): Seed for random number generator.
        """
        self.seed = seed
        self.np_random = np.random.Generator(np.random.PCG64(self.seed))
        self._history_rng = self._new_history_rng(seed)
        self.model.np_random = self.np_random

    def get_obs_dict(self, obs: np.ndarray) -> Dict[str, float]:
        """Get the observation as a dictionary.

        Args:
            obs (np.ndarray): Observation array.

        Returns:
            Dict[str, float]: Observation variable names and values.
        """
        obs_vars = self.get_wrapper_attr('observation_variables')
        assert len(obs) == len(
            obs_vars
        ), 'Observation array length does not match observation variables length'
        return dict(zip(obs_vars, obs))

    # ---------------------------------- Spaces ---------------------------------- #

    @property  # pragma: no cover
    def action_space(self) -> gym.spaces.Space[Any]:
        return getattr(self, '_action_space')

    @action_space.setter  # pragma: no cover
    def action_space(self, space: gym.spaces.Space[Any]):
        self._action_space = space

    @property  # pragma: no cover
    def observation_space(self) -> gym.spaces.Space[Any]:
        return getattr(self, '_observation_space')

    @observation_space.setter  # pragma: no cover
    def observation_space(self, space: gym.spaces.Space[Any]):
        self._observation_space = space

    @property  # pragma: no cover
    def is_discrete(self) -> bool:
        return not isinstance(self.action_space, gym.spaces.Box)

    # --------------------------------- Episode ---------------------------------- #

    @property  # pragma: no cover
    def is_running(self) -> bool:
        """True from the first reset until the environment is closed (as in EplusEnv, whose
        simulator thread lives until the next reset or close). Loggers rely on it to dump the
        data of the previous episode."""
        return self._started

    @property  # pragma: no cover
    def episode_done(self) -> bool:
        """True when the current episode has ended (end of run period or divergence)."""
        return self._done

    @property  # pragma: no cover
    def runperiod(self) -> Dict[str, int]:
        return self.model.runperiod

    @property  # pragma: no cover
    def step_size(self) -> float:
        return self.model.step_size

    @property  # pragma: no cover
    def timestep_per_episode(self) -> int:
        """Agent steps per episode (the last one is truncated)."""
        return self._n_rows - self._first_row

    @property  # pragma: no cover
    def episode_length(self) -> float:
        """Simulated seconds controlled by the agent in an episode."""
        return self.timestep_per_episode * self.step_size

    @property  # pragma: no cover
    def zone_names(self) -> list:
        return self.model.zone_names

    @property  # pragma: no cover
    def schedulers(self) -> Dict[str, Dict[str, Union[str, Dict[str, str]]]]:
        return self.model.schedulers

    # ----------------------------------- Paths ---------------------------------- #

    @property  # pragma: no cover
    def workspace_path(self) -> str:
        return self.model.workspace_path

    @property  # pragma: no cover
    def episode_path(self) -> Optional[str]:
        return self.model.episode_path

    @property  # pragma: no cover
    def building_path(self) -> str:
        return self.model.building_path

    @property  # pragma: no cover
    def weather_path(self) -> str:
        return self.model.weather_path

    @property  # pragma: no cover
    def ddy_path(self) -> Optional[str]:
        return self.model.ddy_path

    @property  # pragma: no cover
    def idd_path(self) -> Optional[str]:
        return self.model.idd_path

    # ---------------------------- formats and prints ---------------------------- #

    def to_dict(self) -> Dict[str, Any]:  # pragma: no cover
        """Convert the environment instance to a Python dictionary.

        Returns:
            Dict[str, Any]: Environment configuration.
        """
        return {
            'building_file': self.building_file,
            'weather_files': self.weather_files,
            'weather_conf': self.weather_conf,
            'action_space': self.action_space,
            'time_variables': self.time_variables,
            'variables': self.variables,
            'meters': self.meters,
            'actuators': self.actuators,
            'context': self.context,
            'initial_context': self.default_options.get('initial_context'),
            'weather_variability': self.default_options.get('weather_variability'),
            'reward': self.reward_fn.__class__,
            'reward_kwargs': self.reward_kwargs,
            'max_ep_store': self.max_ep_store,
            'env_name': self.name,
            'building_config': self.building_config,
            'seed': self.seed,
            'surrogate_config': self.surrogate_config,
        }

    @classmethod  # pragma: no cover
    def from_dict(cls, data):
        return cls(**data)

    def to_str(self):  # pragma: no cover
        print(f"""
    #==================================================================================#
        ENVIRONMENT NAME: {self.name} (surrogate model)
    #==================================================================================#
    - Building file: {self.building_path}
    - Surrogate network: {self._model_path}
    - Weather file(s): {self.weather_files}
    - Episodes executed: {self.episode}
    - Workspace directory: {self.workspace_path}
    - Reward function: {self.reward_fn}
    - Reset default options: {self.default_options}
    - Run period: {self.runperiod}
    - Agent steps per episode: {self.timestep_per_episode}
    - Timestep size (seconds): {self.step_size}
    - Radiant flows: {'EnergyPlus internal control' if self._internal_flow_control else 'actions'}
    - Observation variables: {self.observation_variables}
    - Action variables: {self.action_variables}
    #==================================================================================#
    """)
