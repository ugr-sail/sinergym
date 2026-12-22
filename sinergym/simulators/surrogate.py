"""Data-driven surrogate that replaces EnergyPlus in the RL-building loop.

This module groups the pieces used by :class:`~sinergym.envs.SurrogateEnv` instead of the
EnergyPlus simulator:

* :class:`SurrogateTransition`: learned transition function. It predicts the building state
  at the end of one EnergyPlus zone timestep from a window of past rows.
* :class:`RadiantHydraulics`: turns the hot-water flows commanded by the agent into the flows
  EnergyPlus reports at the radiant circuit inlet nodes (radiant system control and plant flow
  resolution). The surrogate was trained with the reported node flows, not with the commanded
  actuator values, so this conversion is part of the transition.
* :func:`eplus_timestep_weather`: weather at timestep resolution computed from an EPW file
  exactly as EnergyPlus does (sub-hourly interpolation, solar radiation set to zero while the
  sun is down) plus the calendar of every timestep.
"""

import contextlib
import json
import logging
import os
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from sinergym.utils.constants import LOG_SIM_LEVEL
from sinergym.utils.logger import TerminalLogger

logger = TerminalLogger().getLogger(name='SURROGATE', level=LOG_SIM_LEVEL)

# ---------------------------------------------------------------------------- #
#                               Network loading                                #
# ---------------------------------------------------------------------------- #


def _import_torch():
    try:
        import torch
    except ImportError as err:  # pragma: no cover
        raise ImportError(
            'The surrogate model requires PyTorch (CPU build is enough). '
            'Install it with "pip install torch" or "pip install sinergym[surrogate]".'
        ) from err
    return torch


@contextlib.contextmanager
def _quiet_torch_export():
    """Silence the deserialization warnings that recent torch versions print when they load
    a .pt2 archive saved with an older torch release (the archive still loads)."""
    loggers = [logging.getLogger(name) for name in ('torch.export', 'torch._export')]
    levels = [lg.level for lg in loggers]
    for lg in loggers:
        lg.setLevel(logging.ERROR)
    try:
        yield
    finally:
        for lg, level in zip(loggers, levels):
            lg.setLevel(level)


def load_surrogate_network(model_path: str) -> Any:
    """Load the surrogate network for CPU inference.

    ``.pt2`` files (``torch.export``) are tried first. If loading fails and a TorchScript file
    with the same name and ``.pt`` extension exists, that one is used instead (both formats hold
    the same weights).

    Args:
        model_path (str): Path to the ``.pt2`` or ``.pt`` file.

    Returns:
        Any: Callable torch module that maps a ``(1, k, n_inputs)`` float32 tensor to a
        ``(1, n_outputs)`` tensor.
    """
    torch = _import_torch()
    model_path = str(model_path)
    if model_path.endswith('.pt2'):
        try:
            with _quiet_torch_export():
                return torch.export.load(model_path).module()
        except Exception as err:
            fallback = model_path[:-1]
            if not os.path.isfile(fallback):
                raise
            logger.warning(
                f'Could not load {os.path.basename(model_path)} with torch '
                f'{torch.__version__} ({type(err).__name__}); using the TorchScript copy '
                f'{os.path.basename(fallback)}.'
            )
            model_path = fallback
    return torch.jit.load(model_path, map_location='cpu').eval()


# ---------------------------------------------------------------------------- #
#                             Surrogate transition                             #
# ---------------------------------------------------------------------------- #


class SurrogateTransition:
    """Learned transition function of the building (one EnergyPlus zone timestep).

    Port of the ``SurrogateTransition`` class delivered with the surrogate model (same numeric
    pipeline). One episode per instance. The instance keeps the last ``k`` rows of inputs, in
    physical units and in the column order of the surrogate configuration (``self.columns``).
    Row *t* holds the state at the end of timestep *t* and the actions, hour and weather during
    timestep *t*. In every :meth:`step` it:

    1. builds the window: state of rows ``t-k ... t-1`` and actions, hour and weather of rows
       ``t-k+1 ... t`` (the ones of row ``t`` are the arguments of :meth:`step`);
    2. scales the window, runs the network and unscales the prediction;
    3. applies the valve rules: with every flow <= 0, heat pump electricity is 0, the heat pump
       inlet temperature keeps its previous value and the outlet temperature equals the inlet
       one; otherwise the outlet temperature is the supply water temperature;
    4. appends row ``t`` to the window (feedback) and drops the oldest one.
    """

    def __init__(
        self,
        model_path: str,
        config_path: str,
        case: Optional[str] = None,
        range_tolerance: float = 1e-6,
        network: Any = None,
    ):
        """
        Args:
            model_path (str): ``.pt2`` (torch.export) or ``.pt`` (TorchScript) network file.
            config_path (str): ``surrogate_config.json`` delivered with the network.
            case (Optional[str]): Training case (``'caso1'``, ``'caso2'`` or ``'caso3'``) whose
                ranges are used to flag inputs and outputs outside the training data. None uses
                the union of all cases.
            range_tolerance (float): Relative tolerance of the training-range checks (the stored
                limits are rounded, so values equal to a limit can exceed it by a few ULPs).
            network (Any): Already loaded network, to share it between instances. If None, it is
                loaded from ``model_path``.
        """
        with open(config_path, encoding='utf-8') as f:
            cfg = json.load(f)
        self.config = cfg
        self.k = int(cfg['ventana']['k'])
        # First row that can be predicted with the accuracy reported in validation
        self.min_start_row = int(cfg['ventana'].get('arranque_validado', self.k))
        self.step_minutes = int(cfg['modelo'].get('paso_min', 30))
        self.columns: List[str] = [e['nombre'] for e in cfg['entradas']]
        self.outputs: List[str] = [s['columna'] for s in cfg['salidas']]
        self.actions: List[str] = list(cfg['acciones'])
        self.exogenous: List[str] = list(cfg['exogenas'])
        rules = cfg['reglas']
        self.t_out = rules['columna_t_out']
        self.flow_columns: List[str] = list(rules['caudales'])
        self.water_column: str = rules['columna_agua']
        self.state_columns: List[str] = self.outputs + [self.t_out]

        ix = self.columns.index
        self._known = [ix(e['nombre']) for e in cfg['entradas'] if e['adelantada']]
        self._i_act = [ix(c) for c in self.actions]
        self._i_exo = [ix(c) for c in self.exogenous]
        self._i_out = [ix(c) for c in self.outputs]
        self._i_state = self._i_out + [ix(self.t_out)]
        self._i_flows = [ix(c) for c in self.flow_columns]
        self._i_water = ix(self.water_column)
        self._i_tin = ix(rules['columna_t_in'])
        self._i_tout = ix(self.t_out)
        self._o_elec = self.outputs.index(rules['columna_elec'])
        self._o_tin = self.outputs.index(rules['columna_t_in'])
        self._i_watch = [ix(c) for c in rules['divergencia']['columnas']]
        self._t_min, self._t_max = rules['divergencia']['rango_C']

        scaling = cfg['escalado']
        self._x_mean = np.asarray(scaling['x_media'], dtype=np.float64)
        self._x_scale = np.asarray(scaling['x_escala'], dtype=np.float64)
        self._y_mean = np.asarray(scaling['y_media'], dtype=np.float64)
        self._y_scale = np.asarray(scaling['y_escala'], dtype=np.float64)
        if self._x_mean.shape != (self.k, len(self.columns)):
            raise ValueError(
                f'Surrogate config: x scaling shape {self._x_mean.shape} does not match '
                f'({self.k}, {len(self.columns)}).'
            )

        ranges = cfg['rangos_train']
        cases = [case] if case else list(ranges)
        unknown = [c for c in cases if c not in ranges]
        if unknown:
            raise ValueError(
                f'Surrogate config: unknown case(s) {unknown}; available: {list(ranges)}.'
            )
        self.case = case
        lo = np.array([min(ranges[c][col][0] for c in cases) for col in self.columns])
        hi = np.array([max(ranges[c][col][1] for c in cases) for col in self.columns])
        tol = range_tolerance * np.maximum(1.0, np.maximum(np.abs(lo), np.abs(hi)))
        self.train_min = lo
        self.train_max = hi
        self._lo = lo - tol
        self._hi = hi + tol
        self._i_inputs = self._i_act + self._i_exo

        self.net = (
            network if network is not None else load_surrogate_network(model_path)
        )
        self._torch = _import_torch()
        self._buf: Optional[np.ndarray] = None
        self.diverged = False

    # --------------------------------- API ---------------------------------- #

    def reset(
        self, history: Union[np.ndarray, Sequence[Sequence[float]]]
    ) -> Dict[str, float]:
        """Start an episode.

        Args:
            history: ``(n >= k, n_columns)`` real rows in physical units, columns in the order
                of ``self.columns``. Only the last ``k`` rows are used.

        Returns:
            Dict[str, float]: State (outputs and heat pump outlet temperature) of the last row.
        """
        h = np.asarray(history, dtype=np.float64)
        if h.ndim != 2 or h.shape[1] != len(self.columns) or h.shape[0] < self.k:
            raise ValueError(
                f'history: expected (>= {self.k}, {len(self.columns)}) rows, got {h.shape}.'
            )
        self._buf = h[-self.k :].copy()
        self.diverged = False
        return self._state(self._buf[-1])

    def step(
        self,
        action: Union[Dict[str, float], Sequence[float]],
        exogenous: Union[Dict[str, float], Sequence[float]],
    ) -> Tuple[Dict[str, float], Dict[str, Any]]:
        """Predict the next row.

        Args:
            action: Values of ``self.actions`` (supply water temperature in C and flows in kg/s
                as EnergyPlus reports them), as a dict or in the order of ``self.actions``.
            exogenous: Values of ``self.exogenous`` (encoded hour and weather of the timestep),
                as a dict or in the order of ``self.exogenous``.

        Returns:
            Tuple[Dict[str, float], Dict[str, Any]]: State in physical units and diagnostics:
            ``valves_closed`` (all flows <= 0), ``diverged`` (a watched temperature left its
            valid range or is not finite; it stays True until the next reset),
            ``inputs_out_of_range`` and ``outputs_out_of_range`` (names outside the training
            data ranges).
        """
        if self._buf is None:
            raise RuntimeError('Call reset() before step().')

        row = np.full(len(self.columns), np.nan)
        row[self._i_act] = self._vector(action, self.actions)
        row[self._i_exo] = self._vector(exogenous, self.exogenous)

        # 1. Window: state of t-k ... t-1; known inputs shifted one row ahead (last: row t)
        win = self._buf.copy()
        win[:-1, self._known] = self._buf[1:, self._known]
        win[-1, self._known] = row[self._known]

        # 2. Scaling, network and unscaling (same float32/float64 sequence as in training)
        x = win.astype(np.float32)
        x = (x.astype(np.float64) - self._x_mean).astype(np.float32)
        x = (x.astype(np.float64) / self._x_scale).astype(np.float32)
        with self._torch.no_grad():
            y = self.net(self._torch.from_numpy(x[None])).numpy()[0]
        y = (y.astype(np.float64) * self._y_scale).astype(np.float32)
        y = (y.astype(np.float64) + self._y_mean).astype(np.float32).astype(np.float64)

        # 3. Valve rules
        closed = bool((row[self._i_flows] <= 0).all())
        if closed:
            y[self._o_elec] = 0.0
            y[self._o_tin] = self._buf[-1, self._i_tin]
        row[self._i_out] = y
        row[self._i_tout] = y[self._o_tin] if closed else row[self._i_water]

        # 4. Feedback
        self._buf = np.vstack([self._buf[1:], row])

        watched = row[self._i_watch]
        if (
            not np.isfinite(row[self._i_state]).all()
            or (watched < self._t_min).any()
            or (watched > self._t_max).any()
        ):
            self.diverged = True

        info = {
            'valves_closed': closed,
            'diverged': self.diverged,
            'inputs_out_of_range': self._out_of_range(row, self._i_inputs),
            'outputs_out_of_range': self._out_of_range(row, self._i_out),
        }
        return self._state(row), info

    @property
    def history(self) -> Optional[np.ndarray]:
        """Copy of the last ``k`` rows ``(k, n_columns)`` that the next step will use."""
        return None if self._buf is None else self._buf.copy()

    @property
    def last_row(self) -> Optional[np.ndarray]:
        """Copy of the last row (columns in the order of ``self.columns``)."""
        return None if self._buf is None else self._buf[-1].copy()

    # ------------------------------- Helpers -------------------------------- #

    def _state(self, row: np.ndarray) -> Dict[str, float]:
        return {c: float(row[i]) for c, i in zip(self.state_columns, self._i_state)}

    def _out_of_range(self, row: np.ndarray, idx: List[int]) -> List[str]:
        values = row[idx]
        bad = (values < self._lo[idx]) | (values > self._hi[idx])
        return [self.columns[i] for i, b in zip(idx, bad) if b]

    @staticmethod
    def _vector(
        values: Union[Dict[str, float], Sequence[float]], names: List[str]
    ) -> np.ndarray:
        if isinstance(values, dict):
            missing = [n for n in names if n not in values]
            if missing:
                raise KeyError(f'Missing values for {missing}.')
            return np.array([values[n] for n in names], dtype=np.float64)
        v = np.asarray(values, dtype=np.float64).ravel()
        if len(v) != len(names):
            raise ValueError(f'Expected {len(names)} values ({names}), got {len(v)}.')
        return v


# ---------------------------------------------------------------------------- #
#                      Radiant circuits: commanded -> observed                  #
# ---------------------------------------------------------------------------- #

#: Water density used by EnergyPlus to turn maximum volume flows into maximum mass flows
#: (hot water initialization temperature of 60 C).
EPLUS_HOT_WATER_DENSITY = 983.2


class RadiantHydraulics:
    """Hot-water flows that EnergyPlus reports at the radiant circuit inlet nodes.

    Two EnergyPlus mechanisms make the reported flow differ from the commanded one. Both are
    reproduced here (checked against EnergyPlus 25.1 runs of the radiant building, binary and
    continuous valve commands):

    1. Radiant system control (``ZoneHVAC:LowTemperatureRadiant:VariableFlow``). In each
       timestep a circuit is in heating mode only if its control temperature (zone mean air
       temperature) is below the off temperature: ``setpoint + throttling_range / 2`` with
       ``HalfFlowPower`` or ``setpoint`` with ``ZeroFlowPower``. Otherwise it gets no flow,
       whatever the actuator says. Without actuator (EnergyPlus internal control), the requested
       flow is ``max_flow * min(|off - control| / throttling_range, 1)``.
    2. Plant flow resolution. A branch cannot carry more than its maximum mass flow (EnergyPlus
       converts maximum volume flows with the water density at 60 C, so a command equal to
       ``1000 kg/m3 * volume flow`` exceeds it by 1.7 %). The excess is not lost: the demand
       splitter gives ``excess / n_outlets`` to every branch still below its maximum and the
       remainder to the first of those branches in the splitter order, always within each
       branch maximum. That is why closed valves report small "leak" flows.

    The control temperature is approximated by the zone temperature at the end of the previous
    timestep (EnergyPlus uses the current mean air temperature, which differs when the HVAC
    timestep is shortened).

    Not reproduced: EnergyPlus also shuts a circuit off when the supply water would cool the
    slab (heat source <= 0). The slab temperature is not part of the surrogate state.
    """

    def __init__(
        self,
        circuits: Sequence[str],
        max_mass_flow: Sequence[float],
        splitter_order: Sequence[str],
        setpoint_control_type: str = 'HalfFlowPower',
        throttling_range: float = 10.0,
    ):
        """
        Args:
            circuits (Sequence[str]): Circuit names (e.g. the observed flow variables), in the
                order used by every array argument and result.
            max_mass_flow (Sequence[float]): Maximum mass flow of each circuit in kg/s.
            splitter_order (Sequence[str]): Circuit names in the order of the outlet branches of
                the hot-water demand splitter.
            setpoint_control_type (str): ``HalfFlowPower`` or ``ZeroFlowPower``.
            throttling_range (float): Heating control throttling range in C.
        """
        self.circuits = list(circuits)
        self.max_mass_flow = np.asarray(max_mass_flow, dtype=np.float64)
        if len(self.max_mass_flow) != len(self.circuits):
            raise ValueError('max_mass_flow must have one value per circuit.')
        if sorted(splitter_order) != sorted(self.circuits):
            raise ValueError(
                f'splitter_order {list(splitter_order)} must contain every circuit {self.circuits}.'
            )
        self.splitter_order = [self.circuits.index(c) for c in splitter_order]
        if setpoint_control_type not in ('HalfFlowPower', 'ZeroFlowPower'):
            raise ValueError(
                f'Unsupported setpoint_control_type {setpoint_control_type}; '
                'use HalfFlowPower or ZeroFlowPower.'
            )
        self.setpoint_control_type = setpoint_control_type
        self.throttling_range = float(throttling_range)

    def off_temperature(self, setpoints: np.ndarray) -> np.ndarray:
        """Temperature at which each circuit stops heating."""
        setpoints = np.asarray(setpoints, dtype=np.float64)
        if self.setpoint_control_type == 'HalfFlowPower':
            return setpoints + 0.5 * self.throttling_range
        return setpoints

    def heating_mode(
        self, control_temperatures: np.ndarray, setpoints: np.ndarray
    ) -> np.ndarray:
        """Boolean mask of the circuits in heating mode."""
        return np.asarray(
            control_temperatures, dtype=np.float64
        ) < self.off_temperature(setpoints)

    def internal_request(
        self, control_temperatures: np.ndarray, setpoints: np.ndarray
    ) -> np.ndarray:
        """Flows requested by the EnergyPlus internal (proportional) control, in kg/s."""
        control = np.asarray(control_temperatures, dtype=np.float64)
        off = self.off_temperature(setpoints)
        diff = np.abs(off - control)
        if self.throttling_range < 0.001:
            fraction = np.where(diff > 0.0, 1.0, 0.0)
        else:
            fraction = np.minimum(diff / self.throttling_range, 1.0)
        request = fraction * self.max_mass_flow
        request[request < 1e-9] = 0.0
        return np.where(control < off, request, 0.0)

    def resolve(self, requests: np.ndarray) -> np.ndarray:
        """Plant flow resolution: branch flows for the requested ones (kg/s)."""
        requests = np.maximum(np.asarray(requests, dtype=np.float64), 0.0)
        flows = np.minimum(requests, self.max_mass_flow)
        excess = float(np.sum(requests - flows))
        if excess > 0.0:
            receivers = [
                k for k in self.splitter_order if flows[k] < self.max_mass_flow[k]
            ]
            share = excess / len(flows)
            given = 0.0
            for k in receivers:
                add = min(share, self.max_mass_flow[k] - flows[k])
                flows[k] += add
                given += add
            left = excess - given
            for k in receivers:
                if left <= 0.0:
                    break
                add = min(left, self.max_mass_flow[k] - flows[k])
                flows[k] += add
                left -= add
        return flows

    def __call__(
        self,
        commanded: Optional[np.ndarray],
        control_temperatures: np.ndarray,
        setpoints: np.ndarray,
    ) -> np.ndarray:
        """Reported flows (kg/s) for one timestep.

        Args:
            commanded (Optional[np.ndarray]): Flows sent to the actuators (kg/s), one per
                circuit. None when the flows are left to the EnergyPlus internal control.
            control_temperatures (np.ndarray): Zone temperatures that control each circuit.
            setpoints (np.ndarray): Heating setpoints of each circuit.
        """
        if commanded is None:
            requests = self.internal_request(control_temperatures, setpoints)
        else:
            requests = np.where(
                self.heating_mode(control_temperatures, setpoints),
                np.maximum(np.asarray(commanded, dtype=np.float64), 0.0),
                0.0,
            )
        return self.resolve(requests)


# ---------------------------------------------------------------------------- #
#                   Weather at timestep resolution (as EnergyPlus)              #
# ---------------------------------------------------------------------------- #

#: Weather variables available at timestep level and their EPW columns.
EPW_WEATHER_COLUMNS = {
    'outdoor_temperature': 'Dry Bulb Temperature',
    'outdoor_humidity': 'Relative Humidity',
    'wind_speed': 'Wind Speed',
    'wind_direction': 'Wind Direction',
    'diffuse_solar_radiation': 'Diffuse Horizontal Radiation',
    'direct_solar_radiation': 'Direct Normal Radiation',
}
_SOLAR = ('diffuse_solar_radiation', 'direct_solar_radiation')

# Fourier coefficients of EnergyPlus CalculateDailySolarCoeffs
_SINE_DECLINATION_COEF = (
    0.00561800, 0.0657911, -0.392779, 0.00064440, -0.00618495,
    -0.00010101, -0.00007951, -0.00011691, 0.00002096,
)  # fmt: skip
_EQUATION_OF_TIME_COEF = (
    0.00021971, -0.122649, 0.00762856, -0.156308, -0.0530028,
    -0.00388702, -0.00123978, -0.00270502, -0.00167992,
)  # fmt: skip
_SUN_IS_UP_VALUE = 0.00001


def _fourier(coef: Sequence[float], x: np.ndarray) -> np.ndarray:
    s, c = np.sin(x), np.cos(x)
    s2, c2 = 2.0 * s * c, c**2 - s**2
    return (
        coef[0] + coef[1] * s + coef[2] * c + coef[3] * s2 + coef[4] * c2
        + coef[5] * (s * c2 + c * s2) + coef[6] * (c * c2 - s * s2)
        + coef[7] * (2.0 * s2 * c2) + coef[8] * (c2**2 - s2**2)
    )  # fmt: skip


def _solar_weights(n: int) -> np.ndarray:
    """(n, 3) weights of previous, current and next hour for solar radiation (EnergyPlus
    SetupInterpolationValues and SetCurrentWeather)."""
    if n == 1:
        return np.array([[0.0, 1.0, 0.0]])
    cur = np.zeros(n)
    if n % 2 == 0:
        half = n // 2
        w = 1.0 / n
        cur[half - 1] = 1.0
        for hp, t in enumerate(range(half + 1, n + 1), start=1):
            cur[t - 1] = 1.0 - hp * w
        for hp, t in enumerate(range(half - 1, 0, -1), start=1):
            cur[t - 1] = 1.0 - hp * w
    elif n == 3:
        cur[:] = [5.0 / 6.0, 5.0 / 6.0, 0.5]
    else:
        w = 1.0 / n
        half = n // 2
        w1 = 1.0 - w / 2.0
        cur[half - 1] = cur[half] = w1
        for hp, t in enumerate(range(half + 2, n + 1), start=1):
            cur[t - 1] = w1 - hp * w
        for hp, t in enumerate(range(half - 1, 0, -1), start=1):
            cur[t - 1] = w1 - hp * w
    weights = np.zeros((n, 3))
    for i in range(n):
        ts = i + 1
        weights[i, 1] = cur[i]
        if cur[i] == 1.0:
            continue
        if ts / n < 0.5:
            weights[i, 0] = 1.0 - cur[i]
        else:
            weights[i, 2] = 1.0 - cur[i]
    return weights


@dataclass
class TimestepWeather:
    """Weather and calendar of every timestep of a period.

    ``values`` maps the names of :data:`EPW_WEATHER_COLUMNS` to arrays and ``calendar`` maps
    ``year``, ``month``, ``day_of_month``, ``hour`` (EnergyPlus ``hour()``: hour of the start
    of the timestep), ``day_of_week`` (1 = Sunday), ``day_of_year`` and ``timestep`` (number
    within the hour, from 1) to arrays. ``is_raining`` and ``sun_is_up`` are boolean arrays.
    """

    values: Dict[str, np.ndarray]
    calendar: Dict[str, np.ndarray]
    is_raining: np.ndarray
    sun_is_up: np.ndarray
    start: date
    timesteps_per_hour: int

    def __len__(self) -> int:
        return len(self.sun_is_up)


def eplus_timestep_weather(
    weather: Any,
    start: date,
    end: date,
    timesteps_per_hour: int,
    first_hour_interpolation: str = 'Hour24',
) -> TimestepWeather:
    """Weather of each timestep from ``start`` 00:00 to the end of ``end``, computed from an
    EPW file as EnergyPlus does.

    * Temperature, humidity and wind speed are interpolated linearly between the previous and
      the current EPW hour (wind direction along the shortest arc).
    * Solar radiation uses the EnergyPlus solar weights (with two timesteps per hour: current
      hour in the first half hour and the mean of current and next hour in the second; at hour
      24 the "next" hour is hour 1 of the same day, as in EnergyPlus) and is set to zero while
      the sun is down (EnergyPlus solar position at the end of the timestep).
    * Rain follows the EPW present weather codes and precipitation depth.

    Args:
        weather (Any): ``epw.weather.Weather`` instance already read.
        start (date): First day.
        end (date): Last day (included).
        timesteps_per_hour (int): Timesteps per hour.
        first_hour_interpolation (str): ``Hour24`` (EnergyPlus default) or ``Hour1``: value used
            as "previous hour" in the first hour of the first day.

    Returns:
        TimestepWeather: Arrays of length ``days * 24 * timesteps_per_hour``.
    """
    df = weather.dataframe
    location = weather.headers['LOCATION']
    latitude, longitude, time_zone = (float(v) for v in location[5:8])
    n = int(timesteps_per_hour)
    n_days = (end - start).days + 1
    if n_days <= 0:
        raise ValueError(f'Empty weather period: {start} - {end}.')

    months = df['Month'].to_numpy(int)
    days = df['Day'].to_numpy(int)
    first_row = {}
    for i, (m, d) in enumerate(zip(months, days)):
        first_row.setdefault((m, d), i)

    dates = [start + timedelta(days=i) for i in range(n_days)]
    rows = np.empty((n_days, 24), dtype=int)
    for i, d in enumerate(dates):
        key = (d.month, d.day)
        if key not in first_row and key == (2, 29):
            key = (2, 28)
        if key not in first_row:
            raise ValueError(f'Day {d.month}/{d.day} not found in the weather file.')
        rows[i] = first_row[key] + np.arange(24)

    hourly = {}
    for name, column in EPW_WEATHER_COLUMNS.items():
        v = df[column].to_numpy(np.float64)[rows]
        if name in _SOLAR:
            v = np.where(v >= 9999.0, 0.0, v)
        hourly[name] = v

    # Rain (EnergyPlus: present weather codes, default 2 mm when raining without depth)
    obs = df['Present Weather Observation'].to_numpy(np.float64)[rows]
    codes = df['Present Weather Codes'].to_numpy(np.int64)[rows]
    digits = [(codes // 10 ** (8 - j)) % 10 for j in range(3)]
    rain_hour = (obs == 0) & ((digits[0] < 9) | (digits[1] < 9) | (digits[2] < 9))
    precip = df['Liquid Precipitation Depth'].to_numpy(np.float64)[rows]
    precip = np.where(precip >= 999.0, 0.0, precip)
    precip = np.where(rain_hour & (precip == 0.0), 2.0, precip)
    hourly['_precipitation'] = precip

    def previous_hour(v: np.ndarray) -> np.ndarray:
        prev = np.empty_like(v)
        prev[:, 1:] = v[:, :-1]
        prev[1:, 0] = v[:-1, -1]
        prev[0, 0] = v[0, -1] if first_hour_interpolation == 'Hour24' else v[0, 0]
        return prev

    def next_hour(v: np.ndarray) -> np.ndarray:
        nxt = np.empty_like(v)
        nxt[:, :-1] = v[:, 1:]
        nxt[:, -1] = v[:, 0]
        return nxt

    ts = np.arange(1, n + 1)
    w_cur = np.ones(n) if n == 1 else np.minimum(1.0, ts / n)
    w_prev = 1.0 - w_cur
    w_solar = _solar_weights(n)

    def interpolate(name: str) -> np.ndarray:
        v = hourly[name]
        if n == 1:
            return v[:, :, None].copy()
        prev = previous_hour(v)
        if name in _SOLAR:
            nxt = next_hour(v)
            return (
                prev[:, :, None] * w_solar[None, None, :, 0]
                + v[:, :, None] * w_solar[None, None, :, 1]
                + nxt[:, :, None] * w_solar[None, None, :, 2]
            )
        if name == 'wind_direction':
            wrap = np.abs(v - prev) > 180.0
            increasing = v > prev
            pre = np.where(wrap & increasing, prev + 360.0, prev)
            cur = np.where(wrap & ~increasing, v + 360.0, v)
            return np.fmod(
                pre[:, :, None] + (cur - pre)[:, :, None] * w_cur[None, None, :], 360.0
            )
        return prev[:, :, None] * w_prev + v[:, :, None] * w_cur

    values = {name: interpolate(name).reshape(-1) for name in EPW_WEATHER_COLUMNS}
    precip_ts = interpolate('_precipitation').reshape(-1) / n
    is_raining = precip_ts >= 0.8 / n

    # Sun position (EnergyPlus DetermineSunUpDown, time at the end of the timestep)
    day_of_year = np.array([d.timetuple().tm_yday for d in dates], dtype=np.float64)
    x = 2.0 * np.pi / 366.0 * day_of_year
    sin_decl = _fourier(_SINE_DECLINATION_COEF, x)
    cos_decl = np.sqrt(1.0 - sin_decl**2)
    eq_time = _fourier(_EQUATION_OF_TIME_COEF, x)
    hours = np.arange(24)
    if n == 1:
        current_time = hours[:, None] + 0.5
    else:
        current_time = hours[:, None] + ts[None, :] / n
    hour_angle = np.deg2rad(
        15.0 * (12.0 - (current_time[None, :, :] + eq_time[:, None, None]))
        + (15.0 * time_zone - longitude)
    )
    lat = np.deg2rad(latitude)
    cos_zenith = np.sin(lat) * sin_decl[:, None, None] + np.cos(lat) * cos_decl[
        :, None, None
    ] * np.cos(hour_angle)
    sun_is_up = (cos_zenith >= _SUN_IS_UP_VALUE).reshape(-1)
    for name in _SOLAR:
        values[name] = np.where(sun_is_up, values[name], 0.0)

    shape = (n_days, 24, n)

    def per_day(v: Sequence[int]) -> np.ndarray:
        return np.broadcast_to(np.asarray(v)[:, None, None], shape).reshape(-1)

    calendar = {
        'year': per_day([d.year for d in dates]),
        'month': per_day([d.month for d in dates]),
        'day_of_month': per_day([d.day for d in dates]),
        'day_of_week': per_day([(d.weekday() + 1) % 7 + 1 for d in dates]),
        'day_of_year': per_day([d.timetuple().tm_yday for d in dates]),
        'hour': np.broadcast_to(hours[None, :, None], shape).reshape(-1),
        'timestep': np.broadcast_to(ts[None, None, :], shape).reshape(-1),
    }
    return TimestepWeather(
        values=values,
        calendar=calendar,
        is_raining=is_raining,
        sun_is_up=sun_is_up,
        start=start,
        timesteps_per_hour=n,
    )
