"""Función de transición de la vivienda (modelo subrogado lstm_f0_eq, semilla 0).

Sustituye a un paso de EnergyPlus (30 min): recibe la acción y las exógenas del paso t y
devuelve el estado del edificio al final del paso, con las reglas de válvulas ya aplicadas.
Solo necesita numpy y torch. Uso:

    sur = SurrogateTransition('lstm_f0_eq_s0.pt2', 'surrogate_config.json')
    estado = sur.reset(historia)                  # (>= 24, 25) filas reales, unidades físicas
    estado, info = sur.step(accion, exogenas)     # accion: sur.acciones; exogenas: sur.exogenas

Detalle en README.md.
"""
import json

import numpy as np
import torch


class SurrogateTransition:
    """
    Un episodio por instancia. Guarda las últimas k filas (25 entradas, unidades físicas) y en
    cada paso:
      1. monta la ventana: el estado de las filas t-k ... t-1 y las acciones, el clima y la hora
         de las filas t-k+1 ... t (las de t son las que recibe step);
      2. escala con la media y la escala de train, llama a la red y desescala;
      3. aplica las reglas de válvulas: con todos los caudales <= 0, elec = 0, T_in(t) = T_in(t-1)
         y T_out = T_in; con alguno abierto, T_out = water_temperature;
      4. añade la fila t a la historia (realimentación) y descarta la más antigua.
    """

    def __init__(self, ruta_red: str, ruta_config: str, caso: str = None):
        """
        ruta_red: el .pt2 (torch.export) o el .pt (TorchScript); ruta_config: surrogate_config.json.
        caso: 'caso1', 'caso2' o 'caso3' para comprobar los rangos de ese caso; None, los de
        los tres casos juntos.
        """
        with open(ruta_config, encoding='utf-8') as f:
            cfg = json.load(f)
        self.config = cfg
        self.k = cfg['ventana']['k']
        self.columnas = [e['nombre'] for e in cfg['entradas']]
        self.salidas = [s['columna'] for s in cfg['salidas']]
        self.acciones = cfg['acciones']
        self.exogenas = cfg['exogenas']
        reg = cfg['reglas']
        self.t_out = reg['columna_t_out']
        self.estado_cols = self.salidas + [self.t_out]

        ix = self.columnas.index
        self._conocidas = [ix(e['nombre']) for e in cfg['entradas'] if e['adelantada']]
        self._i_acc = [ix(c) for c in self.acciones]
        self._i_exo = [ix(c) for c in self.exogenas]
        self._i_sal = [ix(c) for c in self.salidas]
        self._i_estado = self._i_sal + [ix(self.t_out)]
        self._i_caudal = [ix(c) for c in reg['caudales']]
        self._i_agua = ix(reg['columna_agua'])
        self._i_tin = ix(reg['columna_t_in'])
        self._o_elec = self.salidas.index(reg['columna_elec'])
        self._o_tin = self.salidas.index(reg['columna_t_in'])
        self._i_vigila = [ix(c) for c in reg['divergencia']['columnas']]
        self._t_min, self._t_max = reg['divergencia']['rango_C']

        esc = cfg['escalado']
        self._x_media = np.asarray(esc['x_media'], dtype=np.float64)    # (k, 25)
        self._x_escala = np.asarray(esc['x_escala'], dtype=np.float64)
        self._y_media = np.asarray(esc['y_media'], dtype=np.float64)    # (12,)
        self._y_escala = np.asarray(esc['y_escala'], dtype=np.float64)
        assert self._x_media.shape == (self.k, len(self.columnas))

        rangos = cfg['rangos_train']
        casos = [caso] if caso else list(rangos)
        self._rango_min = {c: min(rangos[k][c][0] for k in casos) for c in self.columnas}
        self._rango_max = {c: max(rangos[k][c][1] for k in casos) for c in self.columnas}

        if str(ruta_red).endswith('.pt2'):
            self.red = torch.export.load(str(ruta_red)).module()
        else:
            self.red = torch.jit.load(str(ruta_red), map_location='cpu').eval()
        self._buf = None
        self.divergido = False

    # API

    def reset(self, historia) -> dict:
        """historia: (n >= k, 25) filas reales en unidades físicas, columnas en el orden de
        self.columnas. Se usan las k últimas. Devuelve el estado de la última fila."""
        h = np.asarray(historia, dtype=np.float64)
        if h.ndim != 2 or h.shape[1] != len(self.columnas) or h.shape[0] < self.k:
            raise ValueError(f"historia: se esperan (>= {self.k}, {len(self.columnas)}) filas, "
                             f"llega {h.shape}")
        self._buf = h[-self.k:].copy()
        self.divergido = False
        return self._estado(self._buf[-1])

    def step(self, accion, exogenas) -> tuple:
        """
        accion: 6 valores en el orden de self.acciones (water_temperature en °C y los 5
        caudales en kg/s), o un dict {nombre: valor}.
        exogenas: 6 valores en el orden de self.exogenas (hora codificada y clima), o un dict.
        Devuelve (estado, info): estado, dict con las 12 salidas y T_out en unidades físicas;
        info, {'cerradas', 'divergido', 'fuera_de_rango'}.
        """
        if self._buf is None:
            raise RuntimeError("Llama a reset() antes de step().")

        # Monta la fila t con las acciones y exógenas recibidas
        nueva = np.full(len(self.columnas), np.nan)
        nueva[self._i_acc] = self._vector(accion, self.acciones)
        nueva[self._i_exo] = self._vector(exogenas, self.exogenas)

        # 1. Ventana: estado de t-k ... t-1; conocidas adelantadas una fila (la última, las de t)
        win = self._buf.copy()
        win[:-1, self._conocidas] = self._buf[1:, self._conocidas]
        win[-1, self._conocidas] = nueva[self._conocidas]

        # 2. Escalado, red y desescalado
        x = win.astype(np.float32)
        x = (x.astype(np.float64) - self._x_media).astype(np.float32)
        x = (x.astype(np.float64) / self._x_escala).astype(np.float32)

        with torch.no_grad():
            y = self.red(torch.from_numpy(x[None])).numpy()[0]
        y = (y.astype(np.float64) * self._y_escala).astype(np.float32)
        y = (y.astype(np.float64) + self._y_media).astype(np.float32).astype(np.float64)

        # 3. Reglas de válvulas
        cerradas = bool((nueva[self._i_caudal] <= 0).all())
        if cerradas:
            y[self._o_elec] = 0.0
            y[self._o_tin] = self._buf[-1, self._i_tin]
        nueva[self._i_sal] = y
        nueva[self.columnas.index(self.t_out)] = y[self._o_tin] if cerradas else nueva[self._i_agua]

        # 4. Realimentación
        self._buf = np.vstack([self._buf[1:], nueva])

        t = nueva[self._i_vigila]

        # Comprueba divergencia: NaN, T_out fuera de rango o T_in fuera de rango
        if not np.isfinite(nueva[self._i_estado]).all() or (t < self._t_min).any() or (t > self._t_max).any():
            self.divergido = True
        fuera = [c for c, v in zip(self.acciones + self.exogenas,
                                   np.r_[nueva[self._i_acc], nueva[self._i_exo]])
                 if v < self._rango_min[c] or v > self._rango_max[c]]
        info = {'cerradas': cerradas, 'divergido': self.divergido, 'fuera_de_rango': fuera}
        return self._estado(nueva), info

    @property
    def historia(self) -> np.ndarray:
        """Copia de las k últimas filas (k, 25) que usará el siguiente paso."""
        return None if self._buf is None else self._buf.copy()

    # Auxiliares

    def _estado(self, fila) -> dict:
        return {c: float(fila[i]) for c, i in zip(self.estado_cols, self._i_estado)}

    @staticmethod
    def _vector(v, nombres) -> np.ndarray:
        if isinstance(v, dict):
            faltan = [n for n in nombres if n not in v]
            if faltan:
                raise KeyError(f"faltan {faltan}")
            return np.array([v[n] for n in nombres], dtype=np.float64)
        v = np.asarray(v, dtype=np.float64).ravel()
        if len(v) != len(nombres):
            raise ValueError(f"se esperan {len(nombres)} valores ({nombres}), llegan {len(v)}")
        return v