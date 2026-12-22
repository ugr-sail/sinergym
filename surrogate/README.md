# Modelo subrogado de la vivienda: guía de uso

Modelo `lstm_f0_eq` (semilla 0): sustituye a un paso de EnergyPlus (30 min) de la vivienda con suelo radiante y bomba de calor del estudio piloto (Sinergym, `radiant_residential_building_hp_heating`, clima de Estocolmo). Recibe la acción del agente y las condiciones exteriores del paso y devuelve el estado del edificio al final del paso. Se entrenó con 120 episodios simulados (3 casos de control × 4 agentes × 10 episodios de 212 días, del 1 de octubre al 30 de abril).

## 1. Contenido

| Fichero | Para qué |
|---|---|
| `lstm_f0_eq_s0.pt2` | la red (recomendado) |
| `lstm_f0_eq_s0.pt` | la misma red en TorchScript, formato antiguo (alternativa) |
| `surrogate_config.json` | configuración del modelo |
| `surrogate_wrapper.py` | clase `SurrogateTransition` (`reset` y `step`) |
| `entorno_acoplamiento.yml` | entorno conda con las versiones validadas |
| `ejemplo.py` | comprueba la instalación |
| `historias_iniciales.npz` | primer día real de los 12 episodios de test, para arrancar |
| `episodio_ejemplo.npz` | un episodio de test entero, para `ejemplo.py` |

## 2. Requisitos y comprobación

Python, `numpy` y `torch` ≥ 2.6 (basta la versión de CPU). Lo que haga falta para el agente se añade encima del entorno:

```
conda env create -f entorno_acoplamiento.yml
conda activate surrogate_acoplamiento
python ejemplo.py
```

`ejemplo.py` propaga un episodio de test (~40 s) y compara el error con el de la validación. Si todas las variables salen `ok`, la instalación reproduce el modelo validado.

La red va en dos formatos con los mismos pesos. Usar el `.pt2`; si no carga con la versión de torch disponible, comprobar el `.pt` con `python ejemplo.py --formato pt` y pasar el `.pt` a `SurrogateTransition` (el wrapper elige la carga por la extensión).

## 3. Uso

```python
import numpy as np
from surrogate_wrapper import SurrogateTransition

sur = SurrogateTransition('lstm_f0_eq_s0.pt2', 'surrogate_config.json', caso='caso2')   # o 'lstm_f0_eq_s0.pt'
estado = sur.reset(np.load('historias_iniciales.npz')['caso2'][0])   # (48, 25) filas reales
estado, info = sur.step(accion, exogenas)
# accion:   dict {nombre: valor} (recomendado) o 6 valores en el orden de sur.acciones
# exogenas: dict {nombre: valor} (recomendado) o 6 valores en el orden de sur.exogenas
# estado:   dict con las 12 salidas y T_out, en unidades físicas, con las reglas aplicadas
# info:     {'cerradas': bool, 'divergido': bool, 'fuera_de_rango': [nombres]}
```

Un episodio por instancia. Cada `step` tarda unos 4 ms en CPU (un episodio de 212 días, ~40 s).

### 3.1. Orden de las acciones: pasarlas como diccionario

El orden de las acciones del modelo **no es el del agente**:

| | Orden |
|---|---|
| Agente de Sinergym (`agent_actions.csv`, `simulated_actions.csv`) | `flow_rate_living`, `flow_rate_kitchen`, `flow_rate_bed1`, `flow_rate_bed2`, `flow_rate_bed3`, `water_temperature` |
| Modelo (`sur.acciones`) | `water_temperature`, `flow_rate_living`, `flow_rate_kitchen`, `flow_rate_bed1`, `flow_rate_bed2`, `flow_rate_bed3` |

Un vector con el orden del agente se acepta sin error, pero mete la temperatura del agua (25–45 °C) en el caudal de living y cada caudal en la variable siguiente: el modelo predice entonces con entradas absurdas. Por eso conviene pasar siempre un diccionario con los nombres:

```python
accion_fisica = ...   # acción del agente ya desnormalizada, en el orden del agente
nombres_agente = ['flow_rate_living', 'flow_rate_kitchen', 'flow_rate_bed1',
                  'flow_rate_bed2', 'flow_rate_bed3', 'water_temperature']
estado, info = sur.step(dict(zip(nombres_agente, accion_fisica)), exogenas)
```

Lo mismo vale para las exógenas (`sur.exogenas`). Con diccionario, el wrapper lanza `KeyError` si falta un nombre. La acción va en unidades físicas (kg/s y °C, las de `simulated_actions.csv`), no en el rango [-1, 1] del agente.

### 3.2. Alineación temporal: qué fila va en cada `step`

Una fila *t* de la telemetría (`observations.csv`) contiene el estado al **final** del paso *t* y la acción, la hora y el clima **durante** el paso *t*. El modelo se entrenó con esa alineación:

```python
sur.reset(historia)                       # filas 0 ... 47 reales del episodio
obs = observacion(estado_fila_47, telemetria[47])
for t in range(48, len(telemetria)):
    accion = agente(obs)                                                # decide con la fila t-1
    estado, info = sur.step(accion_dict, exogenas_dict(telemetria[t]))  # exógenas de la fila t
    obs = observacion(estado, telemetria[t])                            # la nueva observación es la de t
    recompensa = recompensa_fn(estado, telemetria[t])
    if info['divergido']:
        break
```

Si se pasan las exógenas de *t*−1, el modelo funciona igual pero con el clima y la hora desplazados 30 min, sin ningún aviso. Las exógenas que recibe el modelo y las que entran en la observación del agente tienen que ser los mismos valores, de la misma fila.

### 3.3. Normalizaciones

El modelo y el agente normalizan cada uno por su cuenta, y entre ellos todo viaja en unidades físicas. Hay que evitar dos errores:

1. **Normalizar dos veces.** `mean.txt`/`var.txt` del agente se aplican una sola vez, justo antes de darle la observación, nunca a lo que entra en el modelo.
2. **Mezclar ficheros.** La historia de `reset` y las exógenas de `step` salen de `observations.csv` (unidades físicas), nunca de `normalized_observations.csv`. La acción se pasa al modelo ya desnormalizada (§3.1).

`mean.txt`/`var.txt` tienen 48 valores, uno por columna de `observations.csv` y en su orden: para las 30 variables que observa el agente se toman sus valores por posición, no los 30 primeros.

## 4. Entradas y salidas

El modelo recibe una **ventana de 24 pasos** (12 h) de 25 variables. El wrapper la mantiene: en cada `step` solo hay que darle lo nuevo del paso *t*.

| Grupo | Variables | Unidad | En cada `step` |
|---|---|---|---|
| Acción (6) | `water_temperature` | °C | la da el agente |
| | `flow_rate_living`, `_kitchen`, `_bed1`, `_bed2`, `_bed3` | kg/s | la da el agente |
| Exógenas (6) | `hour_cos`, `hour_sin` | – | de la telemetría del episodio |
| | `outdoor_temperature` (°C), `outdoor_humidity` (%), `diffuse_solar_radiation`, `direct_solar_radiation` (W/m²) | | de la telemetría del episodio |
| Estado (13), salidas | `air_temperature_*` (5, °C), `air_humidity_*` (5, %HR), `heat_source_electricity_rate` (W), `heat_source_load_side_inlet_temp` (°C) | | las predice el modelo |
| | `heat_source_load_side_outlet_temp` (°C) | | sale de la regla (§5) |

La historia de `reset` tiene que venir con las columnas en el orden de `sur.columnas`.

## 5. Reglas de válvulas

El wrapper las aplica en cada paso: con todos los caudales a 0, `elec = 0`, `T_in` se mantiene y `T_out = T_in`; con alguno abierto, `T_out = water_temperature`.

## 6. Acoplamiento con Gymnasium

El wrapper es solo la transición. El entorno tiene que aportar:

**Acciones por caso.** La numeración de las carpetas no coincide con la del artículo:

| Carpeta | Caso del artículo | Acciones del agente | Resto de las 6 entradas |
|---|---|---|---|
| `caso1` | Caso 1 | `water_temperature` (25–45 °C) | caudales: control proporcional interno de EnergyPlus (`ZeroFlowPower`, banda 0,5 °C) |
| `caso2` | Caso 3 | 5 caudales (0 … 0,0354 / 0,0478 / 0,0270 / 0,0519 / 0,0447 kg/s) + `water_temperature` (25–45 °C) | – |
| `caso3` | Caso 2 | 5 caudales (mismos límites) | `water_temperature` = 35 °C |

**Recomendación: empezar por `caso2`**, que no necesita nada más. En `caso1` el entorno tendría que reproducir el control de caudales de EnergyPlus. El wrapper avisa en `info['fuera_de_rango']` si una acción o exógena se sale de lo visto en el entrenamiento.

**Observación del agente.** El `estado` del modelo más el calendario, el clima y las consignas de calefacción de la misma fila de la telemetría del episodio, en el orden y con la normalización con que se entrenó el agente (§3.3). El agente no observa sus acciones.

**Recompensa.** Confort por zona con las temperaturas de zona y energía con `heat_source_electricity_rate`. Por zona, nunca con la media de zonas.

**Arranque.**

- `reset` necesita al menos 24 filas reales y consecutivas del episodio (de `observations.csv`) justo antes del punto de arranque, que puede estar en cualquier momento de la temporada. `historias_iniciales.npz` trae el primer día de los episodios de test.
- La primera predicción tiene que ser la fila 48 o una posterior: el modelo no se entrenó con el primer día del episodio, y arrancar dentro de él da un error inicial varias veces mayor, que tarda semanas en desaparecer.
- Los únicos episodios que el modelo no ha visto son los 12 de test (los de `historias_iniciales.npz`).

**Divergencia.** Si una temperatura sale de [0, 50] °C o aparece un NaN, `info['divergido']` pasa a `True` (no lanza excepción): terminar el episodio (`truncated`).

## 7. Validación

Rollout de temporadas completas con las acciones grabadas (*open loop*), en episodios no usados para entrenar: RMSE de ~0,1–0,25 °C en la temperatura por zona, ~0,3–0,5 %HR en la humedad y ~8 W en la potencia. Sin divergencias ni deriva a lo largo de los 212 días. No está validado en lazo cerrado con un agente.
