"""Ejemplo de uso del modelo subrogado y comprobación de la instalación.

Propaga en open loop un episodio de test (episodio_ejemplo.npz) con las acciones
registradas, desde la fila 48 como en la evaluación, y compara el RMSE de cada variable con el
obtenido en la validación del modelo. Si todo sale "ok", la instalación reproduce el modelo.

Uso:  python ejemplo.py [--formato pt2|pt] [--csv trayectoria.csv]
Este episodio es de test: no se usa para ajustar nada del acoplamiento.
"""
import argparse
import time
from pathlib import Path

import numpy as np

from surrogate_wrapper import SurrogateTransition

AQUI = Path(__file__).resolve().parent
TOLERANCIA = 0.01          # diferencia relativa admitida frente al RMSE de referencia


def comprobar(csv=None, formato='pt2'):
    sur = SurrogateTransition(AQUI / f'lstm_f0_eq_s0.{formato}', AQUI / 'surrogate_config.json')
    ep = np.load(AQUI / 'episodio_ejemplo.npz')
    X, inicio = ep['X'], int(ep['inicio'])
    assert list(ep['columnas']) == sur.columnas, "columnas del episodio distintas de las del modelo"
    ix = sur.columnas.index
    i_acc, i_exo = [ix(c) for c in sur.acciones], [ix(c) for c in sur.exogenas]
    i_est = [ix(c) for c in sur.estado_cols]

    t0 = time.time()
    sur.reset(X[:inicio])                                   # filas 0 ... inicio-1, reales
    pred = np.full((len(X), len(i_est)), np.nan)
    for t in range(inicio, len(X)):                         # primer paso: predice la fila inicio
        estado, info = sur.step(X[t, i_acc], X[t, i_exo])   # acciones registradas (open loop)
        pred[t] = [estado[c] for c in sur.estado_cols]
        if info['divergido']:
            print(f"Diverge en la fila {t}"); break
    seg = time.time() - t0

    real = X[inicio:, i_est]
    rmse = np.sqrt(np.nanmean((pred[inicio:] - real) ** 2, axis=0))
    ref = dict(zip(ep['variables'], ep['rmse_esperado']))
    print(f"Episodio {ep['episodio']}: {len(X) - inicio} pasos en {seg:.1f} s\n")
    print(f"{'variable':<36}{'RMSE':>10}{'esperado':>10}   ")
    todo_ok = True
    for c, r in zip(sur.estado_cols, rmse):
        ok = abs(r - ref[c]) <= TOLERANCIA * ref[c]
        todo_ok &= ok
        print(f"{c:<36}{r:>10.4f}{ref[c]:>10.4f}   {'ok' if ok else 'REVISAR'}")
    print("\nInstalación correcta: reproduce el modelo validado." if todo_ok else
          f"\nAVISO: alguna variable difiere más de un {TOLERANCIA:.0%} de la referencia.")

    if csv:
        cab = ','.join(['fila'] + [f'{c}_pred' for c in sur.estado_cols] + [f'{c}_real' for c in sur.estado_cols])
        filas = np.column_stack([np.arange(inicio, len(X)), pred[inicio:], real])
        np.savetxt(csv, filas, delimiter=',', header=cab, comments='', fmt='%.6g')
        print(f"Trayectoria guardada en {csv}")


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--csv', help='guarda la trayectoria predicha y la real en este fichero')
    ap.add_argument('--formato', choices=['pt2', 'pt'], default='pt2',
                    help='formato de la red: pt2 (torch.export, por defecto) o pt (TorchScript)')
    args = ap.parse_args()
    comprobar(args.csv, args.formato)
