"""Figures and summary tables of the EnergyPlus / surrogate RL study (rl_study.py outputs).

    python rl_study_figures.py --study STUDY_DIR --out REPORT_DIR

STUDY_DIR holds runs/<scheme>_s<seed>/ (train + evaluate), analysis/paired_seed*.npz (paired),
tests/ (agent / final tests) and timing/ (benchmarks); missing parts are skipped.
"""

import argparse
import glob
import json
import os
from collections import defaultdict
from datetime import datetime, timedelta

import matplotlib

matplotlib.use('Agg')
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.ticker  # noqa: E402,F401
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ZONES = ['living', 'kitchen', 'bed1', 'bed2', 'bed3']
ZONE_LABEL = {
    'living': 'Salón',
    'kitchen': 'Cocina',
    'bed1': 'Dormitorio 1',
    'bed2': 'Dormitorio 2',
    'bed3': 'Dormitorio 3',
}
# Reference palette (categorical slots in fixed order), inks and chrome
EPLUS, SURROGATE = '#257de0', '#f47230'
SCHEMES = [
    ('eplus', 'Solo EnergyPlus', '#257de0'),
    ('sur_every_5', 'Surrogado 1 de cada 5', '#00b894'),
    ('sur_every_2', 'Alterno (1 de cada 2)', '#f2a600'),
    ('eplus_every_5', 'EnergyPlus 1 de cada 5', '#ee7fac'),
    ('eplus_every_10', 'EnergyPlus 1 de cada 10', '#008a17'),
    ('surrogate', 'Solo surrogado', '#f47230'),
]
SCHEME_LABEL = {k: v for k, v, _ in SCHEMES}
SCHEME_SHORT = {
    'eplus': 'Solo E+',
    'sur_every_5': 'Surrogado 1/5',
    'sur_every_2': 'Alterno',
    'eplus_every_5': 'E+ 1 de cada 5',
    'eplus_every_10': 'E+ 1 de cada 10',
    'surrogate': 'Solo surrogado',
}
SCHEME_COLOR = {k: c for k, _, c in SCHEMES}
EPLUS_SHARE = {
    'eplus': 100,
    'sur_every_5': 80,
    'sur_every_2': 50,
    'eplus_every_5': 20,
    'eplus_every_10': 10,
    'surrogate': 0,
}
INK, INK2, GRID, AXIS, BAND = '#191919', '#666666', '#e7e7e7', '#c2c2c2', '#d9d9d9'
START = datetime(2025, 10, 1)  # first timestep of the run period (year only for the axis)

plt.rcParams.update(
    {
        'font.family': 'DejaVu Sans',
        'font.size': 9,
        'axes.edgecolor': AXIS,
        'axes.labelcolor': INK2,
        'axes.titlecolor': INK,
        'axes.titlesize': 10,
        'axes.titleweight': 'bold',
        'axes.titlelocation': 'left',
        'axes.grid': True,
        'axes.axisbelow': True,
        'grid.color': GRID,
        'grid.linewidth': 0.6,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'xtick.color': INK2,
        'ytick.color': INK2,
        'legend.frameon': False,
        'legend.labelcolor': INK,
        'lines.linewidth': 1.4,
        'figure.dpi': 150,
        'savefig.dpi': 150,
        'savefig.bbox': 'tight',
        'figure.facecolor': 'white',
    }
)


def log_ticks(axis):
    """Labelled ticks at 1, 2 and 5 times the powers of ten of a log axis."""
    axis.set_major_locator(matplotlib.ticker.LogLocator(base=10, subs=(1, 2, 5)))
    axis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f'{v:,.0f}'.replace(',', ' ') if v >= 1 else f'{v:g}'.replace('.', ',')))
    axis.set_minor_locator(matplotlib.ticker.NullLocator())


# ---------------------------------------------------------------------------- #
#                         Statistics across training seeds                     #
# ---------------------------------------------------------------------------- #
# Two-sided 97.5 % quantiles of Student's t (no scipy dependency)
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262,
        10: 2.228, 12: 2.179, 14: 2.145, 16: 2.120, 18: 2.101, 20: 2.086, 25: 2.060, 30: 2.042}


def t975(df):
    return T975[max(k for k in T975 if k <= df)] if df < 30 else 1.96


def mean_ci(v):
    """Mean and 95 % confidence interval (Student's t) of independent runs."""
    v = np.asarray(v, dtype=float)
    m = float(v.mean())
    if len(v) < 2:
        return m, m, m
    h = t975(len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return m, m - h, m + h


def permutation_p(a, b, n_mc=200_000, seed=0):
    """Two-sided permutation test of the difference of means of two independent samples
    (exact enumeration up to 200 000 relabelings, Monte Carlo above)."""
    from itertools import combinations
    from math import comb

    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    pooled = np.concatenate([a, b])
    obs = abs(a.mean() - b.mean())
    n, total = len(a), pooled.sum()
    if comb(len(pooled), n) <= n_mc:
        idx = np.array(list(combinations(range(len(pooled)), n)))
    else:
        rng = np.random.default_rng(seed)
        idx = np.argsort(rng.random((n_mc, len(pooled))), axis=1)[:, :n]
    sa = pooled[idx].sum(1)
    diff = np.abs(sa / n - (total - sa) / (len(pooled) - n))
    return float((diff >= obs - 1e-9).mean())


def bootstrap_ci_diff(a, b, n_boot=20_000, seed=0):
    """95 % percentile bootstrap interval of mean(a) - mean(b)."""
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    da = a[rng.integers(0, len(a), (n_boot, len(a)))].mean(1)
    db = b[rng.integers(0, len(b), (n_boot, len(b)))].mean(1)
    lo, hi = np.percentile(da - db, [2.5, 97.5])
    return float(lo), float(hi)


def holm(pvalues):
    """Holm-Bonferroni adjusted p-values (same order as the input)."""
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = running
    return adj.tolist()


def rankdata(a):
    """Ranks with ties averaged."""
    a = np.asarray(a, dtype=float)
    ranks = np.empty(len(a))
    ranks[np.argsort(a, kind='mergesort')] = np.arange(len(a), dtype=float)
    _, inv = np.unique(a, return_inverse=True)
    return (np.bincount(inv, weights=ranks) / np.bincount(inv))[inv]


def spearman_perm(x, y, n_mc=20_000, seed=0):
    """Spearman correlation (ties averaged) and two-sided permutation p-value."""
    rx = rankdata(x) - rankdata(x).mean()
    ry = rankdata(y) - rankdata(y).mean()
    rho = float(rx @ ry / np.sqrt((rx @ rx) * (ry @ ry)))
    rng = np.random.default_rng(seed)
    perms = ry[np.argsort(rng.random((n_mc, len(ry))), axis=1)]
    r = perms @ rx / np.sqrt((rx @ rx) * (ry @ ry))
    return rho, float((np.abs(r) >= abs(rho) - 1e-12).mean())


def save(fig, out, name):
    path = os.path.join(out, name)
    fig.savefig(path)
    plt.close(fig)
    print('figure', path)


def times(rows):
    return [START + timedelta(minutes=30 * int(r)) for r in rows]


# ---------------------------------------------------------------------------- #
#                 Paired episodes: EnergyPlus vs surrogate                     #
# ---------------------------------------------------------------------------- #


class Paired:
    def __init__(self, path):
        d = np.load(path, allow_pickle=True)
        self.d = d
        self.f = int(d['first_row'])
        self.en = [str(x) for x in d['eplus_names']]
        self.sn = [str(x) for x in d['surrogate_names']]
        self.n = len(d['surrogate_obs'])
        self.rows = np.arange(self.f - 1, self.f - 1 + self.n)
        self.E = d['eplus_obs'][self.rows]
        self.S = d['surrogate_obs']

    def e(self, c):
        return self.E[:, self.en.index(c)]

    def s(self, c):
        return self.S[:, self.sn.index(c)]

    def term(self, sim, key):
        v = self.d[f'{sim}_{key}']
        return v[self.rows] if sim == 'eplus' else v


def fig_zone_control(p: Paired, out, day0=106, days=7, agent='Agente final entrenado solo con EnergyPlus'):
    """One winter week: per zone, air temperature with the setpoint band and the valve state
    chosen by the agent; then supply water temperature and heat pump power."""
    a = np.searchsorted(p.rows, day0 * 48)
    sl = slice(a, a + days * 48)
    t = times(p.rows[sl])
    ratios = [3, 1.1] * len(ZONES) + [2.4, 2.4]
    fig, axes = plt.subplots(
        len(ratios), 1, figsize=(10, 15), sharex=True,
        gridspec_kw={'hspace': 0.45, 'height_ratios': ratios},
    )
    for i, z in enumerate(ZONES):
        ax, av = axes[2 * i], axes[2 * i + 1]
        sp = p.e(f'heating_setpoint_{z}')[sl]
        ax.fill_between(t, sp - 1, sp + 1, color=BAND, alpha=0.6, lw=0, step='post')
        ax.plot(t, sp, color=INK2, lw=0.8, ls='--', drawstyle='steps-post')
        ax.plot(t, p.e(f'air_temperature_{z}')[sl], color=EPLUS)
        ax.plot(t, p.s(f'air_temperature_{z}')[sl], color=SURROGATE)
        ax.set_title(f'{ZONE_LABEL[z]}: temperatura del aire (°C) y caudal del circuito (fracción del máximo)')
        top = max(p.e(f'flow_rate_{z}').max(), 1e-9)
        for get, color in [(p.e, EPLUS), (p.s, SURROGATE)]:
            av.plot(t, get(f'flow_rate_{z}')[sl] / top, color=color, lw=1, drawstyle='steps-post')
        av.set_ylim(-0.1, 1.15)
        av.set_yticks([0, 1], ['0', '1'], fontsize=7)
    axes[0].legend(
        handles=[
            plt.Line2D([], [], color=EPLUS),
            plt.Line2D([], [], color=SURROGATE),
            plt.Rectangle((0, 0), 1, 1, color=BAND),
        ],
        labels=['EnergyPlus', 'Surrogado', 'Consigna ±1 °C'],
        ncol=3,
        loc='lower left',
        bbox_to_anchor=(0, 1.25),
    )
    ax = axes[-2]
    ax.plot(t, p.e('water_temperature')[sl], color=EPLUS, drawstyle='steps-post')
    ax.plot(t, p.s('water_temperature')[sl], color=SURROGATE, drawstyle='steps-post')
    ax.set_title('Acción del agente: temperatura de impulsión del agua (°C)')
    ax = axes[-1]
    ax.plot(t, p.e('heat_source_electricity_rate')[sl] / 1000, color=EPLUS, drawstyle='steps-post')
    ax.plot(t, p.s('heat_source_electricity_rate')[sl] / 1000, color=SURROGATE, drawstyle='steps-post')
    ax.set_title('Potencia eléctrica de la bomba de calor (kW)')
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%d %b'))
    ax.xaxis.set_major_locator(mdates.DayLocator())
    fig.suptitle(
        f'{agent}, mismo clima y consignas: EnergyPlus vs surrogado (bucle cerrado)',
        x=0.125, ha='left', y=0.93, fontsize=11, fontweight='bold', color=INK,
    )
    save(fig, out, 'fig1_control_por_zona.png')


def fig_reward(p: Paired, out):
    """Cumulative reward and its comfort / energy terms over the season, plus daily energy and
    comfort violation."""
    t = times(p.rows[1:])
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.6), gridspec_kw={'hspace': 0.45, 'wspace': 0.28})
    for ax, key, title in zip(
        axes[0],
        ['rewards', 'comfort', 'energy'],
        ['Recompensa acumulada', 'Término de confort acumulado', 'Término de energía acumulado'],
    ):
        for sim, color, label in [('eplus', EPLUS, 'EnergyPlus'), ('surrogate', SURROGATE, 'Surrogado')]:
            v = p.term(sim, key)[1:]
            ax.plot(t, np.cumsum(v), color=color, label=f'{label}: {np.sum(v):.0f}')
        ax.legend(loc='lower left', fontsize=8)
        ax.set_title(title)
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%b'))
    # Daily
    days = (p.rows[1:]) // 48
    ud = np.unique(days)
    td = [START + timedelta(days=int(x)) for x in ud]
    ax = axes[1, 0]
    for sim, color in [('eplus', EPLUS), ('surrogate', SURROGATE)]:
        v = (p.e if sim == 'eplus' else p.s)('heat_source_electricity_rate')[1:] * 0.5 / 1000
        ax.plot(td, [v[days == x].sum() for x in ud], color=color, lw=1)
    ax.set_title('Consumo eléctrico diario (kWh)')
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%b'))
    ax = axes[1, 1]
    for sim, color in [('eplus', EPLUS), ('surrogate', SURROGATE)]:
        get = p.e if sim == 'eplus' else p.s
        dev = np.stack(
            [
                np.abs(get(f'air_temperature_{z}')[1:] - get(f'heating_setpoint_{z}')[1:])
                for z in ZONES
            ],
            1,
        )
        ax.plot(td, [100 * (dev[days == x] > 1).mean() for x in ud], color=color, lw=1)
    ax.set_title('Fuera de consigna ±1 °C (% diario)')
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%b'))
    ax = axes[1, 2]
    x = np.arange(len(ZONES))
    for i, (sim, color, label) in enumerate(
        [('eplus', EPLUS, 'EnergyPlus'), ('surrogate', SURROGATE, 'Surrogado')]
    ):
        get = p.e if sim == 'eplus' else p.s
        v = [
            100
            * (
                np.abs(get(f'air_temperature_{z}')[1:] - get(f'heating_setpoint_{z}')[1:]) > 1
            ).mean()
            for z in ZONES
        ]
        ax.bar(x + (i - 0.5) * 0.38, v, 0.36, color=color, label=label)
        for xi, vi in zip(x, v):
            ax.text(xi + (i - 0.5) * 0.38, vi + 0.3, f'{vi:.0f}', ha='center', fontsize=7, color=INK)
    ax.set_xticks(x, [ZONE_LABEL[z].replace('Dormitorio ', 'Dorm.') for z in ZONES], fontsize=8)
    ax.set_title('Fuera de ±1 °C por zona (% temporada)')
    ax.grid(axis='x', visible=False)
    fig.suptitle(
        'Agente final entrenado solo con EnergyPlus: recompensa y componentes de confort / consumo (1 oct - 30 abr)',
        x=0.125,
        ha='left',
        y=0.98,
        fontsize=11,
        fontweight='bold',
        color=INK,
    )
    save(fig, out, 'fig2_recompensa_componentes.png')


def horizon_metrics(paths):
    """RMSE of the zone temperatures (C) and energy error (%) of the open-loop surrogate
    re-synchronized with EnergyPlus every k timesteps; closed-loop RMSE of the paired run."""
    res = defaultdict(list)
    closed = []
    for path in paths:
        d = np.load(path, allow_pickle=True)
        en = [str(x) for x in d['eplus_names']]
        sc = [str(x) for x in d['state_columns']]
        E = d['eplus_obs']
        f = int(d['first_row'])
        p = Paired(path)
        closed.append(
            [
                np.sqrt(np.mean((p.e(f'air_temperature_{z}')[1:] - p.s(f'air_temperature_{z}')[1:]) ** 2))
                for z in ZONES
            ]
        )
        for k in d['horizon_keys']:
            P = d[f'horizon_{k}'][f:]
            Ef = E[f:]
            rmse = [
                np.sqrt(
                    np.mean(
                        (P[:, sc.index(f'air_temperature_{z}')] - Ef[:, en.index(f'air_temperature_{z}')]) ** 2
                    )
                )
                for z in ZONES
            ]
            pe = P[:, sc.index('heat_source_electricity_rate')]
            ee = Ef[:, en.index('heat_source_electricity_rate')]
            res[int(k)].append(
                {
                    'rmse_zones': rmse,
                    'energy_error_pct': float(100 * (pe.sum() - ee.sum()) / ee.sum()),
                    'power_rmse_W': float(np.sqrt(np.mean((pe - ee) ** 2))),
                }
            )
    return res, np.array(closed)


def fig_horizon(paths, out, early_paths=()):
    res, closed = horizon_metrics(paths)
    early = horizon_metrics(early_paths)[0] if early_paths else {}
    ks = sorted(res)
    mean = np.array([np.mean([r['rmse_zones'] for r in res[k]], 0) for k in ks])
    fig, ax = plt.subplots(figsize=(7.8, 4.2))
    x = np.arange(len(ks))
    ax.fill_between(x, mean.min(1), mean.max(1), color=INK, alpha=0.08, lw=0)
    ax.plot(x, mean.mean(1), color=INK, marker='o', ms=5)
    for xi, v in zip(x, mean.mean(1)):
        ax.annotate(f'{v:.2f}', (xi, v), xytext=(0, 7), textcoords='offset points', ha='center', fontsize=8, color=INK)
    ax.annotate('política final (episodio 60)', (x[0], mean.mean(1)[0]), xytext=(-4, -15),
                textcoords='offset points', ha='left', fontsize=8, color=INK)
    if early:
        em = np.array([np.mean([r['rmse_zones'] for r in early[k]], 0).mean() for k in ks])
        ax.plot(x, em, color='#8c8c8c', marker='s', ms=5)
        for xi, v in zip(x, em):
            ax.annotate(f'{v:.2f}', (xi, v), xytext=(0, 7), textcoords='offset points', ha='center', fontsize=8, color=INK2)
        ax.annotate('política inicial (episodio 5)', (x[0], em[0]), xytext=(-4, -15),
                    textcoords='offset points', ha='left', fontsize=8, color=INK2)
    cl = closed.mean()
    ax.axhline(cl, color=INK2, ls='--', lw=1)
    ax.text(
        0.02, cl, f'bucle cerrado, política final, temporada completa: {cl:.2f} °C',
        color=INK2, fontsize=8, va='bottom', transform=ax.get_yaxis_transform(),
    )
    labels = {1: '1\n(30 min)', 2: '2\n(1 h)', 5: '5\n(2,5 h)', 10: '10\n(5 h)', 48: '48\n(1 día)', 336: '336\n(1 semana)'}
    ax.set_xticks(x, [labels.get(k, 'nunca\n(temporada)') for k in ks])
    ax.set_xlabel('Pasos del surrogado entre resincronizaciones con EnergyPlus')
    ax.set_ylabel('RMSE temperatura de zona (°C, escala log)')
    ax.set_yscale('log')
    ax.set_ylim(0.012, 3.5)
    log_ticks(ax.yaxis)
    ax.set_title('Error del surrogado según cada cuántos pasos se resincroniza con EnergyPlus')
    ax.text(
        0, -0.32,
        'Media de las 5 zonas (banda: zona mejor y peor de la política final). Acciones, caudales y clima de EnergyPlus (bucle abierto).',
        transform=ax.transAxes, fontsize=8, color=INK2,
    )
    save(fig, out, 'fig7_horizonte_resincronizacion.png')
    summary = {
        str(k): {
            'rmse_zone_mean_C': float(np.mean([r['rmse_zones'] for r in res[k]])),
            'rmse_zones_C': np.mean([r['rmse_zones'] for r in res[k]], 0).round(4).tolist(),
            'energy_error_pct': float(np.mean([r['energy_error_pct'] for r in res[k]])),
            'power_rmse_W': float(np.mean([r['power_rmse_W'] for r in res[k]])),
        }
        for k in ks
    }
    summary['closed_loop_rmse_zones_C'] = closed.mean(0).round(4).tolist()
    if early:
        summary['early_policy'] = {
            str(k): {
                'rmse_zone_mean_C': float(np.mean([r['rmse_zones'] for r in early[k]])),
                'energy_error_pct': float(np.mean([r['energy_error_pct'] for r in early[k]])),
            }
            for k in ks
        }
    return summary


def paired_summary(paths):
    out = []
    for path in paths:
        p = Paired(path)
        row = {'file': os.path.basename(path)}
        for sim, get in [('eplus', p.e), ('surrogate', p.s)]:
            dev = np.stack(
                [np.abs(get(f'air_temperature_{z}')[1:] - get(f'heating_setpoint_{z}')[1:]) for z in ZONES], 1
            )
            row[sim] = {
                'return': float(np.nansum(p.term(sim, 'rewards')[1:])),
                'comfort_term': float(np.nansum(p.term(sim, 'comfort')[1:])),
                'energy_term': float(np.nansum(p.term(sim, 'energy')[1:])),
                'energy_kWh': float(get('heat_source_electricity_rate')[1:].sum() * 0.5 / 1000),
                'comfort_violation_pct': float(100 * (dev > 1).mean()),
                'degree_hours': float(np.maximum(dev - 1, 0).sum() * 0.5),
                'mean_water_temperature': float(get('water_temperature')[1:].mean()),
            }
        row['rmse_zones_C'] = [
            float(np.sqrt(np.mean((p.e(f'air_temperature_{z}')[1:] - p.s(f'air_temperature_{z}')[1:]) ** 2)))
            for z in ZONES
        ]
        row['ood_steps'] = int((p.d['surrogate_ood'] > 0).sum())
        out.append(row)
    return out


# ---------------------------------------------------------------------------- #
#                                    Training                                  #
# ---------------------------------------------------------------------------- #


def load_runs(study, folder='runs'):
    runs = {}
    for d in sorted(glob.glob(os.path.join(study, folder, '*_s*'))):
        name = os.path.basename(d)
        scheme, seed = name.rsplit('_s', 1)
        r = {'scheme': scheme, 'seed': int(seed), 'dir': d}
        ep = os.path.join(d, 'episodes.jsonl')
        r['episodes'] = [json.loads(x) for x in open(ep)] if os.path.isfile(ep) else []
        ev = os.path.join(d, 'eval.jsonl')
        r['eval'] = [json.loads(x) for x in open(ev)] if os.path.isfile(ev) else []
        tj = os.path.join(d, 'training.json')
        r['training'] = json.load(open(tj)) if os.path.isfile(tj) else None
        runs[name] = r
    return runs


def by_scheme(runs):
    out = defaultdict(list)
    for r in runs.values():
        out[r['scheme']].append(r)
    return out


def eval_curves(runs, scheme, sim):
    """Checkpoints and validation returns (runs x checkpoints) of a scheme in a simulator."""
    curves = []
    for r in runs.values():
        if r['scheme'] != scheme:
            continue
        pts = {e['checkpoint']: e['return'] for e in r['eval'] if e['sim'] == sim}
        if pts:
            curves.append(pts)
    if not curves:
        return [], np.zeros((0, 0))
    cks = sorted(set.intersection(*[set(c) for c in curves]))
    return cks, np.array([[c[k] for k in cks] for c in curves])


def fig_learning(runs, out, reference=None):
    """Validation penalty (-return, log scale) of the deterministic policy at each checkpoint,
    per training scheme (small multiples): evaluated in EnergyPlus and in the surrogate (mean of
    the seeds, band min-max), with the EnergyPlus-only curve as reference."""
    schemes = [s for s, _, _ in SCHEMES if any(r['scheme'] == s for r in runs.values())]
    ncols = 3
    nrows = int(np.ceil(len(schemes) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(13, 3.4 * nrows + 0.6), sharex=True, sharey=True,
                             gridspec_kw={'hspace': 0.35, 'wspace': 0.08}, squeeze=False)
    ref_cks, ref = eval_curves(runs, 'eplus', 'eplus')
    for ax, scheme in zip(axes.flat, schemes):
        if scheme != 'eplus' and len(ref):
            ax.plot(ref_cks, -ref.mean(0), color=AXIS, lw=2.2, zorder=1)
        for sim, color in [('surrogate', SURROGATE), ('eplus', EPLUS)]:
            cks, v = eval_curves(runs, scheme, sim)
            if not cks:
                continue
            m = -v.mean(0)
            ax.plot(cks, m, color=color, marker='o', ms=3, zorder=3)
            if len(v) > 1:
                ci = np.array([mean_ci(-v[:, i])[1:] for i in range(len(cks))])
                ax.fill_between(cks, np.maximum(ci[:, 0], 0.5 * m), ci[:, 1], color=color, alpha=0.12, lw=0)
            if sim == 'eplus':
                ax.annotate(f'{m[-1]:.0f}', (cks[-1], m[-1]), xytext=(4, -3), textcoords='offset points', fontsize=8, color=INK)
        if reference and 'eplus' in reference:
            ax.axhline(-reference['eplus'], color=INK2, ls='--', lw=0.9)
        ax.set_yscale('log')
        ax.set_title(f'{SCHEME_LABEL[scheme]} ({EPLUS_SHARE[scheme]} % E+)', fontsize=9.5)
    for ax in axes.flat[len(schemes):]:
        ax.set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel('Episodios de entrenamiento')
    for ax in axes[:, 0]:
        ax.set_ylabel('Penalización (−recompensa, log)')
    log_ticks(axes.flat[0].yaxis)
    handles = [
        plt.Line2D([], [], color=EPLUS, marker='o', ms=3),
        plt.Line2D([], [], color=SURROGATE, marker='o', ms=3),
        plt.Line2D([], [], color=AXIS, lw=2.2),
    ]
    labels = [
        'Evaluado en EnergyPlus',
        'Evaluado en el surrogado',
        'Solo EnergyPlus, evaluado en E+ (referencia)',
    ]
    if reference and 'eplus' in reference:
        handles.append(plt.Line2D([], [], color=INK2, ls='--', lw=0.9))
        labels.append('Referencia en EnergyPlus')
    fig.legend(handles, labels, loc='upper left', bbox_to_anchor=(0.08, 0.955), ncol=4, fontsize=8, frameon=False)
    fig.suptitle(
        'Curvas de aprendizaje de PPO según el simulador de entrenamiento: penalización de validación '
        f'(más bajo es mejor; media de {len(ref)} semillas, banda IC 95 %)',
        x=0.08, ha='left', y=1.0, fontsize=10.5, fontweight='bold', color=INK,
    )
    save(fig, out, 'fig3_curvas_aprendizaje.png')


def fig_extension(ext, out, reference=None):
    """EnergyPlus-only vs surrogate-only training continued to 120 episodes: validation in
    EnergyPlus (mean of the seeds, band min-max)."""
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for scheme, color, label in [('eplus', EPLUS, 'Entrenado solo con EnergyPlus'), ('surrogate', SURROGATE, 'Entrenado solo con el surrogado')]:
        cks, v = eval_curves(ext, scheme, 'eplus')
        if not cks:
            continue
        ax.plot(cks, v.mean(0), color=color, marker='o', ms=3, label=label)
        if len(v) > 1:
            ax.fill_between(cks, v.min(0), v.max(0), color=color, alpha=0.12, lw=0)
    if reference and 'eplus' in reference:
        ax.axhline(reference['eplus'], color=INK2, ls='--', lw=0.9, label='best_model')
    ax.axvline(60, color=AXIS, lw=0.8)
    ax.set_xlabel('Episodios de entrenamiento')
    ax.set_ylabel('Recompensa de validación en EnergyPlus')
    ax.set_title('Entrenamiento prolongado a 120 episodios: validación en EnergyPlus (2 semillas)')
    ax.legend(loc='lower right', fontsize=8)
    save(fig, out, 'fig3b_entrenamiento_120_episodios.png')


def spearman(a, b):
    return float(np.corrcoef(rankdata(a), rankdata(b))[0, 1])


def fig_transfer(runs, out):
    """Validation penalty of every checkpoint in the surrogate vs in EnergyPlus (same policy)."""
    pts = []
    for r in runs.values():
        ev = defaultdict(dict)
        for e in r['eval']:
            ev[e['checkpoint']][e['sim']] = e['return']
        pts += [(v['surrogate'], v['eplus']) for v in ev.values() if len(v) == 2]
    if not pts:
        return {}
    a = -np.array(pts)
    fig, ax = plt.subplots(figsize=(5.6, 5.2))
    ax.scatter(a[:, 0], a[:, 1], s=26, color=EPLUS, edgecolor='white', lw=0.8, zorder=3)
    lo, hi = a.min() * 0.9, a.max() * 1.1
    ax.plot([lo, hi], [lo, hi], color=AXIS, lw=1, zorder=1)
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    for axis in (ax.xaxis, ax.yaxis):
        log_ticks(axis)
    rho = spearman(a[:, 0], a[:, 1])
    ratio = a[:, 1] / a[:, 0]
    good = a[:, 1] < 8000
    ax.text(
        0.03, 0.97,
        f'Spearman ρ = {rho:.2f} ({len(a)} checkpoints)\n'
        f'E+ / surrogado: ×{np.median(ratio):.2f} (mediana)\n'
        f'con penalización E+ < 8000: ×{np.median(ratio[good]):.2f}' if good.any() else '',
        transform=ax.transAxes, va='top', fontsize=8, color=INK,
    )
    ax.set_xlabel('Penalización de validación en el surrogado')
    ax.set_ylabel('Penalización de validación en EnergyPlus')
    ax.set_title('¿Ordena el surrogado las políticas igual que EnergyPlus?')
    save(fig, out, 'fig4_surrogado_vs_eplus_checkpoints.png')
    return {
        'spearman': rho,
        'median_ratio_eplus_over_surrogate': float(np.median(ratio)),
        'median_ratio_good': float(np.median(ratio[good])) if good.any() else None,
        'n': len(a),
    }


def fig_final(per_run, out):
    """Final test (last checkpoint, 3 test years) in EnergyPlus and in the surrogate: one small
    dot per training seed (mean of its test years), and the mean with its 95 % interval."""
    metrics = [
        ('return', 'Recompensa (más alto es mejor)'),
        ('comfort_violation_pct', 'Pasos-zona fuera de ±1 °C (%)'),
        ('energy_kWh', 'Consumo eléctrico (kWh / temporada)'),
    ]
    schemes = [s for s, _, _ in SCHEMES if per_run.get(s, {}).get('eplus', {}).get('return')]
    if not schemes:
        return
    n = len(per_run[schemes[0]]['eplus']['seeds'])
    fig, axes = plt.subplots(1, 3, figsize=(13, 0.62 * len(schemes) + 1.7), sharey=True, gridspec_kw={'wspace': 0.08})
    y = np.arange(len(schemes))[::-1]
    for ax, (m, title) in zip(axes, metrics):
        for i, (sim, color, label) in enumerate([('eplus', EPLUS, 'Test en EnergyPlus'), ('surrogate', SURROGATE, 'Test en el surrogado')]):
            yy = y + (0.5 - i) * 0.34
            for yi, scheme in zip(yy, schemes):
                v = np.asarray(per_run[scheme][sim][m], dtype=float)
                if not len(v):
                    continue
                mu, lo, hi = mean_ci(v)
                ax.plot(v, np.full(len(v), yi), 'o', color=color, ms=3.2, alpha=0.4, mew=0, zorder=2)
                ax.plot([lo, hi], [yi, yi], color=color, lw=2.2, solid_capstyle='round', zorder=3)
                ax.plot(mu, yi, 'o', color=color, ms=7, mec='white', mew=1.2, zorder=4,
                        label=label if scheme == schemes[0] else None)
                if sim == 'eplus':
                    ax.annotate(f'{mu:.0f}' if abs(mu) >= 100 else f'{mu:.1f}', (mu, yi),
                                xytext=(0, 6), textcoords='offset points', ha='center', fontsize=7.5, color=INK)
        ax.set_title(title, fontsize=9.5)
        ax.grid(axis='y', visible=False)
        ax.margins(x=0.08)
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5))
    axes[0].set_yticks(y, [f'{SCHEME_LABEL[s]} ({EPLUS_SHARE[s]} % E+)' for s in schemes])
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper left', bbox_to_anchor=(0.0, 1.07), ncol=3, fontsize=8, frameon=False)
    fig.suptitle(
        f'Test final de los agentes (episodio 60) en 3 años meteorológicos nuevos\n'
        f'punto pequeño = cada semilla ({n}); punto grande y línea = media e IC 95 %',
        x=0.0, ha='left', y=1.2, fontsize=10.5, fontweight='bold', color=INK, linespacing=1.4,
    )
    save(fig, out, 'fig5_test_final.png')


def fig_zones_heatmap(zone_viol, out):
    """Comfort violation per zone (%) of the final agents in EnergyPlus."""
    schemes = [s for s, _, _ in SCHEMES if s in zone_viol] + (['best_model'] if 'best_model' in zone_viol else [])
    a = np.array([zone_viol[s] for s in schemes])
    fig, ax = plt.subplots(figsize=(7, 0.45 * len(schemes) + 1.2))
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list('blue', ['#f4f9ff', '#84b9f3', '#257de0', '#0e3d7e'])
    im = ax.imshow(a, cmap=cmap, aspect='auto', vmin=0)
    for i in range(a.shape[0]):
        for j in range(a.shape[1]):
            ax.text(j, i, f'{a[i, j]:.1f}', ha='center', va='center', fontsize=8,
                    color='white' if a[i, j] > 0.55 * a.max() else INK)
    ax.set_xticks(range(len(ZONES)), [ZONE_LABEL[z] for z in ZONES])
    ax.set_yticks(range(len(schemes)), [SCHEME_LABEL.get(s, s) for s in schemes])
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.outline.set_visible(False)
    cb.ax.tick_params(colors=INK2, labelsize=8)
    ax.set_title('Pasos fuera de consigna ±1 °C por zona en EnergyPlus (%)')
    save(fig, out, 'fig6_confort_por_zona.png')


def load_timing(study):
    """Timing benchmarks measured on the idle machine (timing/): simulator steps without agent
    (rl_study.py timing), short training runs (timing/train_<sim>), surrogate network batches
    (timing/batch_threads1.json) and agent episodes (timing/agent/agent_eval.jsonl)."""
    d = os.path.join(study, 'timing')
    if not os.path.isfile(os.path.join(d, 'env_timing.json')):
        return None
    env = json.load(open(os.path.join(d, 'env_timing.json')))

    def med(key, field):
        return float(np.median([r[field] for r in env[key]]))

    t = {'env': {}, 'training': {}, 'decision': {}, 'batch': {}, 'agent': {}}
    for key in env:
        t['env'][key] = {
            'reset_s': med(key, 'reset_seconds'),
            'steps_s': med(key, 'step_seconds'),
            'ms_per_decision': med(key, 'ms_per_decision'),
            'network_ms_per_step': 1e3 * med(key, 'network_seconds') / env[key][0]['steps'],
        }
    for sim, label in [('eplus', 'EnergyPlus'), ('surrogate', 'Surrogado')]:
        path = os.path.join(d, f'train_{sim}', 'episodes.jsonl')
        if os.path.isfile(path):
            eps = [json.loads(x) for x in open(path)]
            wall = float(np.median([e['wall_seconds'] for e in eps]))
            envs = float(np.median([e['env_seconds'] for e in eps]))
            t['training'][label] = {'env_s': envs, 'ppo_s': wall - envs, 'wall_s': wall}
    agent_path = os.path.join(d, 'agent', 'agent_eval.jsonl')
    if os.path.isfile(agent_path):
        rows = [json.loads(x) for x in open(agent_path)]
        for sim in sorted({r['sim'] for r in rows}):
            rs = [r for r in rows if r['sim'] == sim]
            t['agent'][sim] = {
                k: float(np.median([r[k] for r in rs]))
                for k in ('wall_seconds', 'reset_seconds', 'env_seconds', 'policy_seconds', 'decisions')
            }
    e = t['env']
    if 'eplus2' in e:
        t['decision']['EnergyPlus, 2 pasos/h'] = e['eplus2']['ms_per_decision']
    if 'eplus12' in e:
        t['decision']['EnergyPlus, 12 pasos/h (6 subpasos)'] = e['eplus12']['ms_per_decision']
    if 'surrogate2' in e:
        t['decision']['Surrogado (entorno completo)'] = e['surrogate2']['ms_per_decision']
        t['decision']['de ello, red LSTM (lote 1)'] = e['surrogate2']['network_ms_per_step']
    if 'eplus' in t['agent']:
        a = t['agent']['eplus']
        t['decision']['Política PPO (predict, 1 hilo)'] = 1e3 * a['policy_seconds'] / a['decisions']
    for threads in (1, 4):
        path = os.path.join(d, f'batch_threads{threads}.json')
        if os.path.isfile(path):
            t['batch'][str(threads)] = json.load(open(path))
    return t


def fig_timing(timing, out):
    """(a) Wall time per training episode split in simulator and PPO; (b) time per 30-min
    control decision; (c) surrogate network time per sample vs batch size."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.9), gridspec_kw={'wspace': 0.75, 'width_ratios': [1, 1.15, 1]})
    ax = axes[0]
    tr = timing['training']
    labels = list(tr)
    y = np.arange(len(labels))[::-1]
    env = np.array([tr[k]['env_s'] for k in labels])
    ppo = np.array([tr[k]['ppo_s'] for k in labels])
    colors = [EPLUS if 'Energy' in k else SURROGATE for k in labels]
    ax.barh(y, env, 0.6, color=colors)
    ax.barh(y, ppo, 0.6, left=env + 0.2, color=AXIS)
    for yi, e, p_ in zip(y, env, ppo):
        ax.text(e / 2, yi, f'{e:.1f}', va='center', ha='center', fontsize=8, color='white')
        ax.text(e + p_ + 0.5, yi, f'{e + p_:.1f} s', va='center', fontsize=8, color=INK)
    ax.set_yticks(y, labels)
    ax.set_xlabel('s por episodio (temporada) de entrenamiento')
    ax.set_title('Entrenamiento PPO')
    ax.grid(axis='y', visible=False)
    ax.set_xlim(0, (env + ppo).max() * 1.3)
    ax.text(0, -0.42, 'Color: simulador con wrappers. Gris: PPO (rollout + actualización).',
            transform=ax.transAxes, fontsize=7.5, color=INK2)
    ax = axes[1]
    st = timing['decision']
    labels = list(st)
    y = np.arange(len(labels))[::-1]
    v = np.array([st[k] for k in labels])
    colors = [EPLUS if 'Energy' in k else (SURROGATE if 'urrog' in k else AXIS) for k in labels]
    ax.barh(y, v, 0.6, color=colors)
    for yi, vi in zip(y, v):
        ax.text(vi, yi, f' {vi:.2f} ms', va='center', fontsize=8, color=INK)
    ax.set_yticks(y, labels)
    ax.set_xlabel('ms por decisión (30 min simulados)')
    ax.set_title('Coste de un paso de control')
    ax.grid(axis='y', visible=False)
    ax.set_xlim(0, v.max() * 1.35)
    ax = axes[2]
    for threads, color, ls in (('1', SURROGATE, '-'), ('4', INK, '--')):
        b = timing['batch'].get(threads)
        if not b:
            continue
        bs = sorted(int(k) for k in b)
        vals = [b[str(k)]['us_per_sample'] for k in bs]
        ax.plot(bs, vals, color=color, ls=ls, marker='o', ms=4)
        ax.annotate(f'{threads} hilo{"s" if threads != "1" else ""}', (bs[-1], vals[-1]), xytext=(4, 0),
                    textcoords='offset points', fontsize=8, color=color, va='center')
        for k, val in zip(bs, vals):
            if k in (1, 64):
                ax.annotate(f'{val:.0f}', (k, val), xytext=(0, 6), textcoords='offset points', ha='center', fontsize=7.5, color=INK)
    ax.set_xscale('log', base=2)
    ax.set_yscale('log')
    log_ticks(ax.yaxis)
    ax.set_xticks([1, 4, 16, 64, 256], ['1', '4', '16', '64', '256'])
    ax.set_xlabel('Episodios simulados a la vez (lote)')
    ax.set_ylabel('µs de red por paso y episodio')
    ax.set_title('Red del surrogado en lote (CPU)')
    fig.suptitle('Tiempos medidos con la máquina libre (i7-11800H, sin GPU)', x=0.02, ha='left', y=1.04,
                 fontsize=11, fontweight='bold', color=INK)
    save(fig, out, 'fig8_tiempos.png')


def collect_tests(study, runs):
    """Final tests (test.jsonl of every run, selection 'final') and best_model results
    (tests/best_model/agent_eval.jsonl: validation seed 1000, test seeds 2001-2003)."""
    metrics = ['return', 'comfort_term', 'energy_term', 'energy_kWh', 'comfort_violation_pct', 'degree_hours']
    out = {'final': {}, 'zone_violation': {}, 'table': {}, 'per_run': {}, 'best_agree': {}, 'best_is_final': {}}
    for scheme, _, _ in SCHEMES:
        rows = []
        for r in runs.values():
            path = os.path.join(r['dir'], 'test.jsonl')
            if r['scheme'] == scheme and os.path.isfile(path):
                rows += [dict(json.loads(x), run_seed=r['seed']) for x in open(path)]
        if not rows:
            continue
        table = {}
        for selection in ('final', 'best_eplus', 'best_surrogate'):
            for sim in ('eplus', 'surrogate'):
                sel = [x for x in rows if selection in x['selection'] and x['sim'] == sim]
                if sel:
                    table[f'{selection}/{sim}'] = {
                        m: float(np.mean([x[m] for x in sel])) for m in metrics
                    } | {'n': len(sel), 'checkpoints': sorted({(x['run_seed'], x['checkpoint']) for x in sel})}
        out['table'][scheme] = table
        out['final'][scheme] = {
            sim: {m: [x[m] for x in rows if 'final' in x['selection'] and x['sim'] == sim] for m in metrics}
            for sim in ('eplus', 'surrogate')
        }
        # one value per training run (mean of its test years): the unit of the seed statistics
        out['per_run'][scheme] = {}
        for sim in ('eplus', 'surrogate'):
            sel = [x for x in rows if 'final' in x['selection'] and x['sim'] == sim]
            seeds = sorted({x['run_seed'] for x in sel})
            out['per_run'][scheme][sim] = {'seeds': seeds} | {
                m: [float(np.mean([x[m] for x in sel if x['run_seed'] == sd])) for sd in seeds] for m in metrics
            }
        out['best_agree'][scheme] = [
            sorted({x['checkpoint'] for x in rows if x['run_seed'] == sd and 'best_eplus' in x['selection']})
            == sorted({x['checkpoint'] for x in rows if x['run_seed'] == sd and 'best_surrogate' in x['selection']})
            for sd in sorted({x['run_seed'] for x in rows})
        ]
        out['best_is_final'][scheme] = [
            any('best_eplus' in x['selection'] and 'final' in x['selection'] for x in rows if x['run_seed'] == sd)
            for sd in sorted({x['run_seed'] for x in rows})
        ]
        final = [x for x in rows if 'final' in x['selection'] and x['sim'] == 'eplus']
        if final and 'zone_violation_pct' in final[0]:
            out['zone_violation'][scheme] = np.mean([x['zone_violation_pct'] for x in final], 0).tolist()
    path = os.path.join(study, 'tests', 'best_model', 'agent_eval.jsonl')
    if os.path.isfile(path):
        rows = [json.loads(x) for x in open(path)]
        val = {x['sim']: x['return'] for x in rows if x['seed'] == 1000}
        out['best_model_validation'] = val
        for sim in ('eplus', 'surrogate', 'eplus12'):
            test = [x for x in rows if x['sim'] == sim and x['seed'] != 1000]
            if test:
                out[f'best_model_test_{sim}'] = {m: float(np.mean([x[m] for x in test])) for m in metrics}
                if sim == 'eplus' and 'zone_violation_pct' in test[0]:
                    out['zone_violation']['best_model'] = np.mean([x['zone_violation_pct'] for x in test], 0).tolist()
        out['best_model_test'] = out.get('best_model_test_eplus')
    return out


def seed_statistics(tests, runs, agent_rows):
    """Comparisons across training seeds (one value per run): 95 % intervals per scheme,
    differences to EnergyPlus-only (bootstrap interval, permutation p-value, Holm over the
    schemes), dose-response with the EnergyPlus share (Spearman) and the paired optimism gap."""
    per_run = tests.get('per_run', {})
    if 'eplus' not in per_run:
        return {}
    schemes = [k for k, _, _ in SCHEMES if k in per_run]
    others = [k for k in schemes if k != 'eplus']
    out = {'n_runs': {k: len(per_run[k]['eplus']['seeds']) for k in schemes}}
    for sim in ('eplus', 'surrogate'):
        res = {}
        for m in ('return', 'comfort_term', 'energy_term', 'comfort_violation_pct', 'energy_kWh', 'degree_hours'):
            base = per_run['eplus'][sim][m]
            rows = {}
            for k in schemes:
                v = per_run[k][sim][m]
                mu, lo, hi = mean_ci(v)
                rows[k] = {'mean': mu, 'ci95': [lo, hi], 'sd': float(np.std(v, ddof=1)) if len(v) > 1 else 0.0,
                           'values': v}
                if k != 'eplus':
                    rows[k]['diff_vs_eplus'] = float(np.mean(v) - np.mean(base))
                    rows[k]['diff_ci95'] = bootstrap_ci_diff(v, base)
                    rows[k]['p_perm'] = permutation_p(v, base)
            for k, ph in zip(others, holm([rows[k]['p_perm'] for k in others])):
                rows[k]['p_holm'] = ph
            share = [EPLUS_SHARE[k] for k in schemes for _ in per_run[k][sim][m]]
            vals = [x for k in schemes for x in per_run[k][sim][m]]
            rho, p = spearman_perm(share, vals)
            res[m] = {'schemes': rows, 'spearman_share': {'rho': rho, 'p': p}}
        out[f'test_{sim}'] = res
    # Paired episodes (seed 7): optimism of the surrogate = penalty reduction vs EnergyPlus
    gap = defaultdict(list)
    for row in agent_rows:
        scheme = row['file'].rsplit('_s', 2)[0]
        gap[scheme].append(100 * (1 - row['surrogate']['return'] / row['eplus']['return']))
    if gap:
        out['paired_gap_pct'] = {k: {'mean': mean_ci(v)[0], 'ci95': list(mean_ci(v)[1:]), 'values': v}
                                 for k, v in gap.items()}
        share = [EPLUS_SHARE[k] for k in gap for _ in gap[k]]
        rho, p = spearman_perm(share, [x for k in gap for x in gap[k]])
        out['paired_gap_spearman_share'] = {'rho': rho, 'p': p}
    # Validation curves in EnergyPlus: each scheme vs EnergyPlus-only at every checkpoint
    val = {}
    for k in schemes:
        cks, v = eval_curves(runs, k, 'eplus')
        val[k] = {ck: (-v[:, i]).tolist() for i, ck in enumerate(cks)}
    out['validation_eplus'] = {
        k: {
            str(ck): {'mean': mean_ci(x)[0], 'ci95': list(mean_ci(x)[1:])}
            | ({'p_perm_vs_eplus': permutation_p(x, val['eplus'][ck])} if k != 'eplus' and ck in val['eplus'] else {})
            for ck, x in val[k].items()
        }
        for k in schemes
    }
    out['best_checkpoint_same_in_both_sims'] = {
        k: [int(sum(v)), len(v)] for k, v in tests.get('best_agree', {}).items()
    }
    out['best_checkpoint_is_final'] = {k: [int(sum(v)), len(v)] for k, v in tests.get('best_is_final', {}).items()}
    return out


def fig_gap(stats, out):
    """Paired optimism of the surrogate (penalty reduction vs EnergyPlus, same weather and
    setpoints) of every final agent against the EnergyPlus share of its training."""
    gap = stats.get('paired_gap_pct')
    if not gap:
        return
    schemes = [k for k, _, _ in SCHEMES if k in gap]
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    rng = np.random.default_rng(0)
    for i, k in enumerate(schemes):
        v = np.asarray(gap[k]['values'])
        ax.plot(i + rng.uniform(-0.12, 0.12, len(v)), v, 'o', color=INK2, ms=3.5, alpha=0.5, mew=0)
        lo, hi = gap[k]['ci95']
        ax.plot([i, i], [lo, hi], color=INK, lw=2, solid_capstyle='round')
        ax.plot(i, gap[k]['mean'], 'o', color=INK, ms=7, mec='white', mew=1.2)
        ax.annotate(f"{gap[k]['mean']:.1f} %", (i, gap[k]['mean']), xytext=(9, -3), textcoords='offset points',
                    fontsize=8, color=INK)
    ax.set_xticks(range(len(schemes)), [f'{SCHEME_SHORT[k]}\n({EPLUS_SHARE[k]} % E+)' for k in schemes], fontsize=8)
    ax.set_ylabel('Penalización que el surrogado\nno ve (% de la de EnergyPlus)')
    ax.set_ylim(0, None)
    sp = stats['paired_gap_spearman_share']
    n = len(next(iter(gap.values()))['values'])
    ax.set_title('Optimismo del surrogado según cuánto se entrenó con él')
    ax.text(0, -0.36, f'Episodio pareado (mismo clima y consignas, semilla 7) del agente final. Puntos pequeños: cada '
            f'semilla ({n} por esquema); punto grande y línea: media e IC 95 %. Spearman con la proporción de '
            f'EnergyPlus: ρ = {sp["rho"]:.2f}, p = {sp["p"]:.3g}.', transform=ax.transAxes, fontsize=7.5, color=INK2,
            wrap=True)
    save(fig, out, 'fig9_optimismo_vs_proporcion.png')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--study', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    summary = {}
    paired = sorted(
        glob.glob(os.path.join(args.study, 'analysis', 'paired_seed*.npz')),
        key=lambda x: int(x.rsplit('seed', 1)[1][:-4]),
    )
    if paired:
        p = Paired(paired[0])
        fig_zone_control(p, args.out)
        fig_reward(p, args.out)
        summary['paired'] = paired_summary(paired)
        early = sorted(glob.glob(os.path.join(args.study, 'analysis', 'early_*.npz')))
        summary['horizon'] = fig_horizon(paired, args.out, early)
        if early:
            summary['early_paired'] = paired_summary(early)
    agents = sorted(glob.glob(os.path.join(args.study, 'analysis', 'agents', '*_seed*.npz')))
    agent_rows = []
    if agents:
        rows = agent_rows = paired_summary(agents)
        grouped = defaultdict(list)
        for row in rows:
            grouped[row['file'].rsplit('_s', 2)[0]].append(row)
        summary['agents_paired'] = {
            scheme: {
                'n': len(rs),
                **{
                    f'{sim}_{m}': float(np.mean([r[sim][m] for r in rs]))
                    for sim in ('eplus', 'surrogate')
                    for m in ('return', 'comfort_term', 'energy_term', 'energy_kWh', 'comfort_violation_pct', 'degree_hours', 'mean_water_temperature')
                },
                'rmse_zone_mean_C': float(np.mean([np.mean(r['rmse_zones_C']) for r in rs])),
                'ood_steps': int(sum(r['ood_steps'] for r in rs)),
                'per_run': rs,
            }
            for scheme, rs in grouped.items()
        }
    runs = load_runs(args.study)
    tests = collect_tests(args.study, runs)
    summary['tests'] = tests
    summary['training'] = {
        name: r['training'] | {
            'mean_episode_wall_s': float(np.mean([e['wall_seconds'] for e in r['episodes']])),
            'mean_episode_env_s': float(np.mean([e['env_seconds'] for e in r['episodes']])),
        }
        for name, r in runs.items()
        if r['training'] and r['episodes']
    }
    ext = load_runs(args.study, 'runs_ext')
    if ext:
        fig_extension(ext, args.out, tests.get('best_model_validation'))
        summary['extension'] = collect_tests(args.study, ext)['table']
    if runs:
        fig_learning(runs, args.out, tests.get('best_model_validation'))
        summary['transfer'] = fig_transfer(runs, args.out)
    if tests.get('per_run'):
        fig_final(tests['per_run'], args.out)
    if tests.get('zone_violation'):
        fig_zones_heatmap(tests['zone_violation'], args.out)
    stats = seed_statistics(tests, runs, agent_rows)
    if stats:
        summary['stats'] = stats
        fig_gap(stats, args.out)
    timing = load_timing(args.study)
    if timing:
        summary['timing'] = timing
        fig_timing(timing, args.out)
    with open(os.path.join(args.out, 'summary_figures.json'), 'w') as f:
        json.dump(summary, f, indent=1)


if __name__ == '__main__':
    main()
