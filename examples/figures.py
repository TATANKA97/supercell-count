"""Reproduce the figures of the article (and their data as CSV).

  python examples/figures.py            # writes figures/*.pdf, figures/*.png and figures/*.csv

Figure 1: found / predicted against the regime parameter lambda = eps A / sqrt(a1 a2), five pairs in eleven settings.
Figure 2: smallest achievable strain against supercell area, graphene/hBN and MoS2/WSe2, generic and
          isotropic supercells separately, with the two heuristic laws eps ~ A^(-4/3) and eps ~ A^(-2).
"""
import csv
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
from supercell_count import MATERIALS, enumerate_matches, predict  # noqa: E402
from supercell_count.core import ZETA_K2  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'figures')
BLUE, ORANGE, INK, MUTED, GRID = '#2a78d6', '#eb6834', '#1f1f1e', '#6b6a63', '#e4e3dc'

PAIRS = [  # (layer 1, layer 2, eps, area): the table of the article
    ('graphene', 'hBN', 0.005, 400), ('MoS2', 'WSe2', 0.01, 600), ('phosphorene', 'phosphorene', 0.02, 600),
    ('phosphorene', 'phosphorene', 0.04, 400), ('MoS2', 'WSe2', 0.03, 400), ('phosphorene', 'MoS2', 0.03, 500),
    ('graphene', 'MoS2', 0.02, 500), ('graphene', 'hBN', 0.01, 800), ('graphene', 'hBN', 0.02, 500),
    ('graphene', 'hBN', 0.01, 500),
    ('graphene', 'MoS2', 0.04, 400),
]


def data_regime():
    rows = []
    for n1, n2, eps, A in PAIRS:
        l1, l2 = MATERIALS[n1], MATERIALS[n2]
        p = predict(l1, l2, eps, A)
        found = enumerate_matches(l1, l2, eps, A)
        n_iso = sum(x.isotropic for x in found)
        rows.append({'pair': f'{n1}/{n2}', 'eps': eps, 'area': A, 'lambda': round(p['regime'], 4),
                     'generic_found': len(found) - n_iso, 'generic_predicted': round(p['generic_all'], 2),
                     'isotropic_found': n_iso,
                     'isotropic_predicted': round(6 * p['iso_distinct'], 2) if 'iso_distinct' in p else ''})
        print(rows[-1], flush=True)
    return rows


def data_min_strain(n1, n2, eps_max, A_max):
    """Running minimum over area of the largest principal strain, generic and isotropic separately."""
    l1, l2 = MATERIALS[n1], MATERIALS[n2]
    found = enumerate_matches(l1, l2, eps_max, A_max)
    best = {'generic': math.inf, 'isotropic': math.inf}
    rows = []
    for x in found:                                   # sorted by area
        kind = 'isotropic' if x.isotropic else 'generic'
        if x.max_strain < best[kind]:
            best[kind] = x.max_strain
            rows.append({'pair': f'{n1}/{n2}', 'kind': kind, 'area': round(x.area, 4),
                         'max_strain': x.max_strain, 'theta': round(x.theta % 60, 4)})
    return rows


def write_csv(name, rows):
    with open(os.path.join(OUT, name), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def read_csv(name):
    with open(os.path.join(OUT, name)) as f:
        return list(csv.DictReader(f))


def _style(ax):
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK, labelsize=8)
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def figure_regime(rows):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    _style(ax)
    ax.axvspan(0, 1, color='#f3f2ec', zorder=0)
    ax.axhline(1, color=MUTED, lw=1, ls='--')
    from supercell_count.core import effective_area

    def fac(r, power):          # predictions evaluated at the effective area (whole cells), see discreteness.py
        l1 = MATERIALS[r['pair'].split('/')[0]]
        A = float(r['area'])
        return (effective_area(l1, A) / A) ** power
    lam = [float(r['lambda']) for r in rows]
    gen = [int(r['generic_found']) / (float(r['generic_predicted']) * fac(r, 4)) for r in rows]
    ax.plot(lam, gen, 'o', ms=6, color=BLUE, mec='white', mew=1, label='generic / Corollary 4')
    iso = [(float(r['lambda']), int(r['isotropic_found']) / (float(r['isotropic_predicted']) * fac(r, 2)))
           for r in rows if r['isotropic_predicted'] not in ('', None)]
    ax.plot(*zip(*iso), 's', ms=6, color=ORANGE, mec='white', mew=1, label='isotropic / Theorem 8')
    ax.set_xlabel(r'regime parameter $\lambda=\varepsilon A/\sqrt{a_1a_2}$', fontsize=9, color=INK)
    ax.set_ylabel('found / predicted', fontsize=9, color=INK)
    ax.set_xlim(0, 2.6)
    ax.set_ylim(-0.05, 1.7)
    ax.text(0.5, 1.62, 'DFT-sized cells', ha='center', va='top', fontsize=7.5, color=MUTED)
    ax.legend(fontsize=7.5, frameon=False, loc='lower right')
    fig.tight_layout()
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(OUT, f'fig_regime.{ext}'), dpi=200)


K_CRYSTAL = {('graphene', 'hBN'): 18, ('MoS2', 'WSe2'): 9}   # symmetry factor k of the article (Section 2)


def figure_min_strain(rows):
    import matplotlib.pyplot as plt
    pairs = [('graphene', 'hBN'), ('MoS2', 'WSe2')]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0), sharey=True)
    for ax, (n1, n2) in zip(axes, pairs):
        _style(ax)
        l1, l2 = MATERIALS[n1], MATERIALS[n2]
        sub = [r for r in rows if r['pair'] == f'{n1}/{n2}']
        for kind, color, mk in (('generic', BLUE, 'o'), ('isotropic', ORANGE, 's')):
            pts = [(float(r['area']), float(r['max_strain'])) for r in sub if r['kind'] == kind]
            # keep one marker per record: drop records within 3% of the previous one in strain
            thin = []
            for a, e in pts:
                if thin and e > 0.97 * thin[-1][1]:
                    continue
                thin.append((a, e))
            pts = thin
            if pts:
                x, y = zip(*pts)
                ax.step(x, y, where='post', color=color, lw=1.2, alpha=0.6)
                ax.plot(x, y, mk, ms=4.5, color=color, mec='white', mew=0.8, label=f'{kind} (enumeration)')
        A = np.geomspace(min(float(r['area']) for r in sub), max(float(r['area']) for r in sub), 100)
        p = [predict(l1, l2, 0.01, a) for a in A]
        # predict uses the symmetry of the lattices (k = 18 for two hexagonal ones); the article uses the symmetry
        # of the crystals, k = 9 for two dichalcogenides (threefold), and min_eps_order scales as k^(1/3)
        kfac = (K_CRYSTAL.get((n1, n2), p[0]['symmetry_factor']) / p[0]['symmetry_factor']) ** (1 / 3)
        ax.plot(A, [kfac * q['min_eps_order'] for q in p], color=BLUE, lw=1, ls='--',
                label=r'heuristic $\propto A^{-4/3}$')
        a1 = p[0]['a1']
        rho = l2[0] / l1[0]
        iso = [rho**2 / (math.pi**2 * 4 / (54 * ZETA_K2) * (a / a1) ** 2) for a in A]
        ax.plot(A, iso, color=ORANGE, lw=1, ls='--', label=r'heuristic $\propto A^{-2}$')
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_xlim(4, 1000)
        ax.set_xticks([10, 30, 100, 300, 1000])
        ax.set_xticklabels(['10', '30', '100', '300', '1000'])
        ax.minorticks_off()
        ax.set_title(f'{n1}/{n2}', fontsize=9, color=INK)
        ax.set_xlabel(r'supercell area in layer 1 (Å²)', fontsize=9, color=INK)
    axes[0].set_ylabel('smallest strain (largest principal strain)', fontsize=9, color=INK)
    axes[0].set_yticks([1e-4, 1e-3, 1e-2, 1e-1, 1])
    axes[0].legend(fontsize=7, frameon=False, loc='lower left')
    fig.tight_layout()
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(OUT, f'fig_min_strain.{ext}'), dpi=200)


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    if '--plot-only' not in sys.argv:
        write_csv('regime.csv', data_regime())
        rows = data_min_strain('graphene', 'hBN', 0.02, 700) + data_min_strain('MoS2', 'WSe2', 0.02, 900)
        write_csv('min_strain.csv', rows)
    figure_regime(read_csv('regime.csv'))
    figure_min_strain(read_csv('min_strain.csv'))
