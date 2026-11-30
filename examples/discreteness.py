"""Discreteness of the area cutoff: compare counts with the asymptotic formulas at the effective area.

  python examples/discreteness.py      # reads figures/*.csv, writes figures/discreteness.log

Matches are counted with n1 <= floor(A/a1) cells in layer 1, so the count is a step function of A, while the
formulas of Theorems 1 and 3 are continuous in A. To first order (Euler-Maclaurin) a sum over n <= N of a
density proportional to n^3 equals the continuous count at N + 1/2. The fair comparison therefore uses
A_eff = (floor(A/a1) + 1/2) a1: the generic prediction scales by (A_eff/A)^4 and the isotropic one by
(X_eff/X)^2 with X = A/a1. Without this, small cells carry a spurious deviation of up to about +-2 a1/A.
"""
import csv
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
from supercell_count import MATERIALS  # noqa: E402
from supercell_count.core import cell_area  # noqa: E402

FIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'figures')
L2_OBL = (1.0712, math.hypot(0.3881, 0.9467), math.degrees(math.atan2(0.9467, 0.3881)))
THEOREM1_L1 = {'Z2 / oblique': (1.0, 1.0, 90.0), 'oblique / oblique': (1.0, 1.3, 100.0),
               'Z2 / hexagonal x 1.07': (1.0, 1.0, 90.0), 'Z2 / 1.07 Z[sqrt-2]': (1.0, 1.0, 90.0),
               'Z2 / 1.07 Z[sqrt-5]': (1.0, 1.0, 90.0), 'phosphorene twisted': (1.0, 1.3233, 90.0)}
PAIRS_L1 = {'oblique A / oblique B': (1.0, 1.13, 77.0), 'oblique C / oblique D': (1.0, 1.3, 100.0),
            'hexagonal / oblique E': (1.0, 1.0, 120.0)}


def eff(area, a1):
    return (math.floor(area / a1 + 1e-9) + 0.5) * a1


def read(name):
    with open(os.path.join(FIG, name)) as f:
        return list(csv.DictReader(f))


def line(label, area, a1, found, predicted, power=4):
    ae = eff(area, a1)
    raw = found / predicted
    corr = found / (predicted * (ae / area) ** power)
    return f'{label:34s} A={area:8.2f} n1<={math.floor(area / a1 + 1e-9):5d}  raw {raw:6.3f}  corrected {corr:6.3f}', corr


if __name__ == '__main__':
    out = []
    out.append('Corollary 4 tests (cube tolerance)')
    for r in read('theorem1_tests.csv'):
        a1 = cell_area(*THEOREM1_L1[r['pair']])
        s, _ = line(f"{r['pair']} eps={r['eps']}", float(r['area']), a1, int(r['found']), float(r['predicted']))
        out.append('  ' + s + f"  lambda {r['lambda']}")
    out.append('Convergence, Z2 / oblique (cube tolerance)')
    for r in read('convergence.csv'):
        s, _ = line(f"eps={r['eps']}", float(r['area']), 1.0, int(r['found']), float(r['predicted']))
        out.append('  ' + s + f"  lambda {r['lambda']}")
    out.append('Further generic pairs (cube tolerance)')
    for r in read('convergence_pairs_all.csv'):
        a1 = cell_area(*PAIRS_L1[r['pair']])
        s, _ = line(f"{r['pair']} eps={r['eps']}", float(r['area']), a1, int(r['found']), float(r['predicted']))
        out.append('  ' + s + f"  lambda {r['lambda']}")
    out.append('Real pairs (spectral tolerance): generic, then isotropic')
    for r in read('regime.csv'):
        n1 = r['pair'].split('/')[0]
        a1 = cell_area(*MATERIALS[n1])
        area = float(r['area'])
        gf, gp = int(r['generic_found']), float(r['generic_predicted'])
        s, _ = line(f"{r['pair']} eps={r['eps']}", area, a1, gf, gp) if gf > 0 else (
            f"{r['pair']} eps={r['eps']}: no generic match", None)
        out.append('  ' + s + f"  lambda {r['lambda']}")
        if r['isotropic_predicted']:
            s, _ = line('    isotropic', area, a1, int(r['isotropic_found']), float(r['isotropic_predicted']), power=2)
            out.append('  ' + s)
    text = '\n'.join(out)
    print(text)
    with open(os.path.join(FIG, 'discreteness.log'), 'w') as f:
        f.write(text + '\n')


def latex_tables():
    """LaTeX rows for the article (regime table and Corollary 4 tests), with predictions at the effective area."""
    rows = []
    for r in sorted(read('regime.csv'), key=lambda r: float(r['lambda'])):
        l1 = MATERIALS[r['pair'].split('/')[0]]
        A = float(r['area'])
        f4 = (eff(A, cell_area(*l1)) / A) ** 4
        f2 = (eff(A, cell_area(*l1)) / A) ** 2
        gp = float(r['generic_predicted']) * f4
        gf = int(r['generic_found'])
        g = f'${gf}/{gp:.0f}$ \\ (${gf / gp:.2f}$)'
        if r['isotropic_predicted']:
            ip = float(r['isotropic_predicted']) * f2
            i = f"${r['isotropic_found']}/{ip:.0f}$ \\ (${int(r['isotropic_found']) / ip:.2f}$)"
        else:
            i = '--'
        rows.append(f"{r['pair']} & ${r['eps']}$ & ${r['area']}$ & ${float(r['lambda']):.2f}$ & {g} & {i}\\\\")
    return rows


if __name__ == '__main__' and '--latex' in sys.argv:
    print('\n'.join(latex_tables()))
