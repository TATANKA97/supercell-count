"""Numbers of the section "Real materials" for graphene/hBN and MoS2/WS2.

  python examples/graphene_hbn.py

Convention: T maps the supercell of layer 1 (graphene, MoS2) onto that of layer 2 (hBN, WS2); strains are on
layer 1. The integer bounds and the strains of the 28/27 cell are also certified in lean/PaperBounds.lean.
"""
import math
import os
import sys
from fractions import Fraction as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
from supercell_count import enumerate_matches  # noqa: E402
from supercell_count.core import cell_area, size_bound  # noqa: E402

CONSTANTS = {   # graphite, h-BN (angstrom)
    '2.46 / 2.504': (2.46, 2.504),
    'Howe 2003 / Paszkowicz 2002': (2.4617, 2.5047),
    'Koda 2016 (DFT)': (2.467, 2.512),
    'Baskin-Meyer 1955': (2.4589, 2.5047),
    'Trucano-Chen 1975': (2.464, 2.5047),
}
EPS = 0.001

print('graphene/hBN, eps = 0.1 % (spectral), strain on graphene')
for name, (ag, ah) in CONSTANTS.items():
    l1, l2 = (ag, ag, 120.0), (ah, ah, 120.0)
    a1, a2 = cell_area(*l1), cell_area(*l2)
    rho = F(str(ah)) / F(str(ag))
    e28 = math.sqrt(float(F(27, 28) * rho**2)) - 1
    b = size_bound(a1, a2, EPS)
    # smallest aligned n x n on m x m cell with |e| <= eps: e = m rho / n - 1
    n, m = next((n, m) for n in range(1, 300) for m in range(1, n + 1) if abs(m * float(rho) / n - 1) <= EPS)
    # enumeration just above the bound: the smallest match, any strain, any angle
    found = enumerate_matches(l1, l2, EPS, a1 * (b['size_bound_other'] + 2) + 1e-6)
    small = f'{found[0].area / a1:.0f} graphene cells, theta {found[0].theta % 60:.3f}' if found else 'none'
    print(f'  {name:28s} 28/27 cell: {100 * e28:+.4f} %;  Prop. 9: hBN >= {b["size_bound"]}, graphene >= '
          f'{b["size_bound_other"]};  smallest found up to {b["size_bound_other"] + 2} graphene cells: {small};  '
          f'aligned {n}x{n} on {m}x{m} ({100 * (m * float(rho) / n - 1):+.4f} %, {2 * n * n + 2 * m * m} atoms)')

ag = CONSTANTS['Howe 2003 / Paszkowicz 2002'][0]
print('  h-BN constants of Paszkowicz 2002 (Tab. 1), mostly 2.5038-2.505 A, with graphene ' + str(ag) + ': 28/27 cell '
      + ', '.join(f'{100 * (math.sqrt(27 / 28) * ah / ag - 1):+.4f} % at {ah}' for ah in (2.5038, 2.505)))

print('\nMoS2/WS2, eps = 0.05 %: Proposition 9 (bound on the layer with the larger cell) on a 21 x 21 grid of '
      '+-0.01 angstrom around 3.1604 / 3.1532')
vals, none = [], 0
for i in range(-10, 11):
    for j in range(-10, 11):
        c1, c2 = 3.1604 + i * 0.001, 3.1532 + j * 0.001
        b = size_bound(cell_area(c1, c1, 120), cell_area(c2, c2, 120), 0.0005)
        if 'size_bound' in b:
            vals.append(b['size_bound'])
        else:
            none += 1
c = size_bound(cell_area(3.1604, 3.1604, 120), cell_area(3.1532, 3.1532, 120), 0.0005)
print(f'  central constants: at least {c["size_bound"]} cells of layer {c["size_bound_layer"]}')
print(f'  on the grid: from {min(vals)} to {max(vals)} cells; no bound at {none} of 441 points (|rho^2 - 1| too small)')

print('\n28/27 cell with the experimental constants: all matches with 28 graphene cells, eps = 0.1 %')
l1, l2 = (2.4617, 2.4617, 120.0), (2.5047, 2.5047, 120.0)
a1 = cell_area(*l1)
found = enumerate_matches(l1, l2, EPS, 28.5 * a1)
c28 = [x for x in found if round(x.area / a1) == 28]
print(f'  {len(c28)} matches, {sum(x.isotropic for x in c28)} isotropic, angles mod 60: '
      f'{sorted({round(x.theta % 60, 3) for x in c28})}')

print('\nProposition 9, exact criterion, eps = 0.1 %, against enumeration up to min_cells_1 + 3 cells of layer 1')
from supercell_count import MATERIALS  # noqa: E402
for n1, n2 in [('graphene', 'MoS2'), ('graphene', 'WSe2'), ('hBN', 'MoS2'), ('graphene', 'hBN')]:
    l1, l2 = MATERIALS[n1], MATERIALS[n2]
    a1, a2 = cell_area(*l1), cell_area(*l2)
    b = size_bound(a1, a2, EPS)
    found = enumerate_matches(l1, l2, EPS, a1 * (b['min_cells_1'] + 3) + 1e-6)
    m1 = min((round(x.area / a1) for x in found), default=None)
    print(f'  {n1}/{n2}: bound n1 >= {b["min_cells_1"]}, n2 >= {b["min_cells_2"]}; smallest n1 found up to '
          f'{b["min_cells_1"] + 3}: {m1}')
