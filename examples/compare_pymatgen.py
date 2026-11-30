"""Comparison with the Zur-McGill algorithm of pymatgen (ZSLGenerator).

  python examples/compare_pymatgen.py      # needs pymatgen; writes figures/pymatgen_comparison.csv

What is compared. pymatgen returns one match per pair (film sublattice, substrate sublattice) whose reduced
bases agree within relative tolerances on the two lengths and on the angle; it does not require primitivity
and may pair the vectors in a reflected way (det T < 0). Our enumeration counts maps T with det T > 0,
primitive. We therefore compare CLASSES (supercell area, principal strains) of primitive matches.
A pymatgen match with det T < 0 is mapped to det T > 0 by composing with the reflection y -> -y, which is a
symmetry of the hexagonal lattices used here and does not change the principal strains; we report how many
such matches there are. Our spectral tolerance is set to the largest principal strain found by pymatgen,
so every primitive pymatgen class must be among ours; for each class of ours that pymatgen does not
return we apply pymatgen's own criterion (reduce_vectors + is_same_vectors) to our supercells.
"""
import csv
import itertools
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
from supercell_count import MATERIALS, enumerate_matches, lattice_basis  # noqa: E402
from pymatgen.analysis.interfaces.zsl import ZSLGenerator, is_same_vectors, reduce_vectors  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'figures')


def _v3(B):
    return [np.array([B[0, 0], B[1, 0], 0.0]), np.array([B[0, 1], B[1, 1], 0.0])]


def _key(area, e1, e2):
    return (round(area, 3), round(e1, 6), round(e2, 6))


def zsl(l1, l2, area, tol):
    B1, B2 = lattice_basis(*l1), lattice_basis(*l2)
    gen = ZSLGenerator(max_area_ratio_tol=0.09, max_area=area, max_length_tol=tol, max_angle_tol=tol)
    out = []
    for m in gen(_v3(B1), _v3(B2)):
        F = np.array([m.film_sl_vectors[0][:2], m.film_sl_vectors[1][:2]]).T
        S = np.array([m.substrate_sl_vectors[0][:2], m.substrate_sl_vectors[1][:2]]).T
        Mi = np.round(np.linalg.solve(B1, F)).astype(int)
        Ni = np.round(np.linalg.solve(B2, S)).astype(int)
        X = np.hstack([Mi.T, Ni.T])
        g = 0
        for i, j in itertools.combinations(range(4), 2):
            g = math.gcd(g, int(round(X[0, i] * X[1, j] - X[0, j] * X[1, i])))
        T = S @ np.linalg.inv(F)
        e = np.sort(np.sqrt(np.linalg.eigvalsh(T.T @ T)) - 1)
        out.append({'area': abs(np.linalg.det(F)), 'e': e, 'primitive': g == 1, 'reflected': np.linalg.det(T) < 0})
    return out


def passes_zsl(l1, l2, x, tol):
    B1, B2 = lattice_basis(*l1), lattice_basis(*l2)
    P = B1 @ np.array(x.M, dtype=float)
    Q = B2 @ np.array(x.N, dtype=float)
    f = reduce_vectors(*_v3(P))
    s = reduce_vectors(*_v3(Q))
    return bool(is_same_vectors(f, s, max_length_tol=tol, max_angle_tol=tol))


def compare(n1, n2, area, tol):
    l1, l2 = MATERIALS[n1], MATERIALS[n2]
    t = time.time()
    Z = zsl(l1, l2, area, tol)
    tz = time.time() - t
    eps = max(max(abs(z['e'])) for z in Z) + 1e-9
    t = time.time()
    ours = enumerate_matches(l1, l2, eps, area + 1e-6)
    tn = time.time() - t
    kz = {_key(z['area'], *z['e']) for z in Z if z['primitive']}
    by_class = {}
    for x in ours:
        by_class.setdefault(_key(x.area, x.e_min, x.e_max), []).append(x)
    extra = [k for k in by_class if k not in kz]
    extra_passing = [k for k in extra if any(passes_zsl(l1, l2, x, tol) for x in by_class[k])]
    row = {'pair': f'{n1}/{n2}', 'area': area, 'pymatgen_tol': tol, 'pymatgen_matches': len(Z),
           'pymatgen_primitive': sum(z['primitive'] for z in Z),
           'pymatgen_reflected': sum(z['reflected'] for z in Z if z['primitive']),
           'pymatgen_classes': len(kz), 'our_eps': round(eps, 6), 'our_matches': len(ours),
           'our_classes': len(by_class), 'pymatgen_classes_not_in_ours': len(kz - set(by_class)),
           'our_classes_not_in_pymatgen': len(extra),
           'of_which_pass_pymatgen_criterion': len(extra_passing),
           'smallest_area_pymatgen': round(min(z['area'] for z in Z), 3),
           'smallest_area_ours': round(min(x.area for x in ours), 3),
           'seconds_pymatgen': round(tz, 1), 'seconds_ours': round(tn, 1)}
    print(row, flush=True)
    return row


if __name__ == '__main__':
    rows = [compare('graphene', 'hBN', 400, 0.01), compare('MoS2', 'WSe2', 500, 0.01),
            compare('graphene', 'MoS2', 300, 0.02)]
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, 'pymatgen_comparison.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
