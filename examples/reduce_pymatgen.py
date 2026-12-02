"""reduce_matches on the raw output of pymatgen's ZSLGenerator (the three pairs of compare_pymatgen.py).

  python examples/reduce_pymatgen.py      # needs pymatgen

For each pair, the raw pymatgen matches (film and substrate supercell vectors, as returned) are passed to
reduce_matches. Checks: every reduced match is a primitive match of our enumeration at the same area and at
the largest principal strain found by pymatgen (canonical forms compared), and the counts of the reduction
(input, reflected, non-primitive, duplicates) add up. Also reported: how many reduced matches come only from
non-primitive pymatgen matches, i.e. cells that pymatgen returns only as multiples.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
from supercell_count import MATERIALS, enumerate_matches, lattice_basis, reduce_matches  # noqa: E402
from pymatgen.analysis.interfaces.zsl import ZSLGenerator  # noqa: E402


def _v3(B):
    return [np.array([B[0, 0], B[1, 0], 0.0]), np.array([B[0, 1], B[1, 1], 0.0])]


def run(n1, n2, area, tol):
    l1, l2 = MATERIALS[n1], MATERIALS[n2]
    B1, B2 = lattice_basis(*l1), lattice_basis(*l2)
    gen = ZSLGenerator(max_area_ratio_tol=0.09, max_area=area, max_length_tol=tol, max_angle_tol=tol)
    raw = list(gen(_v3(B1), _v3(B2)))
    pairs = [([v[:2] for v in m.film_sl_vectors], [v[:2] for v in m.substrate_sl_vectors]) for m in raw]
    red = reduce_matches(l1, l2, pairs)
    R = red['matches']
    eps = max(x.max_strain for x in R) + 1e-9
    ours = {x.canonical() for x in enumerate_matches(l1, l2, eps, area + 1e-6)}
    missing = [x for x in R if x.canonical() not in ours]
    # reduced matches obtained only through saturation of a non-primitive input
    only_prim = {x.canonical() for x in reduce_matches(
        l1, l2, [p for p, m in zip(pairs, raw) if _primitive_input(l1, l2, p)])['matches']}
    from_multiples = sum(x.canonical() not in only_prim for x in R)
    kept = red['input'] - red['reflected'] - red['duplicates']
    assert kept == len(R), (kept, len(R))
    assert not missing, missing
    print(f"{n1}/{n2} A={area} tol={tol}: raw {red['input']}, reflected {red['reflected']}, "
          f"non-primitive {red['non_primitive']}, duplicates {red['duplicates']} -> {len(R)} distinct primitive "
          f"matches, all in our enumeration at eps={eps:.5f} ({len(ours)} matches); "
          f"{from_multiples} of them returned by pymatgen only as multiples")
    return len(R), from_multiples


def _primitive_input(l1, l2, p):
    r = reduce_matches(l1, l2, [p])
    return r['non_primitive'] == 0 and r['reflected'] == 0


if __name__ == '__main__':
    from importlib.metadata import version
    print('pymatgen', version('pymatgen'))
    for args in [('graphene', 'hBN', 400, 0.01), ('MoS2', 'WSe2', 500, 0.01), ('graphene', 'MoS2', 300, 0.02)]:
        run(*args)
