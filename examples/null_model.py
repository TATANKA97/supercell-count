"""Null model: how many coincidence cells a tolerance admits by chance (graphene on Ir(111)).

  python examples/null_model.py

Lattice constants and size cut of Meng et al. (Table 1 of their paper): graphene 2.4612 A, Ir(111) surface
2.715 A, hexagonal supercells with side below 25 A, i.e. area below (sqrt(3)/2) 25^2 = 541 A^2. For several
strain tolerances, the enumeration and the two laws give the number of configurations (twist angle up to the
60-degree rotations of the Bravais lattices: generic matches / 18, isotropic matches / 6).
"""
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from supercell_count.core import enumerate_matches, predict

G = (2.4612, 2.4612, 120.0)
IR = (2.715, 2.715, 120.0)
AREA = math.sqrt(3) / 2 * 25.0 ** 2


def main():
    print(f'graphene/Ir(111), area <= {AREA:.0f} A^2 (side 25 A), mismatch {IR[0] / G[0] - 1:.4f}')
    for eps in (0.002, 0.005, 0.01, 0.02, 0.04):
        ms = enumerate_matches(G, IR, eps, AREA)
        p = predict(G, IR, eps, AREA, discrete=True)
        g = sum(not x.isotropic for x in ms)
        i = sum(x.isotropic for x in ms)
        print(f'  eps = {eps:.3f}, lambda = {p["regime"]:.2f}: configurations found {g / 18 + i / 6:.1f} '
              f'(generic {g / 18:.1f}, isotropic {i / 6:.1f}); predicted generic {p["generic_distinct"]:.1f}, '
              f'isotropic {p["iso_distinct"]:.1f}; smallest area {min((x.area for x in ms), default=float("nan")):.1f}')


if __name__ == '__main__':
    main()
