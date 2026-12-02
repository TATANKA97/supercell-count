"""Matches in a window of twist angles around alignment (Corollary `cor:angles`, Theorem `thm:hex`).

  python examples/angle_window.py

For two hexagonal layers a rotation of either layer by 60 degrees gives an equivalent configuration, so the
twist angle is read modulo 60 degrees. By the equidistribution of the angles, the matches with angle within
+-D of 0 (mod 60) are asymptotically a fraction 2D/60 of all matches, for the generic and for the isotropic
family separately. The enumeration is compared with these predictions (evaluated at the effective area).
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from supercell_count.core import enumerate_matches, predict
from supercell_count.materials import MATERIALS

CASES = [('graphene', 'hBN', 0.01, 800.0), ('graphene', 'hBN', 0.02, 500.0), ('graphene', 'MoS2', 0.04, 400.0),
         ('graphene', 'hBN', 0.02, 650.0), ('graphene', 'hBN', 0.03, 450.0)]
WINDOWS = (1.0, 3.0, 5.0)


def main():
    for n1, n2, eps, area in CASES:
        l1, l2 = MATERIALS[n1], MATERIALS[n2]
        ms = enumerate_matches(l1, l2, eps, area)
        p = predict(l1, l2, eps, area, discrete=True)
        print(f'{n1}/{n2}, eps = {eps}, A = {area}, lambda = {p["regime"]:.2f}: '
              f'{sum(not x.isotropic for x in ms)} generic, {sum(x.isotropic for x in ms)} isotropic matches in all; '
              f'generic at theta = 0 exactly (mod 60): '
              f'{sum(not x.isotropic and min(x.theta % 60, 60 - x.theta % 60) < 1e-6 for x in ms)}')
        gen = [x for x in ms if not x.isotropic]
        far = [x for x in gen if min(x.theta % 60, 60 - x.theta % 60) > 1.0]
        print(f'  generic found / predicted: {len(gen) / p["generic_all"]:.3f}; beyond 1 deg of alignment: '
              f'{len(far) / (p["generic_all"] * (1 - 2 / 60)):.3f}; primitive cells match within the tolerance: '
              f'{p["unit_cell_match"]}')
        for D in WINDOWS:
            near = [x for x in ms if min(x.theta % 60, 60 - x.theta % 60) <= D]
            g = sum(not x.isotropic for x in near)
            i = sum(x.isotropic for x in near)
            f = 2 * D / 60
            print(f'  |theta| <= {D:3.1f} deg (mod 60): generic {g} (predicted {f * p["generic_all"]:.0f}), '
                  f'isotropic {i} (predicted {f * p["iso_all"]:.0f}); configurations ~ {(g + i) / 6:.0f} '
                  f'(predicted {f * (p["generic_all"] + p["iso_all"]) / 6:.0f})')


if __name__ == '__main__':
    main()
