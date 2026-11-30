"""Command-line interface: `supercell-count graphene hBN --eps 0.005 --area 2000 [--enumerate]`."""
import argparse
import math
import sys

from .core import predict, enumerate_matches, orbits, split_to_one_layer
from .materials import MATERIALS


def _regime_note(lam):
    if lam < 1:
        return ("small cells: special families (isotropic, symmetric) dominate; the generic count can be off "
                "by a factor 3 or more; trust the bound and the enumeration")
    if lam < 2:
        return "intermediate: deviations of the generic count between -51% and +28% on real pairs"
    return ("larger cells: generic count within -10%/+9% for lattices without special symmetry, "
            "-20%/+19% for symmetric ones, in the tests of the article (empirical)")


def main(argv=None):
    ap = argparse.ArgumentParser(prog='supercell-count', description=__doc__)
    ap.add_argument('materials', nargs='*', help='two names among: ' + ', '.join(MATERIALS))
    ap.add_argument('--l1', nargs=3, type=float, metavar=('a', 'b', 'gamma'), help='layer 1 (angstrom, degrees)')
    ap.add_argument('--l2', nargs=3, type=float, metavar=('a', 'b', 'gamma'), help='layer 2 (angstrom, degrees)')
    ap.add_argument('--eps', type=float, required=True, help='strain tolerance (0.005 = 0.5%%)')
    ap.add_argument('--area', type=float, required=True, help='maximum supercell area in layer 1 (angstrom^2)')
    ap.add_argument('--tolerance', choices=['spectral', 'cube'], default='spectral')
    ap.add_argument('--split', action='store_true',
                    help='eps is the strain on each layer with the mismatch split equally (convention of Koda et al. 2016)')
    ap.add_argument('--uncertainty', type=float, default=0.01,
                    help='lattice-constant uncertainty (angstrom) for the sensitivity analysis; 0 disables it')
    ap.add_argument('--enumerate', action='store_true', help='direct enumeration (slow for large areas)')
    ap.add_argument('--show', type=int, default=10, help='number of smallest supercells to list')
    s = ap.parse_args(argv)

    if s.split:
        e_in = s.eps
        s.eps = split_to_one_layer(e_in)
        print(f"split convention: eps per layer {e_in} -> eps on one layer {s.eps:.6g}")
    if s.l1 and s.l2:
        l1, l2 = tuple(s.l1), tuple(s.l2)
    elif len(s.materials) == 2:
        unknown = [m for m in s.materials if m not in MATERIALS]
        if unknown:
            ap.error(f"unknown material(s) {', '.join(unknown)}; available: {', '.join(MATERIALS)} "
                     "(names are case-sensitive), or give --l1 and --l2")
        l1, l2 = MATERIALS[s.materials[0]], MATERIALS[s.materials[1]]
    else:
        ap.error('give two material names or --l1 and --l2')

    try:
        P = predict(l1, l2, s.eps, s.area, s.tolerance)
    except ValueError as err:
        ap.error(str(err))
    print(f"layer 1: a={l1[0]} b={l1[1]} gamma={l1[2]}  (cell {P['a1']:.3f} A^2)")
    print(f"layer 2: a={l2[0]} b={l2[1]} gamma={l2[2]}  (cell {P['a2']:.3f} A^2)")
    print(f"tolerance {s.tolerance}, eps = {s.eps}, area <= {s.area} A^2 ({s.area / P['a1']:.0f} cells of layer 1)")
    print(f"regime parameter lambda = eps*A/sqrt(a1 a2) = {P['regime']:.2f}  [{_regime_note(P['regime'])}]")
    print("\nGeneric strain (Corollary 4, asymptotic):")
    print(f"  matches over all angles:            {P['generic_all']:.1f}")
    print(f"  distinct up to lattice rotations (/ {P['symmetry_factor']:.0f}): {P['generic_distinct']:.1f}")
    print(f"  order of the smallest area for this eps:   {P['min_area_order']:.0f} A^2 (heuristic)")
    print(f"  order of the smallest strain for this area: {P['min_eps_order']:.2e} (heuristic)")
    if 'iso_distinct' in P:
        print("\nHexagonal layers, isotropic strain (Theorem 7):")
        print(f"  matches over all angles:            {P['iso_all']:.1f}")
        print(f"  distinct up to 60-degree rotations: {P['iso_distinct']:.1f}")
    print("\nLower bound (Proposition 8), every match within the tolerance, any angle and strain:")
    print(f"  at least {P['min_cells_1']} cells of layer 1 and {P['min_cells_2']} cells of layer 2")

    if s.uncertainty > 0:
        d = s.uncertainty
        cases = []
        for f1 in (-1, 1):
            for f2 in (-1, 1):
                m1 = (l1[0] + f1 * d, l1[1] + f1 * d * l1[1] / l1[0], l1[2])
                m2 = (l2[0] + f2 * d, l2[1] + f2 * d * l2[1] / l2[0], l2[2])
                cases.append(predict(m1, m2, s.eps, s.area, s.tolerance))
        lo = min(c['generic_all'] for c in cases)
        hi = max(c['generic_all'] for c in cases)
        print(f"\nSensitivity to the lattice constants (+-{d} A on each layer):")
        print(f"  generic count from {lo:.1f} to {hi:.1f}")
        if 'iso_distinct' in P:
            lo = min(c['iso_all'] for c in cases)
            hi = max(c['iso_all'] for c in cases)
            print(f"  isotropic count (all angles) from {lo:.1f} to {hi:.1f}")
        grid = []
        for f1 in [i / 10 for i in range(-10, 11)]:
            for f2 in [i / 10 for i in range(-10, 11)]:
                m1 = (l1[0] + f1 * d, l1[1] + f1 * d * l1[1] / l1[0], l1[2])
                m2 = (l2[0] + f2 * d, l2[1] + f2 * d * l2[1] / l2[0], l2[2])
                q = predict(m1, m2, s.eps, s.area, s.tolerance)
                grid.append((q['min_cells_1'], q['min_cells_2']))
        print(f"  Proposition 8 on a 21 x 21 grid of constants: layer 1 from {min(g[0] for g in grid)} to "
              f"{max(g[0] for g in grid)} cells, layer 2 from {min(g[1] for g in grid)} to {max(g[1] for g in grid)}")
        print("  (for nearly equal layers the bound is decided by the constants, not by the materials)")

    if s.enumerate:
        found = enumerate_matches(l1, l2, s.eps, s.area, s.tolerance)
        n_iso = sum(x.isotropic for x in found)
        n_gen = len(found) - n_iso
        print(f"\nDirect enumeration: {len(found)} matches over all angles ({n_gen} generic, {n_iso} isotropic)")
        Q = predict(l1, l2, s.eps, s.area, s.tolerance, discrete=True)   # whole cells: compare at A_eff
        print(f"  generic found / predicted by Corollary 4 (at the effective area): {n_gen / Q['generic_all']:.2f}")
        if 'iso_all' in P and P['iso_all'] > 0:
            print(f"  isotropic found / predicted by Theorem 7 (at the effective area): {n_iso / Q['iso_all']:.2f}")
        print("  smallest supercells (one line per symmetry orbit):")
        for grp in orbits(found)[:s.show]:
            x = grp[0]
            print(f"  area {x.area:8.1f} A^2 ({x.area / P['a1']:.0f} cells)  theta {x.theta:8.3f} deg  "
                  f"principal strains ({x.e_min:+.2e}, {x.e_max:+.2e})  {'isotropic' if x.isotropic else '':9s} [x{len(grp)}]")
    return 0


if __name__ == '__main__':
    sys.exit(main())
