"""Command-line interface: `supercell-count graphene hBN --eps 0.005 --area 2000 [--enumerate]`."""
import argparse
import math
import sys

import numpy as np

from .core import (predict, enumerate_matches, orbits, split_to_one_layer, rotation_order, lattice_basis,
                   cell_aspect, period_ratio)
from .materials import MATERIALS


def _regime_note(lam):
    if lam < 1:
        return ("small cells: special families (isotropic, symmetric) can dominate; the generic count can be off "
                "by a factor 3 or more; trust the bound and the enumeration")
    if lam < 2:
        return "intermediate: deviations of the generic count between -51% and +28% on real pairs"
    return ("larger cells: generic count within -10%/+9% for lattices without special symmetry, "
            "-20%/+19% for symmetric ones, in the tests of the article (empirical, eps >= 1%; at fixed "
            "lambda the deviation grows as eps decreases)")


def _perturbed(l, d):
    """Lattice parameters at the corners of +-d: a and b independently, unless a symmetry ties them (a = b in
    a square or hexagonal lattice), in which case they move together and the symmetry is kept."""
    a, b, g = l
    if rotation_order(*l) > 2:
        return [(a + f * d, b + f * d, g) for f in (-1, 1)]
    return [(a + f * d, b + h * d, g) for f in (-1, 1) for h in (-1, 1)]


def _scaled_area(l, d):
    """Lattice with both lengths shifted by d (Proposition 9 depends only on the cell areas)."""
    a, b, g = l
    return (a + d, b + d, g)


def main(argv=None):
    ap = argparse.ArgumentParser(prog='supercell-count', description=__doc__)
    ap.add_argument('materials', nargs='*', help='two names among: ' + ', '.join(MATERIALS))
    ap.add_argument('--l1', nargs=3, type=float, metavar=('a', 'b', 'gamma'), help='layer 1 (angstrom, degrees)')
    ap.add_argument('--l2', nargs=3, type=float, metavar=('a', 'b', 'gamma'), help='layer 2 (angstrom, degrees)')
    ap.add_argument('--eps', type=float, required=True, help='strain tolerance (0.005 = 0.5%%)')
    ap.add_argument('--area', type=float, required=True, help='maximum supercell area in layer 1 (angstrom^2)')
    ap.add_argument('--tolerance', choices=['spectral', 'cube'], default='spectral')
    ap.add_argument('--split', action='store_true',
                    help='eps is the strain on each layer with the mismatch split equally (convention of Koda et al. 2016); '
                         'converted to the symmetric one-layer radius (1+e)/(1-e)-1, a superset that on the '
                         'compressive side admits up to about 4e^2 beyond the split tolerance')
    ap.add_argument('--uncertainty', type=float, default=0.01,
                    help='lattice-constant uncertainty (angstrom) for the sensitivity analysis; 0 disables it')
    ap.add_argument('--min-length', type=float, default=None,
                    help='keep supercells whose shortest period in layer 1 is at least this (angstrom)')
    ap.add_argument('--max-aspect', type=float, default=None,
                    help='keep supercells with aspect area/|shortest period|^2 at most this (1 = square-like; '
                         'a rectangle a x b has aspect b/a)')
    ap.add_argument('--max-ratio', type=float, default=None,
                    help='keep supercells whose two shortest periods have ratio at most this (Schmidt 1998)')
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
        P = predict(l1, l2, s.eps, s.area, s.tolerance, min_length=s.min_length, max_aspect=s.max_aspect,
                    max_ratio=s.max_ratio)
    except ValueError as err:
        ap.error(str(err))
    print(f"layer 1: a={l1[0]} b={l1[1]} gamma={l1[2]}  (cell {P['a1']:.3f} A^2)")
    print(f"layer 2: a={l2[0]} b={l2[1]} gamma={l2[2]}  (cell {P['a2']:.3f} A^2)")
    print(f"tolerance {s.tolerance}, eps = {s.eps}, area <= {s.area} A^2 ({s.area / P['a1']:.0f} cells of layer 1)")
    print(f"regime parameter lambda = eps*A/sqrt(a1 a2) = {P['regime']:.2f}  [{_regime_note(P['regime'])}]")
    if P['unit_cell_match']:
        print("WARNING: the primitive cells themselves match within the tolerance; matches cluster near that map "
              "(near alignment) and the generic count can be off by tens of percent even at lambda > 2")
    print("\nGeneric strain (Corollary 4, asymptotic):")
    print(f"  matches over all angles:            {P['generic_all']:.1f}")
    print(f"  distinct up to lattice rotations (/ {P['symmetry_factor']:.0f}): {P['generic_distinct']:.1f}")
    print(f"  order of the smallest area for this eps:   {P['min_area_order']:.0f} A^2 (heuristic)")
    print(f"  order of the smallest strain for this area: {P['min_eps_order']:.2e} (heuristic)")
    if 'iso_distinct' in P:
        print("\nHexagonal layers, isotropic strain (Theorem 8):")
        print(f"  matches over all angles:            {P['iso_all']:.1f}")
        print(f"  distinct up to 60-degree rotations: {P['iso_distinct']:.1f}")
    if 'generic_shape' in P:
        print("\nShape restriction (equidistribution of shapes, asymptotic):")
        print(f"  generic matches with the required shape: {P['generic_shape']:.1f}")
        if 'iso_shape' in P:
            print(f"  isotropic matches (hexagonal cells) with the required shape: {P['iso_shape']:.1f}")
    print("\nLower bound (Proposition 9), every match within the tolerance, any angle and strain:")
    print(f"  at least {P['min_cells_1']} cells of layer 1 and {P['min_cells_2']} cells of layer 2")

    if s.uncertainty > 0:
        d = s.uncertainty
        cases = [predict(m1, m2, s.eps, s.area, s.tolerance) for m1 in _perturbed(l1, d) for m2 in _perturbed(l2, d)]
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
                q = predict(_scaled_area(l1, f1 * d), _scaled_area(l2, f2 * d), s.eps, s.area, s.tolerance)
                grid.append((q['min_cells_1'], q['min_cells_2']))
        print(f"  Proposition 9 on a 21 x 21 grid of lattice constants (+-{d} A on each length): layer 1 from {min(g[0] for g in grid)} to "
              f"{max(g[0] for g in grid)} cells, layer 2 from {min(g[1] for g in grid)} to {max(g[1] for g in grid)}")
        print("  (for nearly equal layers the bound is decided by the constants, not by the materials)")

    if s.enumerate:
        found = enumerate_matches(l1, l2, s.eps, s.area, s.tolerance)
        n_iso = sum(x.isotropic for x in found)
        n_gen = len(found) - n_iso
        print(f"\nDirect enumeration: {len(found)} matches over all angles ({n_gen} generic, {n_iso} isotropic)")
        if s.min_length is not None or s.max_aspect is not None or s.max_ratio is not None:
            B1 = lattice_basis(*l1)
            keep = []
            for x in found:
                Pc = B1 @ np.array(x.M, float)
                asp = cell_aspect(Pc)
                rat = period_ratio(Pc)
                short = math.sqrt(x.area / asp)
                if (s.max_aspect is None or asp <= s.max_aspect + 1e-12) and \
                        (s.max_ratio is None or rat <= s.max_ratio + 1e-12) and \
                        (s.min_length is None or short >= s.min_length - 1e-12):
                    keep.append(x)
            print(f"  with the required shape: {len(keep)} ({sum(not x.isotropic for x in keep)} generic)")
            found = keep
        Q = predict(l1, l2, s.eps, s.area, s.tolerance, discrete=True)   # whole cells: compare at A_eff
        print(f"  generic found / predicted by Corollary 4 (at the effective area): {n_gen / Q['generic_all']:.2f}")
        if 'iso_all' in P and P['iso_all'] > 0:
            print(f"  isotropic found / predicted by Theorem 8 (at the effective area): {n_iso / Q['iso_all']:.2f}")
        print("  smallest supercells (one line per symmetry orbit):")
        for grp in orbits(found)[:s.show]:
            x = grp[0]
            print(f"  area {x.area:8.1f} A^2 ({x.area / P['a1']:.0f} cells)  theta {x.theta:8.3f} deg  "
                  f"principal strains ({x.e_min:+.2e}, {x.e_max:+.2e})  {'isotropic' if x.isotropic else '':9s} [x{len(grp)}]")
    return 0


if __name__ == '__main__':
    sys.exit(main())
