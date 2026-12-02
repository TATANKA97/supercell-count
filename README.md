# supercell-count

How many near-commensurate supercells does a bilayer have, how small can they be, and how far can the
asymptotic formulas be trusted at the cell sizes you can afford? This package gives

* the **predicted number** of primitive matches (common supercell + strain map) of two planar lattices with
  area up to `A` and strain within a tolerance `eps`, counted over all angles (Theorem 1 and Corollary 4 of the article:
  `N ~ 15/(pi zeta(3)) vol(S) A^4/(a1 a2)^2`);
* for two **hexagonal** layers, the asymptotic count of matches with isotropic strain (Theorem 8);
* for **any** two lattices, a **lower bound** on the size of every match (Proposition 9), with its
  sensitivity to the lattice constants;
* the **regime parameter** `lambda = eps A / sqrt(a1 a2)`, an empirical indicator of how far the
  asymptotic counts are from the actual ones;
* a **direct enumeration** of all matches that is complete by construction, checked against an
  independent brute force, an exact count in the Eisenstein integers and pymatgen.

Reference: F. Cappiello, *How many near-commensurate supercells do two-dimensional bilayers have?*, preprint
(2026), doi:[10.5281/zenodo.24686501](https://doi.org/10.5281/zenodo.24686501) (all versions; version 2:
[10.5281/zenodo.24759946](https://doi.org/10.5281/zenodo.24759946)).
Please cite the article if you use the package (see `CITATION.cff`).

## Install

```bash
pip install .                # numpy only
pip install ".[test]"       # + pytest
pip install ".[compare]"    # + pymatgen, for tests/test_pymatgen.py and examples/compare_pymatgen.py
pip install git+https://github.com/TATANKA97/supercell-count.git   # without cloning
```

## Use

```bash
supercell-count graphene hBN --eps 0.005 --area 2000
supercell-count --l1 3.16 3.16 120 --l2 3.28 3.28 120 --eps 0.002 --area 3000 --enumerate
supercell-count phosphorene phosphorene --eps 0.02 --area 600 --tolerance cube
supercell-count MoS2 WSe2 --eps 0.005 --area 800 --split     # eps is the strain per layer, split equally
```

```python
from supercell_count import MATERIALS, predict, enumerate_matches
p = predict(MATERIALS['graphene'], MATERIALS['hBN'], eps=0.001, area=150)
p['min_cells_1'], p['min_cells_2']   # 28 graphene cells, 27 hBN cells: no match within 0.1 % is smaller
cells = enumerate_matches(MATERIALS['graphene'], MATERIALS['hBN'], eps=0.001, area=150)
cells[0]   # the 28/27 cell, theta = +-10.89 deg, isotropic strain -0.087 % with these constants
```

## Conventions (read these before comparing with other codes)

| | |
|---|---|
| **Match** | a map `T = R(theta)(I + E)`, `det T > 0`, taking a supercell of layer 1 onto a supercell of layer 2; `E` symmetric (right polar decomposition); counted once per `T` |
| **Strain** | all of it on layer 1. With strain `e'` split equally between the layers, `1 + e = (1 + e')/(1 - e')`, i.e. `e ~ 2e'` (`--split`) |
| **Tolerance** | `spectral` (default): both principal strains `abs(e_i) <= eps`. `cube`: `abs(E_ij) <= eps` |
| **Area** | area of the supercell in layer 1, in angstrom^2. Cells: `n2 a2 = n1 a1 det(I + E)`; atoms = `n1 s1 + n2 s2` |
| **Counting** | every angle `theta` in `[0, 360)` is counted, and only primitive matches (not multiples of smaller ones). Configurations distinct up to the rotations of each layer: divide by `abs(SO(L1)) abs(SO(L2)) / 2` (18 for two hexagonal layers), except isotropic matches. These are rotations of the Bravais lattices: for physically distinct stackings of crystals with only threefold rotations (h-BN, dichalcogenides) use the crystal rotation groups, e.g. 9 for two dichalcogenides (Remark 3 of the article) |
| **Reflections** | matches with one layer reflected (`det T < 0`) are a separate family with the same asymptotics; not included |

Comparing with pymatgen's `ZSLGenerator`: ZSL returns one match per pair of sublattices whose reduced bases
agree within relative length and angle tolerances, does not require primitivity, can return the same pair
of shapes more than once and includes reflected pairings. Compare classes `(area, principal strains)` of
primitive matches, as `examples/compare_pymatgen.py` does.

## Which number to trust

* **Proposition 9** (`min_cells_1`, `min_cells_2`) is a theorem: no match within the tolerance has fewer
  cells. For nearly equal layers it depends strongly on the lattice constants (`--uncertainty` shows the
  range on a grid), and it gives 1 when the cell areas differ by less than the tolerance allows.
* The **asymptotic counts** are exact only for large cells. In the enumerations of the article, for
  `lambda < 1` the generic count is off by a factor 3 or more, the isotropic count of hexagonal pairs
  (Theorem 8) stays within 15 % for `eps <= 0.01`, and isotropic matches are the majority up to
  `lambda ~ 0.7` but not at 0.94; for `1 <= lambda < 2` the generic count was off by -51 % to +28 % on
  real pairs; for `2 <= lambda <= 5` it was within -10 % / +9 % for lattices without special symmetry
  (within -5 % / +6 % for `lambda >= 4`) and between -20 % and +19 % for symmetric ones. The sign of the
  deviation depends on the pair. `lambda` is an indicator, not a correction: pairs with the same `lambda`
  can differ. These bands come from tests with `eps >= 1 %`; at fixed `lambda` the deviation grows as `eps`
  decreases.
* When the primitive cells themselves match within the tolerance (`unit_cell_match` in `predict`, and a
  warning in the CLI: for nearly equal layers, `eps` above the lattice mismatch), matches cluster near that
  map and the generic count fails even at `lambda > 2` (by +23 % and +44 % at `lambda ~ 2.5` for
  graphene/hBN in the article).
* **Compare at the effective area.** An enumeration counts whole cells, `n1 <= floor(A/a1)`; compare it
  with the formulas at `A_eff = (floor(A/a1) + 1/2) a1` (`predict(..., discrete=True)`), otherwise small
  cells show a spurious deviation of up to about `+-2 a1/A` (`examples/discreteness.py`).
* The estimates of the smallest area and smallest strain are order-of-magnitude heuristics and can be off
  by a large factor (for graphene/hBN at 0.1 % they give 970 A^2, the true smallest cell has 147 A^2).

## Tools in this package that may be useful elsewhere

* `enumerate_matches` / `count_matches`: complete enumeration of near-coincidences of any two planar
  lattices (annulus + parallelogram search on the second lattice; standard ingredients: Hermite normal
  forms, Lagrange-Gauss reduction). Epitaxy and substrate screening, interface builders, moire cells.
* `size_bound`: a certificate, before any search, of the minimum number of cells of each layer (smallest
  denominator of a fraction in an interval). Discards impossible pairs in high-throughput screening; proves
  minimality of specific cells.
* `examples/theorem_tests.py` (`eisenstein_coprime_count`): direct count of isotropic matches of hexagonal
  layers via coprime Eisenstein integers.
* `reduce_matches(l1, l2, pairs)`: reduces the raw output of a supercell search (pairs of film and substrate
  supercell vectors, e.g. `m.film_sl_vectors`, `m.substrate_sl_vectors` from pymatgen's `ZSLGenerator`) to
  distinct primitive matches: non-primitive ones are replaced by their saturation, duplicates merged, reflected
  pairings counted and dropped. Tested on synthetic lists built from the enumeration and on the raw output of pymatgen
  (`examples/reduce_pymatgen.py`).
* `examples/compare_pymatgen.py`: removes non-primitive multiples, repeated shapes and reflected pairings
  from lattice-matching output and compares classes (area, principal strains).
* `predict`: expected number of chance coincidences, usable as a null model when assigning an observed
  superstructure to a commensurate cell. `generic_all` and `iso_all` count matches over all angles (Corollary 4,
  Theorem 8); `generic_distinct` and `iso_distinct` count configurations up to rotations of the layers.
* `--uncertainty`: sensitivity of every estimate to the lattice constants.
* Symmetry is detected on the reduced lattice parameters with a relative tolerance of 1e-6 on the lengths
  and 1e-6 degrees on the angle: give hexagonal or square lattices with exactly equal lengths, or the
  isotropic family and the symmetry factors are not used.
* `lean/PaperBounds.lean`: reusable integer-window lemmas for certifying minimal supercells.

## Lattice constants

`src/supercell_count/materials.py` lists experimental bulk room-temperature values with their sources: primary
diffraction measurements, except MoS2 and MoSe2, as tabulated in Wilson and Yoffe (1969).
For graphite three primary measurements disagree beyond their errors (2.4589, 2.4617, 2.464 angstrom).
Use the constants of the method you will run.

## Tests and reproducibility

```bash
pytest -q                          # formulas, bounds, 28/27 cell, enumeration = brute force (9 cases)
python examples/figures.py         # Figures 1-2 and Table 2 of the article
python examples/theorem_tests.py   # tests of Corollary 4 and Theorem 8 (all series)
python examples/graphene_hbn.py    # graphene/hBN and MoS2/WS2 numbers
python examples/compare_pymatgen.py
python examples/convergence.py     # rate of convergence for a generic pair (slow: up to ~20 min per point)
python examples/convergence_pairs.py
python examples/discreteness.py    # all ratios recomputed at the effective area
python examples/check_lemma2.py    # Lemma 2: density of the transfer, bounded-weight Monte Carlo
python examples/check_transfer.py  # Z = 2 pi^2 and the spectral volume
python examples/check_heuristic.py # the sigma(n) heuristic for the constant, supercell by supercell
python examples/shapes.py          # shapes of the supercells against the hyperbolic measure
python examples/shapes_convergence.py  # convergence of the shape tails (about 25 min)
python examples/angle_window.py    # matches in angle windows around alignment
python examples/null_model.py      # graphene/Ir(111): cells admitted by chance
python examples/meng_table.py      # Table 1 of Meng et al. 2012, reproduced and completed by one cell
python examples/emm_quasinull.py   # matches with very small strain as quasinull subspaces (Eskin-Margulis-Mozes)
python examples/reduce_pymatgen.py # reduce_matches on the raw output of pymatgen (needs pymatgen)
```

Outputs are in `figures/` (CSV, logs, PDF/PNG).

The enumeration takes, for every sublattice of layer 1 with reduced basis `p1, p2`, the lattice vectors
`q1` of layer 2 in the annulus `(1 +- e)|p1|` and, for each, the vectors `q2` in the parallelogram fixed by
the conditions on `q1 . q2` and `det[q1, q2]`; these conditions are necessary, so nothing is missed. The
brute force in `tests/test_core.py` is independent: annuli for each column separately, no coupling, no
reduction on layer 2.

Only the integer certificates of the article (the integer-window bounds and the strains of the smallest cells) are
checked in Lean 4 v4.36.0 with Mathlib (`lean/PaperBounds.lean`, log in `lean/`; run `lake build` in `lean/`).
The theorems (Schmidt's theorem, the transfer lemma, the counts) are not machine-checked.

## Licence

MIT, see `LICENSE`.
