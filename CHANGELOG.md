# Changelog

## 1.1.0 (2 December 2026), accompanies version 2 of the article

New
- `reduce_matches(l1, l2, pairs)`: reduces the raw output of another supercell search (for example the film and
  substrate vectors of pymatgen's `ZSLGenerator`) to distinct primitive matches: non-primitive matches are
  replaced by their saturation, duplicates merged through the canonical form, reflected pairings counted and
  dropped. Tested on synthetic lists built from the enumeration and on the raw output of pymatgen
  (`tests/test_pymatgen.py`; `examples/reduce_pymatgen.py` for the three pairs of the article: 81, 20 and 205
  distinct primitive matches, all in the enumeration, of which 10, 11 and 23 are returned by pymatgen only as
  multiples).
- `predict(...)['unit_cell_match']` and a CLI warning: the primitive cells themselves match within the tolerance
  (for nearly equal layers, eps above the lattice mismatch). Matches then cluster near that map and the generic
  count is unreliable even at lambda > 2.
- Shape filters with predicted fractions: `--max-aspect`, `--max-ratio`, `--min-length` (Proposition 6 of the
  article), combined through their joint law (`shape_fraction`, closed form on the fundamental domain), since
  the three bound the same shape: shortest period >= L means aspect <= A1 / L^2. Any combination is accepted.
- New scripts with their logs in `figures/`: `check_lemma2.py` (density of the transfer, bounded-weight Monte
  Carlo, 108 checks, with a control in which a wrong exponent of the density is detected), `check_heuristic.py` (the sigma(n) heuristic, supercell by supercell), `shapes.py`,
  `shapes_convergence.py`, `angle_window.py` (windows of twist angles around alignment), `null_model.py`
  (graphene/Ir(111)), `meng_table.py` (Table 1 of Meng et al. 2012, reproduced and completed by one cell),
  `emm_quasinull.py` (matches with very small strain as quasinull subspaces of Eskin-Margulis-Mozes).

Changed
- Tolerances are closed with a relative margin of 1e-12: a match whose principal strain equals eps exactly is
  kept, instead of being decided by rounding. On the settings of the article this changes one count
  (phosphorene/phosphorene, eps = 4 %, A = 400: 706 -> 712 generic matches).
- `enumerate_matches`, `count_matches` and `predict` raise `ValueError` for a non-finite or non-positive area
  instead of returning an empty result.
- `--split` help states that the symmetric one-layer radius is a superset (up to about 4 e'^2 on the
  compressive side).
- Theorem numbers in docstrings, CLI, README and figures follow version 2 of the article.
- `check_transfer.py`: the unreliable Monte Carlo of part (a) is removed (replaced by `check_lemma2.py`); part (c)
  reports its standard error.

Removed
- `lean/GeneralCount.lean` and the elementary identities of `lean/PaperBounds.lean` (they certified algebra that
  is checked by hand and numerically). `PaperBounds.lean` keeps only the integer certificates; all 19 theorems
  compile with Lean 4.36.0 and the standard axioms (`lean/check_bounds_4.36.0.txt`).

## 1.0.0 (30 November 2026), accompanies version 1 of the article

First release.
