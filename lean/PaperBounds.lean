import Mathlib

/-!
# Numbers of the supercell paper, single convention

Convention: T maps the supercell of layer 1 onto that of layer 2. For every match
n₂ a₂ = n₁ a₁ det(I+E), with nᵢ the number of cells of layer i and aᵢ its cell area; with r = a₂/a₁ and
D = det(I+E): D n₁ = r n₂. With principal strains in [−ε, ε], D ∈ [(1−ε)², (1+ε)²].
For two hexagonal layers r = ρ², with ρ the ratio of the lattice constants.

Covered:
* the lower bound on the size of matches, both closed forms (r > (1+ε)² and r < (1−ε)²), for any pair of lattices and any strain whose
  determinant lies in the window; the bound on the determinant from the principal strains;
* graphene/hBN at ε = 0.1% for five choices of constants: integer bound on the hBN cells (27, 27, 26, 26, 29)
  and hence on the graphene cells (28, 28, 27, 27, 30), for any strain and angle;
* the strain of the 28/27 cell for the five choices and the aligned 56/55 cell with the experimental
  constants;
* the lower bound for MoS₂/WS₂ at ε = 0.05% (at least 180 MoS₂ cells, `bound_MoS2_WS2`) and, with the exact
  criterion at ε = 0.1%, for graphene/MoS₂ (17 MoS₂ cells, `exact_graphene_MoS2`), graphene/WSe₂ (9 WSe₂ cells,
  `exact_graphene_WSe2`) and h-BN/MoS₂ (22 MoS₂ cells, `exact_hBN_MoS2`);
Not covered: the lattice constants themselves (experimental data), the existence of the cells (enumeration),
and every theorem of the paper (asymptotic counts, shapes, transfer). Version 1 also certified elementary
identities (constants, Jacobian, the primitive in the computation of Z, an exponent of a removed section);
they were algebra checked by hand and numerically, and have been removed.
-/

namespace PaperBounds

/-- Determinant: principal strains in [−ε, ε] give D = (1+e₁)(1+e₂) ∈ [(1−ε)², (1+ε)²]. -/
theorem det_window (e1 e2 ε : ℝ) (hε : ε < 1) (h1 : |e1| ≤ ε) (h2 : |e2| ≤ ε) :
    (1 - ε) ^ 2 ≤ (1 + e1) * (1 + e2) ∧ (1 + e1) * (1 + e2) ≤ (1 + ε) ^ 2 := by
  have a1 := abs_le.mp h1
  have a2 := abs_le.mp h2
  constructor <;> nlinarith [a1.1, a1.2, a2.1, a2.2]

/-- Lower bound, closed form: r > (1+ε)². Then n₁ > n₂ and n₂ (r − (1−ε)²) ≥ (1−ε)². -/
theorem window (n1 n2 : ℕ) (r2 D ε : ℝ) (hlow : (1 - ε) ^ 2 ≤ D) (hup : D ≤ (1 + ε) ^ 2)
    (hr : r2 > (1 + ε) ^ 2) (hn : D * n1 = r2 * n2) (h2 : 0 < n2) :
    n2 < n1 ∧ (n2 : ℝ) * (r2 - (1 - ε) ^ 2) ≥ (1 - ε) ^ 2 := by
  have hD : 0 ≤ D := le_trans (by positivity) hlow
  have hn2 : (0 : ℝ) < n2 := by exact_mod_cast h2
  have hlt : (n2 : ℝ) < n1 := by
    by_contra hc
    push Not at hc
    have : r2 * n2 ≤ (1 + ε) ^ 2 * n2 := by
      calc r2 * n2 = D * n1 := hn.symm
        _ ≤ D * n2 := by apply mul_le_mul_of_nonneg_left hc hD
        _ ≤ (1 + ε) ^ 2 * n2 := by apply mul_le_mul_of_nonneg_right hup; linarith
    nlinarith
  have hlt' : n2 < n1 := by exact_mod_cast hlt
  refine ⟨hlt', ?_⟩
  have hge : (n2 : ℝ) + 1 ≤ n1 := by exact_mod_cast hlt'
  have : (1 - ε) ^ 2 * ((n2 : ℝ) + 1) ≤ r2 * n2 := by
    calc (1 - ε) ^ 2 * ((n2 : ℝ) + 1) ≤ D * ((n2 : ℝ) + 1) := by
          apply mul_le_mul_of_nonneg_right hlow; positivity
      _ ≤ D * n1 := by apply mul_le_mul_of_nonneg_left hge hD
      _ = r2 * n2 := hn
  nlinarith

/-- Lower bound, closed form: r < (1−ε)². Then n₂ > n₁ and n₁ ((1+ε)² − r) ≥ r. -/
theorem window_two (n1 n2 : ℕ) (r2 D ε : ℝ) (hlow : (1 - ε) ^ 2 ≤ D) (hup : D ≤ (1 + ε) ^ 2)
    (hr0 : 0 < r2) (hr : r2 < (1 - ε) ^ 2) (hn : D * n1 = r2 * n2) (h1 : 0 < n1) :
    n1 < n2 ∧ (n1 : ℝ) * ((1 + ε) ^ 2 - r2) ≥ r2 := by
  have hn1 : (0 : ℝ) < n1 := by exact_mod_cast h1
  have hlt : (n1 : ℝ) < n2 := by
    by_contra hc
    push Not at hc
    have : D * n1 ≤ r2 * n1 := by
      calc D * n1 = r2 * n2 := hn
        _ ≤ r2 * n1 := by apply mul_le_mul_of_nonneg_left hc hr0.le
    nlinarith
  have hlt' : n1 < n2 := by exact_mod_cast hlt
  refine ⟨hlt', ?_⟩
  have hge : (n1 : ℝ) + 1 ≤ n2 := by exact_mod_cast hlt'
  have : r2 * ((n1 : ℝ) + 1) ≤ (1 + ε) ^ 2 * n1 := by
    calc r2 * ((n1 : ℝ) + 1) ≤ r2 * n2 := by apply mul_le_mul_of_nonneg_left hge hr0.le
      _ = D * n1 := hn.symm
      _ ≤ (1 + ε) ^ 2 * n1 := by apply mul_le_mul_of_nonneg_right hup; positivity
  nlinarith

/-- From the real bound to the integer bound, ε = 0.1%: n₂ ≥ k and n₁ ≥ k + 1. -/
theorem integer_bound (n1 n2 k : ℕ) (r2 D : ℝ) (hlow : (1 - 1 / 1000) ^ 2 ≤ D)
    (hup : D ≤ (1 + 1 / 1000) ^ 2) (hr : r2 > (1 + 1 / 1000) ^ 2)
    (hk : ((k : ℝ) - 1) * (r2 - (1 - 1 / 1000) ^ 2) < (1 - 1 / 1000) ^ 2)
    (hn : D * n1 = r2 * n2) (h2 : 0 < n2) : k ≤ n2 ∧ k + 1 ≤ n1 := by
  have hf := window n1 n2 r2 D (1 / 1000) hlow hup hr hn h2
  have h := hf.2
  have hpos : r2 - (1 - 1 / 1000) ^ 2 > 0 := by nlinarith
  have : ((k : ℝ) - 1) < n2 := by
    by_contra hc
    push Not at hc
    nlinarith
  have : (k : ℝ) < n2 + 1 := by linarith
  have : k < n2 + 1 := by exact_mod_cast this
  have := hf.1
  omega

/-- Graphene/hBN, ε = 0.1%, any strain and angle: hBN cells ≥ k, graphene cells ≥ k + 1.
With r = ρ² (ratio of the areas of the hexagonal cells). -/
theorem bound_table (n1 n2 : ℕ) (D : ℝ) (hl : (1 - 1 / 1000) ^ 2 ≤ D) (hu : D ≤ (1 + 1 / 1000) ^ 2)
    (hn : D * n1 = (2504 / 2460) ^ 2 * n2) (h2 : 0 < n2) : 27 ≤ n2 ∧ 28 ≤ n1 :=
  integer_bound n1 n2 27 _ D hl hu (by norm_num) (by norm_num) hn h2

theorem bound_experimental (n1 n2 : ℕ) (D : ℝ) (hl : (1 - 1 / 1000) ^ 2 ≤ D)
    (hu : D ≤ (1 + 1 / 1000) ^ 2)
    (hn : D * n1 = (25047 / 24617) ^ 2 * n2) (h2 : 0 < n2) : 27 ≤ n2 ∧ 28 ≤ n1 :=
  integer_bound n1 n2 27 _ D hl hu (by norm_num) (by norm_num) hn h2

theorem bound_koda (n1 n2 : ℕ) (D : ℝ) (hl : (1 - 1 / 1000) ^ 2 ≤ D) (hu : D ≤ (1 + 1 / 1000) ^ 2)
    (hn : D * n1 = (2512 / 2467) ^ 2 * n2) (h2 : 0 < n2) : 26 ≤ n2 ∧ 27 ≤ n1 :=
  integer_bound n1 n2 26 _ D hl hu (by norm_num) (by norm_num) hn h2

theorem bound_baskin (n1 n2 : ℕ) (D : ℝ) (hl : (1 - 1 / 1000) ^ 2 ≤ D) (hu : D ≤ (1 + 1 / 1000) ^ 2)
    (hn : D * n1 = (25047 / 24589) ^ 2 * n2) (h2 : 0 < n2) : 26 ≤ n2 ∧ 27 ≤ n1 :=
  integer_bound n1 n2 26 _ D hl hu (by norm_num) (by norm_num) hn h2

theorem bound_trucano (n1 n2 : ℕ) (D : ℝ) (hl : (1 - 1 / 1000) ^ 2 ≤ D) (hu : D ≤ (1 + 1 / 1000) ^ 2)
    (hn : D * n1 = (25047 / 24640) ^ 2 * n2) (h2 : 0 < n2) : 29 ≤ n2 ∧ 30 ≤ n1 :=
  integer_bound n1 n2 29 _ D hl hu (by norm_num) (by norm_num) hn h2

/-- The 28/27 cell: (1 + e)² = 27 ρ²/28. Strain of graphene, in parts per million. -/
theorem cell_table : (1 - (456 : ℚ) / 10 ^ 6) ^ 2 < 27 / 28 * (2504 / 2460) ^ 2 ∧
    27 / 28 * (2504 / 2460) ^ 2 < (1 - (455 : ℚ) / 10 ^ 6) ^ 2 := by norm_num

theorem cell_experimental : (1 - (867 : ℚ) / 10 ^ 6) ^ 2 < 27 / 28 * (25047 / 24617) ^ 2 ∧
    27 / 28 * (25047 / 24617) ^ 2 < (1 - (866 : ℚ) / 10 ^ 6) ^ 2 := by norm_num

theorem cell_koda : (1 - (108 : ℚ) / 10 ^ 6) ^ 2 < 27 / 28 * (2512 / 2467) ^ 2 ∧
    27 / 28 * (2512 / 2467) ^ 2 < (1 - (107 : ℚ) / 10 ^ 6) ^ 2 := by norm_num

theorem cell_baskin : (1 + (271 : ℚ) / 10 ^ 6) ^ 2 < 27 / 28 * (25047 / 24589) ^ 2 ∧
    27 / 28 * (25047 / 24589) ^ 2 < (1 + (272 : ℚ) / 10 ^ 6) ^ 2 := by norm_num

theorem cell_trucano : (1 - (1800 : ℚ) / 10 ^ 6) ^ 2 < 27 / 28 * (25047 / 24640) ^ 2 ∧
    27 / 28 * (25047 / 24640) ^ 2 < (1 - (1799 : ℚ) / 10 ^ 6) ^ 2 := by norm_num

/-- Aligned 56 × 56 on 55 × 55 cell with the experimental constants: e = 55ρ/56 − 1 lies between
−0.0702% and −0.0701%. -/
theorem aligned_experimental : 1 - (702 : ℚ) / 10 ^ 6 < 55 / 56 * (25047 / 24617) ∧
    55 / 56 * (25047 / 24617) < 1 - (701 : ℚ) / 10 ^ 6 := by norm_num

/-- Lower bound, closed form, for MoS₂/WS₂ at ε = 0.05% with the constants 3.1604 / 3.1532 Å
(layer 1 = MoS₂, r = (3.1532/3.1604)² < (1−ε)²): every match has at least 180 MoS₂ cells. -/
theorem bound_MoS2_WS2 (n1 n2 : ℕ) (D : ℝ) (hl : (1 - 1 / 2000) ^ 2 ≤ D)
    (hu : D ≤ (1 + 1 / 2000) ^ 2) (hn : D * n1 = (31532 / 31604) ^ 2 * n2) (h1 : 0 < n1) :
    180 ≤ n1 := by
  have hw := window_two n1 n2 ((31532 / 31604) ^ 2) D (1 / 2000) hl hu (by positivity)
    (by norm_num) hn h1
  have h := hw.2
  by_contra hc
  push Not at hc
  have hc1 : n1 ≤ 179 := by omega
  have hc2 : (n1 : ℝ) ≤ 179 := by exact_mod_cast hc1
  have hpos : (0 : ℝ) < (1 + 1 / 2000) ^ 2 - (31532 / 31604) ^ 2 := by norm_num
  nlinarith [mul_le_mul_of_nonneg_right hc2 hpos.le]

set_option maxHeartbeats 4000000 in
/-- Lower bound, exact criterion, graphene/MoS₂ at ε = 0.1% (constants 2.4617 / 3.1604 Å, layer 1 =
graphene): every match has at least 17 MoS₂ cells (no integer n₁ fits for n₂ ≤ 16). -/
theorem exact_graphene_MoS2 (n1 n2 : ℕ) (D : ℝ) (hl : (1 - 1 / 1000) ^ 2 ≤ D)
    (hu : D ≤ (1 + 1 / 1000) ^ 2) (hn : D * n1 = (31604 / 24617) ^ 2 * n2) (h2 : 0 < n2) :
    17 ≤ n2 := by
  by_contra hc
  push Not at hc
  have hb : n2 ≤ 16 := by omega
  have hD : (0 : ℝ) ≤ D := le_trans (by norm_num) hl
  have hn1 : n1 ≤ 27 := by
    by_contra h'
    push Not at h'
    have a : (28 : ℝ) ≤ n1 := by exact_mod_cast h'
    have b : (n2 : ℝ) ≤ 16 := by exact_mod_cast hb
    nlinarith [mul_le_mul hl a (by norm_num) hD]
  interval_cases n2 <;> interval_cases n1 <;> norm_num at hn <;> linarith

/-- Lower bound, exact criterion, graphene/WSe₂ at ε = 0.1% (constants 2.4617 / 3.282 Å, layer 1 =
graphene): every match has at least 9 WSe₂ cells. -/
theorem exact_graphene_WSe2 (n1 n2 : ℕ) (D : ℝ) (hl : (1 - 1 / 1000) ^ 2 ≤ D)
    (hu : D ≤ (1 + 1 / 1000) ^ 2) (hn : D * n1 = (32820 / 24617) ^ 2 * n2) (h2 : 0 < n2) :
    9 ≤ n2 := by
  by_contra hc
  push Not at hc
  have hb : n2 ≤ 8 := by omega
  have hD : (0 : ℝ) ≤ D := le_trans (by norm_num) hl
  have hn1 : n1 ≤ 15 := by
    by_contra h'
    push Not at h'
    have a : (16 : ℝ) ≤ n1 := by exact_mod_cast h'
    have b : (n2 : ℝ) ≤ 8 := by exact_mod_cast hb
    nlinarith [mul_le_mul hl a (by norm_num) hD]
  interval_cases n2 <;> interval_cases n1 <;> norm_num at hn <;> linarith

set_option maxHeartbeats 4000000 in
/-- Lower bound, exact criterion, h-BN/MoS₂ at ε = 0.1% (constants 2.5047 / 3.1604 Å, layer 1 =
h-BN): every match has at least 22 MoS₂ cells. -/
theorem exact_hBN_MoS2 (n1 n2 : ℕ) (D : ℝ) (hl : (1 - 1 / 1000) ^ 2 ≤ D)
    (hu : D ≤ (1 + 1 / 1000) ^ 2) (hn : D * n1 = (31604 / 25047) ^ 2 * n2) (h2 : 0 < n2) :
    22 ≤ n2 := by
  by_contra hc
  push Not at hc
  have hb : n2 ≤ 21 := by omega
  have hD : (0 : ℝ) ≤ D := le_trans (by norm_num) hl
  have hn1 : n1 ≤ 34 := by
    by_contra h'
    push Not at h'
    have a : (35 : ℝ) ≤ n1 := by exact_mod_cast h'
    have b : (n2 : ℝ) ≤ 21 := by exact_mod_cast hb
    nlinarith [mul_le_mul hl a (by norm_num) hD]
  interval_cases n2 <;> interval_cases n1 <;> norm_num at hn <;> linarith

end PaperBounds

#print axioms PaperBounds.bound_MoS2_WS2
#print axioms PaperBounds.exact_graphene_MoS2
#print axioms PaperBounds.exact_graphene_WSe2
#print axioms PaperBounds.exact_hBN_MoS2
#print axioms PaperBounds.window
#print axioms PaperBounds.window_two
#print axioms PaperBounds.det_window
#print axioms PaperBounds.bound_experimental
#print axioms PaperBounds.integer_bound
#print axioms PaperBounds.bound_trucano
#print axioms PaperBounds.cell_trucano
#print axioms PaperBounds.aligned_experimental
#print axioms PaperBounds.bound_table
#print axioms PaperBounds.bound_koda
#print axioms PaperBounds.bound_baskin
#print axioms PaperBounds.cell_table
#print axioms PaperBounds.cell_experimental
#print axioms PaperBounds.cell_koda
#print axioms PaperBounds.cell_baskin
