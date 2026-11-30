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
* the width of the isotropic window, (1+ε)² − (1−ε)² = 4ε;
* graphene/hBN at ε = 0.1% for five choices of constants: integer bound on the hBN cells (27, 27, 26, 26, 29)
  and hence on the graphene cells (28, 28, 27, 27, 30), for any strain and angle;
* the strain of the 28/27 cell for the five choices, the aligned 56/55 cell with the experimental
  constants, and the conversion between strain conventions;
* identities and assembly of the constants of the general and isotropic counts (ζ(3) and ζ_K(2) are kept as variables:
  their numerical values are not certified);
* the lower bound for MoS₂/WS₂ at ε = 0.05% (at least 180 MoS₂ cells, `bound_MoS2_WS2`) and, with the exact
  criterion at ε = 0.1%, for graphene/MoS₂ (17 MoS₂ cells, `exact_graphene_MoS2`), graphene/WSe₂ (9 WSe₂ cells,
  `exact_graphene_WSe2`) and h-BN/MoS₂ (22 MoS₂ cells, `exact_hBN_MoS2`);
* the exponent δ₁,₀ = 1/47 of the conditional error term (`delta_Di`);
* the primitive of the integrand of the normalisation Z (`primitive_Z`; its limits are not certified).
Not covered: the lattice constants themselves (experimental data), the existence of the cells (enumeration).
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

/-- Width of the isotropic window: exactly 4ε in the convention of T. -/
theorem width (ε : ℝ) : (1 + ε) ^ 2 - (1 - ε) ^ 2 = 4 * ε := by ring

/-- Split convention (Koda et al.): 1 + ε = (1 + ε')/(1 − ε'), hence ε = 2ε'/(1 − ε'). -/
theorem conversion (e : ℝ) (he : e ≠ 1) : (1 + e) / (1 - e) - 1 = 2 * e / (1 - e) := by
  have h : (1 - e) ≠ 0 := sub_ne_zero.mpr (Ne.symm he)
  field_simp
  ring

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

/-- Isotropic count, assembly of the constant: volume (2π²ε X²/ρ²), covolume of Z[ω]² ((√3/2)² = 3/4),
action of the units (36): (4/3) · 2π² ε / 36 = 2π² ε / 27. -/
theorem hexagonal_constant (ε : ℝ) :
    (4 / 3) * (2 * Real.pi ^ 2 * ε) / 36 = 2 * Real.pi ^ 2 * ε / 27 := by
  ring

/-- Isotropic count, volume: ∫₀^√X π r² (4ε/ρ²) 2π r dr with s = √X, i.e. 8π² ε/ρ² · s⁴/4 = 2π² ε X²/ρ². -/
theorem hexagonal_volume (ε c s : ℝ) :
    ∫ r in (0:ℝ)..s, 8 * Real.pi ^ 2 * c * ε * r ^ 3 = 2 * Real.pi ^ 2 * c * ε * s ^ 4 := by
  rw [intervalIntegral.integral_const_mul, integral_pow]
  ring

/-- Normalisation Z = 2π²: algebraic identities used in the analytic computation (Appendix A). -/
theorem identity_Z (s : ℝ) : (1 - s ^ 2) ^ 2 + 4 * s ^ 2 = (1 + s ^ 2) ^ 2 := by ring

theorem integrand_Z (s : ℝ) (hs : s ≠ 0) :
    1 / (s * (1 + s ^ 2)) - (1 - s ^ 2) / (s * (1 + s ^ 2) ^ 2) = 2 * s / (1 + s ^ 2) ^ 2 := by
  have h1 : (1 + s ^ 2) ≠ 0 := by positivity
  field_simp
  ring

/-- Ratio of the two families for hexagonal layers:
N_gen/N_iso = (20/ζ(3)) λ⁴/ε ÷ (6 · 2π²/(27 ζ_K(2))) λ²/ε. -/
theorem family_ratio (ζ3 ζK lam ε : ℝ) (h3 : ζ3 ≠ 0) (hK : ζK ≠ 0) (hl : lam ≠ 0) (he : ε ≠ 0) :
    (20 / ζ3 * lam ^ 4 / ε) / (6 * (2 * Real.pi ^ 2 / (27 * ζK)) * lam ^ 2 / ε)
      = 45 * ζK / (Real.pi ^ 2 * ζ3) * lam ^ 2 := by
  have hπ : Real.pi ≠ 0 := Real.pi_ne_zero
  field_simp
  ring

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

/-- Conditional error term: the exponent δ₁,₀ of Di's Theorem 1.1(i), formula (36), for n = 4, d = e = 2 over ℚ:
κ = 1, γ = 0, b_γ = min(κd, κe/(e−1)) − γκn = 2, q₄ = 2⌈3/2⌉ = 4, ρ = κ(n²−1) = 15, β = max(d−1, e−1) = 1,
α = 1, so δ = κ n b_γ / (2 q₄ (b_γ + ρβ + ρ max(b_γ/α, γ))) = 1/47. -/
theorem delta_Di :
    let κ : ℚ := 1; let n : ℚ := 4; let d : ℚ := 2; let e : ℚ := 2; let γ : ℚ := 0; let α : ℚ := 1
    let b := min (κ * d) (κ * e / (e - 1)) - γ * κ * n
    let q : ℚ := 4; let ρ := κ * (n ^ 2 - 1); let β := max (d - 1) (e - 1)
    κ * n * b / (2 * q * (b + ρ * β + ρ * max (b / α) γ)) = 1 / 47 := by
  norm_num

/-- Appendix A: F(s) = −arctan(s)/s − 1/(1+s²) is a primitive of the integrand of I on (0, ∞). The
limits F(0⁺) = −2 and F(∞) = 0 are not certified here. -/
theorem primitive_Z (s : ℝ) (hs : 0 < s) :
    HasDerivAt (fun t => -(Real.arctan t / t) - (1 + t ^ 2)⁻¹)
      (Real.arctan s / s ^ 2 - (1 - s ^ 2) / (s * (1 + s ^ 2) ^ 2)) s := by
  have hs0 : s ≠ 0 := hs.ne'
  have hq0 : (1 + s ^ 2) ≠ 0 := by positivity
  have h1 : HasDerivAt Real.arctan (1 / (1 + s ^ 2)) s := Real.hasDerivAt_arctan s
  have hq : HasDerivAt (fun t => Real.arctan t / t)
      ((1 / (1 + s ^ 2) * s - Real.arctan s * 1) / s ^ 2) s := h1.div (hasDerivAt_id s) hs0
  have h3 : HasDerivAt (fun t => 1 + t ^ 2) (2 * s) s := by
    simpa using (hasDerivAt_pow 2 s).const_add 1
  have hinv : HasDerivAt (fun t => (1 + t ^ 2)⁻¹) (-(2 * s) / (1 + s ^ 2) ^ 2) s := h3.inv hq0
  convert hq.neg.sub hinv using 1
  field_simp
  ring

end PaperBounds

#print axioms PaperBounds.bound_MoS2_WS2
#print axioms PaperBounds.exact_graphene_MoS2
#print axioms PaperBounds.exact_graphene_WSe2
#print axioms PaperBounds.exact_hBN_MoS2
#print axioms PaperBounds.delta_Di
#print axioms PaperBounds.primitive_Z
#print axioms PaperBounds.window
#print axioms PaperBounds.window_two
#print axioms PaperBounds.det_window
#print axioms PaperBounds.bound_experimental
#print axioms PaperBounds.integer_bound
#print axioms PaperBounds.bound_trucano
#print axioms PaperBounds.cell_trucano
#print axioms PaperBounds.aligned_experimental
#print axioms PaperBounds.hexagonal_constant
#print axioms PaperBounds.hexagonal_volume
#print axioms PaperBounds.integrand_Z
#print axioms PaperBounds.family_ratio
