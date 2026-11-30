import Mathlib

/-!
# Formal checks for the general count of near-coincidences (Theorem 1)

Covered: the Jacobian of the parametrisation T = R_θ U (U symmetric) is tr U; the fourth power of the
conversion factor cancels the density of the invariant measure; the assembly of the constant
15/(π ζ(3)).
Not covered (cited results): Schmidt's equidistribution of primitive sublattices in Gr(2,4) and its
constant c(2,4) = 15/(2 ζ(3)).
-/

namespace GeneralCount

/-- The Jacobian: the linear map (dθ, du₁₁, du₁₂, du₂₂) ↦ J U dθ + dU (J the rotation by 90°),
written in the four entries of T, has determinant u₁₁ + u₂₂ = tr U. -/
theorem jacobian (u₁₁ u₁₂ u₂₂ : ℝ) :
    !![-u₁₂, 1, 0, 0;
       -u₂₂, 0, 1, 0;
        u₁₁, 0, 1, 0;
        u₁₂, 0, 0, 1].det = u₁₁ + u₂₂ := by
  simp [Matrix.det_succ_row_zero, Fin.sum_univ_succ, Fin.succAbove, Matrix.submatrix]

/-- The cancellation: with φ = √det(I + TᵀT) (covolume per unit area in the first layer) and density
det(I + TᵀT)⁻² of the invariant measure, φ⁴ · det⁻² = 1 for every positive value of the determinant. -/
theorem cancellation (d : ℝ) (hd : 0 < d) : (Real.sqrt d) ^ 4 * (d ^ 2)⁻¹ = 1 := by
  have h : (Real.sqrt d) ^ 4 = d ^ 2 := by
    rw [show (4 : ℕ) = 2 * 2 by norm_num, pow_mul, Real.sq_sqrt hd.le]
  rw [h]
  exact mul_inv_cancel₀ (pow_ne_zero 2 hd.ne')

/-- Assembly of the constant: c(2,4) · 4π / Z with c(2,4) = 15/(2ζ) and Z = 2π² gives 15/(π ζ). -/
theorem constant (ζ : ℝ) (hζ : ζ ≠ 0) :
    (15 / (2 * ζ)) * (4 * Real.pi) / (2 * Real.pi ^ 2) = 15 / (Real.pi * ζ) := by
  have hπ : Real.pi ≠ 0 := Real.pi_ne_zero
  field_simp
  ring

/-- The volume in the coordinates T: ∫₀^{2π} dθ ∫_S (2 + tr E) dE = 4π·vol(S) when ∫_S tr E = 0
(S symmetric under E ↦ −E). The algebraic part. -/
theorem volume (volS intTr : ℝ) (h : intTr = 0) :
    2 * Real.pi * (2 * volS + intTr) = 4 * Real.pi * volS := by
  rw [h]; ring

/-- General form, without the symmetry S = −S: c(2,4)·2π/Z = 15/(2π ζ). -/
theorem constant_general (ζ : ℝ) (hζ : ζ ≠ 0) :
    (15 / (2 * ζ)) * (2 * Real.pi) / (2 * Real.pi ^ 2) = 15 / (2 * Real.pi * ζ) := by
  have hπ : Real.pi ≠ 0 := Real.pi_ne_zero
  field_simp

/-- Tolerance on the principal strains: 15/(π ζ) · (4π/3) = 20/ζ. -/
theorem constant_spectral (ζ : ℝ) (hζ : ζ ≠ 0) :
    15 / (Real.pi * ζ) * (4 * Real.pi / 3) = 20 / ζ := by
  have hπ : Real.pi ≠ 0 := Real.pi_ne_zero
  field_simp
  ring

/-- Reduction of the normalisation Z: with T = [[p+r, −q+s], [q+s, p−r]],
det(I + TᵀT) = (1+u+v)² − 4uv, where u = p²+q², v = r²+s². -/
theorem reduction_Z (p q r s : ℝ) :
    (1 + (!![p + r, -q + s; q + s, p - r]).transpose * !![p + r, -q + s; q + s, p - r]).det
      = (1 + (p^2 + q^2) + (r^2 + s^2))^2 - 4 * (p^2 + q^2) * (r^2 + s^2) := by
  simp [Matrix.det_fin_two, Matrix.mul_apply, Fin.sum_univ_two]
  ring

/-- Form used for the inner integral: (1+u+v)² − 4uv = (v+1−u)² + 4u. -/
theorem inner_form (u v : ℝ) : (1 + u + v)^2 - 4 * u * v = (v + 1 - u)^2 + 4 * u := by ring

/-- Jacobian of the change of coordinates (p, q, r, s) ↦ T: its absolute value is 4. -/
theorem jacobian_Z :
    !![(1:ℝ), 0, 1, 0;
       0, -1, 0, 1;
       0, 1, 0, 1;
       1, 0, -1, 0].det = -4 := by
  simp [Matrix.det_succ_row_zero, Fin.sum_univ_succ, Fin.succAbove, Matrix.submatrix]
  norm_num

/-- Jacobian of (m, a) ↦ (E₁₁, E₂₂) = (m + a, m − a): its absolute value is 2. -/
theorem jacobian_ball : !![(1:ℝ), 1; 1, -1].det = -2 := by
  simp [Matrix.det_fin_two]; norm_num

/-- Spectral ball, radial part: ∫₀^ε 2 · 2(ε − r) · 2πr dr = 4π ε³ / 3. -/
theorem spectral_volume_radial (ε : ℝ) :
    ∫ r in (0:ℝ)..ε, 8 * Real.pi * (ε * r - r ^ 2) = 4 * Real.pi * ε ^ 3 / 3 := by
  rw [intervalIntegral.integral_const_mul, intervalIntegral.integral_sub,
    intervalIntegral.integral_const_mul, integral_id, integral_pow]
  · ring
  · exact (continuous_const.mul continuous_id).intervalIntegrable _ _
  · exact (continuous_pow 2).intervalIntegrable _ _

/-- Stabilisers: if T commutes with a rotation with nonzero sine (order ≥ 3), then T is a
similarity [[a, b], [−b, a]], i.e. the strain is isotropic. -/
theorem stabiliser (a b c d co si : ℝ) (hs : si ≠ 0)
    (h : !![a, b; c, d] * !![co, -si; si, co] = !![co, -si; si, co] * !![a, b; c, d]) :
    d = a ∧ c = -b := by
  have h11 := congrFun (congrFun h 0) 0
  have h12 := congrFun (congrFun h 0) 1
  simp [Matrix.mul_apply, Fin.sum_univ_two] at h11 h12
  have e1 : si * (c + b) = 0 := by linear_combination h11
  have e2 : si * (d - a) = 0 := by linear_combination h12
  rcases mul_eq_zero.mp e1 with h1 | h1
  · exact absurd h1 hs
  rcases mul_eq_zero.mp e2 with h2 | h2
  · exact absurd h2 hs
  constructor <;> linarith

end GeneralCount

#print axioms GeneralCount.constant_general
#print axioms GeneralCount.constant_spectral
#print axioms GeneralCount.reduction_Z
#print axioms GeneralCount.inner_form
#print axioms GeneralCount.jacobian_Z
#print axioms GeneralCount.jacobian_ball
#print axioms GeneralCount.spectral_volume_radial
#print axioms GeneralCount.stabiliser
#print axioms GeneralCount.jacobian
#print axioms GeneralCount.cancellation
#print axioms GeneralCount.constant
#print axioms GeneralCount.volume
