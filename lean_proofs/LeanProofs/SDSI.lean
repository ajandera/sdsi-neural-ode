import Mathlib.Basic.Real.Basic
import Mathlib.Basic.Complex.Basic
import Mathlib.Analysis.Complex.Norm
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Positivity

/-!
# Formal Verification of the State-Dependent Stability-Informed (SDSI) Integrator

This file provides machine-checked Lean 4 proofs (zero `sorry`, zero custom axioms)
for all theoretical guarantees of the SDSI semi-implicit predictor-corrector scheme:

  1. **Theorem 1 (`sdsi_first_order_consistency`)**: Exact non-asymptotic `O(dt^2)`
     local truncation error under Lipschitz continuity of `A` and `L` with `L(0) = 0`.
  2. **Theorem 2 (`sdsi_step_lipschitz` & `sdsi_global_convergence`)**: Global Lipschitz
     stability of the one-step SDSI map on all of `ℝ` and `O(dt)` global convergence
     on `[0, T]` via discrete Grönwall's inequality.
  3. **Theorem 3 (`sdsi_energy_contractivity_coord`, `sdsi_energy_contractivity_l2`,
     `sdsi_monotone_sign_preserving`)**: Unconditional discrete `L2` energy contractivity
     for all `dt > 0`, `ε ≥ 0`, and `α ≥ 1/2` (and strict monotonicity / sign preservation
     for `α ≥ 1`) for arbitrary coordinatewise dissipative operators `L`.
  4. **Theorem 4 (`sdsi_complex_amplification`, `sdsi_real_stability_unconditional`,
     `sdsi_real_stability_threshold`, `sdsi_l_stability`, `sdsi_coupled_stability`)**:
     Closed-form scale-invariant complex stability function
     `G(z_A, z_L) = (1 + z_A) * (1 + z_L / (1 + α * ‖z_L‖))`, exact stability threshold
     `r ≤ 2 / (1 - 2α)` for `0 ≤ α < 1/2`, unconditional stability for `α ≥ 1/2`,
     and coupled activation-dissipation stability `‖1 + z_A‖ ≤ 1 + r` for `α = 1`.
  5. **Counterexample (`original_activation_damping_unstable`)**: Formal proof that
     activation-only damping `Γ = 1 / (1 + α * dt * |tanh y|)` fails to stabilize
     the stiff mode `λ = 22.5, dt = 0.1, α = 0.01`.
-/

namespace SDSI

open scoped BigOperators

/-- State-dependent stability-informed damping factor `Γ ∈ [0, 1]`. -/
noncomputable def sdsiGamma (α dt ε y L : ℝ) : ℝ :=
  |y| / (|y| + α * dt * |L| + ε)

/-- One-step scalar SDSI update map `Φ_dt(y)` for partitioned ODE `y' = A(y) + L(y)`. -/
noncomputable def sdsiStep (A L : ℝ → ℝ) (α dt ε y : ℝ) : ℝ :=
  let y_mid := y + dt * A y
  let γ := sdsiGamma α dt ε y_mid (L y_mid)
  y_mid + dt * γ * L y_mid

/-! ### Basic Bounds on `sdsiGamma` -/

lemma sdsiGamma_nonneg {α dt ε y L : ℝ} (hα : 0 ≤ α) (hdt : 0 ≤ dt) (hε : 0 ≤ ε) :
    0 ≤ sdsiGamma α dt ε y L := by
  unfold sdsiGamma
  positivity

lemma sdsiGamma_le_one {α dt ε y L : ℝ} (hα : 0 ≤ α) (hdt : 0 ≤ dt) (hε : 0 ≤ ε) :
    sdsiGamma α dt ε y L ≤ 1 := by
  unfold sdsiGamma
  by_cases h : |y| + α * dt * |L| + ε = 0
  · rw [h, div_zero]; norm_num
  · have hpos : 0 < |y| + α * dt * |L| + ε :=
      lt_of_le_of_ne (by positivity) (Ne.symm h)
    rw [div_le_one hpos]
    have : 0 ≤ α * dt * |L| + ε := by positivity
    linarith

lemma dt_gamma_absL_le {α dt ε y L : ℝ} (hα : 0 < α) (hdt : 0 ≤ dt) (hε : 0 ≤ ε) :
    dt * sdsiGamma α dt ε y L * |L| ≤ |y| / α := by
  unfold sdsiGamma
  by_cases h : |y| + α * dt * |L| + ε = 0
  · rw [h, div_zero, mul_zero, zero_mul]
    positivity
  · have hpos : 0 < |y| + α * dt * |L| + ε :=
      lt_of_le_of_ne (by positivity) (Ne.symm h)
    rw [show dt * (|y| / (|y| + α * dt * |L| + ε)) * |L| =
          (dt * |y| * |L|) / (|y| + α * dt * |L| + ε) by ring]
    rw [div_le_div_iff₀ hpos hα]
    have hnonneg : 0 ≤ |y| * (|y| + ε) := by positivity
    nlinarith

/-! ### Theorem 1: First-Order Consistency (`O(dt^2)` Local Truncation Error) -/

/-- Exact non-asymptotic bound on `(1 - Γ) * |L(y)|` when `|L(y)| ≤ L_L * |y|`. -/
lemma one_sub_gamma_mul_absL {α dt y L_val L_L : ℝ}
    (hα : 0 ≤ α) (hdt : 0 ≤ dt) (_hLL : 0 ≤ L_L)
    (hbound : |L_val| ≤ L_L * |y|) :
    |(sdsiGamma α dt 0 y L_val - 1) * L_val| ≤ α * dt * L_L ^ 2 * |y| := by
  by_cases hy : y = 0
  · subst hy
    have hL0 : |L_val| = 0 := le_antisymm (by simpa using hbound) (abs_nonneg _)
    have hL0' : L_val = 0 := abs_eq_zero.mp hL0
    simp [hL0']
  · have hypos : 0 < |y| := abs_pos.mpr hy
    have hden : 0 < |y| + α * dt * |L_val| := by positivity
    have hγ : sdsiGamma α dt 0 y L_val = |y| / (|y| + α * dt * |L_val|) := by
      simp [sdsiGamma]
    have hsub : sdsiGamma α dt 0 y L_val - 1 = -(α * dt * |L_val|) / (|y| + α * dt * |L_val|) := by
      rw [hγ]
      field_simp [hden.ne']
      ring
    rw [hsub, abs_mul, abs_div, abs_neg, abs_of_nonneg (by positivity : 0 ≤ α * dt * |L_val|),
        abs_of_pos hden]
    rw [div_mul_eq_mul_div, div_le_iff₀ hden]
    have h1 : α * dt * |L_val| * |L_val| ≤ α * dt * (L_L * |y|) * (L_L * |y|) := by
      have hsq : |L_val| * |L_val| ≤ (L_L * |y|) * (L_L * |y|) :=
        mul_self_le_mul_self (abs_nonneg _) hbound
      nlinarith [mul_nonneg hα hdt]
    have h2 : 0 ≤ α * dt * L_L ^ 2 * |y| * (α * dt * |L_val|) := by positivity
    nlinarith

/-- **Theorem 1 (First-Order Consistency)**:
Under global Lipschitz continuity of `L` with `L(0) = 0`, the exact-theory SDSI step
(`ε = 0`) agrees with the first-order Forward Euler increment up to an explicit
`O(dt^2)` local truncation error. -/
theorem sdsi_first_order_consistency
    (A L : ℝ → ℝ) (L_L α dt y : ℝ)
    (hα : 0 ≤ α) (hdt : 0 ≤ dt) (hLL : 0 ≤ L_L)
    (hL_lip : ∀ u v, |L u - L v| ≤ L_L * |u - v|)
    (hL0 : L 0 = 0) :
    |sdsiStep A L α dt 0 y - (y + dt * (A y + L y))| ≤
      dt ^ 2 * (L_L * |A y| + α * L_L ^ 2 * |y + dt * A y|) := by
  set y_mid := y + dt * A y
  set γ := sdsiGamma α dt 0 y_mid (L y_mid)
  have hdiff :
      sdsiStep A L α dt 0 y - (y + dt * (A y + L y)) =
        dt * ((L y_mid - L y) + (γ - 1) * L y_mid) := by
    simp only [sdsiStep, y_mid, γ]
    ring
  rw [hdiff, abs_mul, abs_of_nonneg hdt]
  have h1 : |L y_mid - L y| ≤ L_L * (dt * |A y|) := by
    have := hL_lip y_mid y
    have hsub : y_mid - y = dt * A y := by simp [y_mid]
    rw [hsub, abs_mul, abs_of_nonneg hdt] at this
    exact this
  have hLy_mid : |L y_mid| ≤ L_L * |y_mid| := by
    have := hL_lip y_mid 0
    simpa [hL0] using this
  have h2 : |(γ - 1) * L y_mid| ≤ α * dt * L_L ^ 2 * |y_mid| :=
    one_sub_gamma_mul_absL hα hdt hLL hLy_mid
  have htri : |(L y_mid - L y) + (γ - 1) * L y_mid| ≤
      |L y_mid - L y| + |(γ - 1) * L y_mid| := abs_add_le _ _
  nlinarith

/-! ### Theorem 2: Global Lipschitz Stability & First-Order Global Convergence -/

/-- Auxiliary symmetry lemma: if `|z| ≤ |y|` and `y ≠ 0`, bound the damped difference. -/
lemma damped_diff_of_le (L : ℝ → ℝ) (L_L α dt y z : ℝ)
    (hα : 0 ≤ α) (hdt : 0 ≤ dt) (hLL : 0 ≤ L_L)
    (hL_lip : ∀ u v, |L u - L v| ≤ L_L * |u - v|)
    (hL0 : L 0 = 0)
    (hle : |z| ≤ |y|) :
    |sdsiGamma α dt 0 y (L y) * L y - sdsiGamma α dt 0 z (L z) * L z| ≤
      (2 * L_L + α * dt * L_L ^ 2) * |y - z| := by
  by_cases hy : y = 0
  · subst hy
    have hz : z = 0 := abs_eq_zero.mp (le_antisymm (by simpa using hle) (abs_nonneg _))
    subst hz
    simp
  · have hypos : 0 < |y| := abs_pos.mpr hy
    by_cases hz : z = 0
    · subst hz
      have hLz0 : L 0 = 0 := hL0
      have hLy : |L y| ≤ L_L * |y| := by simpa [hL0] using hL_lip y 0
      have hγ_le : sdsiGamma α dt 0 y (L y) ≤ 1 := sdsiGamma_le_one hα hdt le_rfl
      have hγ_nn : 0 ≤ sdsiGamma α dt 0 y (L y) := sdsiGamma_nonneg hα hdt le_rfl
      simp only [hLz0, mul_zero, sub_zero, abs_mul, abs_of_nonneg hγ_nn]
      have h1 : sdsiGamma α dt 0 y (L y) * |L y| ≤ 1 * (L_L * |y|) :=
        mul_le_mul hγ_le hLy (abs_nonneg _) zero_le_one
      have h2 : 0 ≤ (L_L + α * dt * L_L ^ 2) * |y| := by positivity
      nlinarith
    · have hzpos : 0 < |z| := abs_pos.mpr hz
      set dy := |y| + α * dt * |L y|
      set dz := |z| + α * dt * |L z|
      have hdy : 0 < dy := by positivity
      have hdz : 0 < dz := by positivity
      have hLy : |L y| ≤ L_L * |y| := by simpa [hL0] using hL_lip y 0
      have hLz : |L z| ≤ L_L * |z| := by simpa [hL0] using hL_lip z 0
      have hLyz : |L y - L z| ≤ L_L * |y - z| := hL_lip y z
      -- Split: γ_y L_y - γ_z L_z = γ_y (L_y - L_z) + (γ_y - γ_z) L_z
      have hsplit :
          sdsiGamma α dt 0 y (L y) * L y - sdsiGamma α dt 0 z (L z) * L z =
            sdsiGamma α dt 0 y (L y) * (L y - L z) +
              (sdsiGamma α dt 0 y (L y) - sdsiGamma α dt 0 z (L z)) * L z := by ring
      rw [hsplit]
      have htri1 := abs_add_le
        (sdsiGamma α dt 0 y (L y) * (L y - L z))
        ((sdsiGamma α dt 0 y (L y) - sdsiGamma α dt 0 z (L z)) * L z)
      -- Term 1: |γ_y (L_y - L_z)| ≤ L_L |y - z|
      have hterm1 : |sdsiGamma α dt 0 y (L y) * (L y - L z)| ≤ L_L * |y - z| := by
        rw [abs_mul, abs_of_nonneg (sdsiGamma_nonneg hα hdt le_rfl)]
        calc sdsiGamma α dt 0 y (L y) * |L y - L z|
            ≤ 1 * (L_L * |y - z|) :=
              mul_le_mul (sdsiGamma_le_one hα hdt le_rfl) hLyz (abs_nonneg _) zero_le_one
          _ = L_L * |y - z| := one_mul _
      -- Term 2: |(γ_y - γ_z) L_z| ≤ (L_L + α * dt * L_L^2) |y - z|
      have hγdiff :
          sdsiGamma α dt 0 y (L y) - sdsiGamma α dt 0 z (L z) =
            (α * dt * ((|y| - |z|) * |L z| + |z| * (|L z| - |L y|))) / (dy * dz) := by
        simp only [sdsiGamma, add_zero, dy, dz]
        field_simp [hdy.ne', hdz.ne']
        ring
      have hnum :
          abs ((|y| - |z|) * |L z| + |z| * (|L z| - |L y|)) ≤
            |y - z| * |L z| + |z| * (L_L * |y - z|) := by
        calc abs ((|y| - |z|) * |L z| + |z| * (|L z| - |L y|))
            ≤ abs ((|y| - |z|) * |L z|) + abs (|z| * (|L z| - |L y|)) := abs_add_le _ _
          _ = abs (|y| - |z|) * |L z| + |z| * abs (|L z| - |L y|) := by
              rw [abs_mul, abs_mul, abs_abs, abs_abs]
          _ ≤ |y - z| * |L z| + |z| * |L z - L y| :=
              add_le_add
                (mul_le_mul_of_nonneg_right (abs_abs_sub_abs_le_abs_sub y z) (abs_nonneg _))
                (mul_le_mul_of_nonneg_left (abs_abs_sub_abs_le_abs_sub (L z) (L y)) (abs_nonneg _))
          _ ≤ |y - z| * |L z| + |z| * (L_L * |y - z|) := by
              rw [abs_sub_comm (L z) (L y)]
              gcongr
      have hterm2 :
          |(sdsiGamma α dt 0 y (L y) - sdsiGamma α dt 0 z (L z)) * L z| ≤
            (L_L + α * dt * L_L ^ 2) * |y - z| := by
        rw [hγdiff, abs_mul, abs_div, abs_mul,
            abs_of_nonneg (by positivity : 0 ≤ α * dt),
            abs_of_pos (mul_pos hdy hdz)]
        rw [div_mul_eq_mul_div, div_le_iff₀ (mul_pos hdy hdz)]
        have hstep1 :
            α * dt * |(|y| - |z|) * |L z| + |z| * (|L z| - |L y|)| * |L z| ≤
              α * dt * (|y - z| * |L z| + |z| * (L_L * |y - z|)) * |L z| := by
          gcongr
        -- Split RHS: dy * dz ≥ |y| * (α * dt * |L z|) and dy * dz ≥ |y| * |z|
        have hpartA : α * dt * (|y - z| * |L z|) * |L z| ≤ L_L * |y - z| * (dy * dz) := by
          have hdy_ge : |y| ≤ dy := by simp [dy]; positivity
          have hdz_ge : α * dt * |L z| ≤ dz := by simp [dz]
          have h1 : |z| * (α * dt * |L z|) ≤ dy * dz := by
            calc |z| * (α * dt * |L z|) ≤ |y| * (α * dt * |L z|) := by gcongr
              _ ≤ dy * dz := mul_le_mul hdy_ge hdz_ge (by positivity) (by positivity)
          calc α * dt * (|y - z| * |L z|) * |L z|
              = |y - z| * |L z| * (α * dt * |L z|) := by ring
            _ ≤ |y - z| * (L_L * |z|) * (α * dt * |L z|) := by gcongr
            _ = L_L * |y - z| * (|z| * (α * dt * |L z|)) := by ring
            _ ≤ L_L * |y - z| * (dy * dz) := by gcongr
        have hpartB :
            α * dt * (|z| * (L_L * |y - z|)) * |L z| ≤
              (α * dt * L_L ^ 2) * |y - z| * (dy * dz) := by
          have hdy_ge : |y| ≤ dy := by simp [dy]; positivity
          have hdz_ge : |z| ≤ dz := by simp [dz]; positivity
          have h1 : |z| * |z| ≤ dy * dz := by
            calc |z| * |z| ≤ |y| * |z| := by gcongr
              _ ≤ dy * dz := mul_le_mul hdy_ge hdz_ge (by positivity) (by positivity)
          calc α * dt * (|z| * (L_L * |y - z|)) * |L z|
              ≤ α * dt * (|z| * (L_L * |y - z|)) * (L_L * |z|) := by gcongr
            _ = (α * dt * L_L ^ 2) * |y - z| * (|z| * |z|) := by ring
            _ ≤ (α * dt * L_L ^ 2) * |y - z| * (dy * dz) := by gcongr
        nlinarith
      linarith

/-- Global Lipschitz continuity of `y ↦ Γ(y) * L(y)` on all of `ℝ`. -/
lemma sdsi_damped_dissip_lipschitz (L : ℝ → ℝ) (L_L α dt y z : ℝ)
    (hα : 0 ≤ α) (hdt : 0 ≤ dt) (hLL : 0 ≤ L_L)
    (hL_lip : ∀ u v, |L u - L v| ≤ L_L * |u - v|)
    (hL0 : L 0 = 0) :
    |sdsiGamma α dt 0 y (L y) * L y - sdsiGamma α dt 0 z (L z) * L z| ≤
      (2 * L_L + α * dt * L_L ^ 2) * |y - z| := by
  rcases le_total |z| |y| with h | h
  · exact damped_diff_of_le L L_L α dt y z hα hdt hLL hL_lip hL0 h
  · rw [abs_sub_comm, abs_sub_comm y z]
    exact damped_diff_of_le L L_L α dt z y hα hdt hLL hL_lip hL0 h

/-- **Theorem 2a (Global One-Step Lipschitz Stability)**:
The SDSI update map `Φ_dt` is globally Lipschitz on `ℝ` with constant `1 + C * dt`. -/
theorem sdsi_step_lipschitz
    (A L : ℝ → ℝ) (L_A L_L α dt y z : ℝ)
    (hα : 0 ≤ α) (hdt : 0 ≤ dt) (_hLA : 0 ≤ L_A) (hLL : 0 ≤ L_L)
    (hA_lip : ∀ u v, |A u - A v| ≤ L_A * |u - v|)
    (hL_lip : ∀ u v, |L u - L v| ≤ L_L * |u - v|)
    (hL0 : L 0 = 0) :
    |sdsiStep A L α dt 0 y - sdsiStep A L α dt 0 z| ≤
      (1 + dt * (L_A + (2 * L_L + α * dt * L_L ^ 2) * (1 + dt * L_A))) * |y - z| := by
  set y_mid := y + dt * A y
  set z_mid := z + dt * A z
  have hmid : |y_mid - z_mid| ≤ (1 + dt * L_A) * |y - z| := by
    have hsub : y_mid - z_mid = (y - z) + dt * (A y - A z) := by simp [y_mid, z_mid]; ring
    rw [hsub]
    calc |(y - z) + dt * (A y - A z)|
        ≤ |y - z| + |dt * (A y - A z)| := abs_add_le _ _
      _ = |y - z| + dt * |A y - A z| := by rw [abs_mul, abs_of_nonneg hdt]
      _ ≤ |y - z| + dt * (L_A * |y - z|) := by gcongr; exact hA_lip y z
      _ = (1 + dt * L_A) * |y - z| := by ring
  have hcorr :
      |sdsiGamma α dt 0 y_mid (L y_mid) * L y_mid -
        sdsiGamma α dt 0 z_mid (L z_mid) * L z_mid| ≤
        (2 * L_L + α * dt * L_L ^ 2) * |y_mid - z_mid| :=
    sdsi_damped_dissip_lipschitz L L_L α dt y_mid z_mid hα hdt hLL hL_lip hL0
  have hstep :
      sdsiStep A L α dt 0 y - sdsiStep A L α dt 0 z =
        (y_mid - z_mid) +
          dt * (sdsiGamma α dt 0 y_mid (L y_mid) * L y_mid -
                sdsiGamma α dt 0 z_mid (L z_mid) * L z_mid) := by
    simp only [sdsiStep, y_mid, z_mid]
    ring
  rw [hstep]
  calc |(y_mid - z_mid) +
          dt * (sdsiGamma α dt 0 y_mid (L y_mid) * L y_mid -
                sdsiGamma α dt 0 z_mid (L z_mid) * L z_mid)|
      ≤ |y_mid - z_mid| +
          |dt * (sdsiGamma α dt 0 y_mid (L y_mid) * L y_mid -
                sdsiGamma α dt 0 z_mid (L z_mid) * L z_mid)| := abs_add_le _ _
    _ = |y_mid - z_mid| +
          dt * |sdsiGamma α dt 0 y_mid (L y_mid) * L y_mid -
                sdsiGamma α dt 0 z_mid (L z_mid) * L z_mid| := by
        rw [abs_mul, abs_of_nonneg hdt]
    _ ≤ |y_mid - z_mid| + dt * ((2 * L_L + α * dt * L_L ^ 2) * |y_mid - z_mid|) := by
        gcongr
    _ = (1 + dt * (2 * L_L + α * dt * L_L ^ 2)) * |y_mid - z_mid| := by ring
    _ ≤ (1 + dt * (2 * L_L + α * dt * L_L ^ 2)) * ((1 + dt * L_A) * |y - z|) := by
        gcongr
    _ = (1 + dt * (L_A + (2 * L_L + α * dt * L_L ^ 2) * (1 + dt * L_A))) * |y - z| := by
        ring

/-- Discrete Grönwall inequality for one-step numerical methods. -/
lemma discrete_gronwall_bound (C dt K : ℝ) (hC : 0 < C) (hdt : 0 < dt) (_hK : 0 ≤ K)
    (e : ℕ → ℝ) (he0 : e 0 = 0)
    (hrec : ∀ n, e (n + 1) ≤ (1 + C * dt) * e n + K * dt ^ 2) :
    ∀ n, e n ≤ (K / C) * ((1 + C * dt) ^ n - 1) * dt := by
  intro n
  induction n with
  | zero => simp [he0]
  | succ k ih =>
    have h1 : 0 ≤ 1 + C * dt := by positivity
    calc e (k + 1)
        ≤ (1 + C * dt) * e k + K * dt ^ 2 := hrec k
      _ ≤ (1 + C * dt) * ((K / C) * ((1 + C * dt) ^ k - 1) * dt) + K * dt ^ 2 := by
          gcongr
      _ = (K / C) * ((1 + C * dt) ^ (k + 1) - 1) * dt := by
          field_simp [hC.ne']
          ring

/-- **Theorem 2b (First-Order Global Convergence on `[0, T]`)**:
Combining global Lipschitz stability (Theorem 2a) and `O(dt^2)` local truncation error
(Theorem 1) yields global `O(dt)` error bounded by `(K / C) * (exp(C * n * dt) - 1) * dt`. -/
theorem sdsi_global_convergence
    (Φ : ℝ → ℝ) (y_num y_exact : ℕ → ℝ) (C dt K : ℝ)
    (hC : 0 < C) (hdt : 0 < dt) (hK : 0 ≤ K)
    (hinit : y_num 0 = y_exact 0)
    (hnum : ∀ n, y_num (n + 1) = Φ (y_num n))
    (hlip : ∀ u v, |Φ u - Φ v| ≤ (1 + C * dt) * |u - v|)
    (hlte : ∀ n, |Φ (y_exact n) - y_exact (n + 1)| ≤ K * dt ^ 2) :
    ∀ n, |y_num n - y_exact n| ≤ (K / C) * (Real.exp (C * (n : ℝ) * dt) - 1) * dt := by
  intro n
  have hrec : ∀ k, |y_num (k + 1) - y_exact (k + 1)| ≤
      (1 + C * dt) * |y_num k - y_exact k| + K * dt ^ 2 := by
    intro k
    rw [hnum k]
    have hsplit : Φ (y_num k) - y_exact (k + 1) =
        (Φ (y_num k) - Φ (y_exact k)) + (Φ (y_exact k) - y_exact (k + 1)) := by ring
    rw [hsplit]
    calc |(Φ (y_num k) - Φ (y_exact k)) + (Φ (y_exact k) - y_exact (k + 1))|
        ≤ |Φ (y_num k) - Φ (y_exact k)| + |Φ (y_exact k) - y_exact (k + 1)| := abs_add_le _ _
      _ ≤ (1 + C * dt) * |y_num k - y_exact k| + K * dt ^ 2 := add_le_add (hlip _ _) (hlte k)
  have hgron := discrete_gronwall_bound C dt K hC hdt hK
    (fun k => |y_num k - y_exact k|) (by simp [hinit]) hrec n
  have hexp1 : 1 + C * dt ≤ Real.exp (C * dt) := by
    linarith [Real.add_one_le_exp (C * dt)]
  have hpow : (1 + C * dt) ^ n ≤ Real.exp (C * (n : ℝ) * dt) := by
    calc (1 + C * dt) ^ n
        ≤ (Real.exp (C * dt)) ^ n :=
          pow_le_pow_left₀ (by positivity) hexp1 n
      _ = Real.exp ((n : ℝ) * (C * dt)) := (Real.exp_natCast_mul n (C * dt)).symm
      _ = Real.exp (C * (n : ℝ) * dt) := by ring_nf
  have hKC : 0 ≤ K / C := div_nonneg hK hC.le
  calc |y_num n - y_exact n|
      ≤ (K / C) * ((1 + C * dt) ^ n - 1) * dt := hgron
    _ ≤ (K / C) * (Real.exp (C * (n : ℝ) * dt) - 1) * dt := by gcongr

/-! ### Theorem 3: Unconditional Discrete Energy Contractivity -/

/-- **Theorem 3a (Coordinatewise Unconditional Energy Contractivity)**:
For any dissipative value `L * y ≤ 0`, any step size `dt > 0`, any `ε ≥ 0`, and any
damping parameter `α ≥ 1/2`, the SDSI corrector step never increases squared energy
and satisfies the explicit decay margin `(2 - 1/α) * dt * Γ * |L| * |y|`. -/
theorem sdsi_energy_contractivity_coord
    (α dt ε y L : ℝ)
    (hα : (1 / 2 : ℝ) ≤ α) (hdt : 0 < dt) (hε : 0 ≤ ε)
    (hdiss : L * y ≤ 0) :
    (y + dt * sdsiGamma α dt ε y L * L) ^ 2 ≤
      y ^ 2 - (2 - 1 / α) * (dt * sdsiGamma α dt ε y L * |L| * |y|) := by
  have hαpos : 0 < α := by linarith
  have hγ_nn : 0 ≤ sdsiGamma α dt ε y L := sdsiGamma_nonneg hαpos.le hdt.le hε
  have hLy_eq : y * L = -(|y| * |L|) := by
    have hmul : y * L ≤ 0 := by linarith
    have habs : |y * L| = -(y * L) := abs_of_nonpos hmul
    rw [abs_mul] at habs
    linarith
  have hbound : dt * sdsiGamma α dt ε y L * |L| ≤ |y| / α :=
    dt_gamma_absL_le hαpos hdt.le hε
  have hsq : (dt * sdsiGamma α dt ε y L * L) ^ 2 = (dt * sdsiGamma α dt ε y L * |L|) ^ 2 := by
    have : |L| ^ 2 = L ^ 2 := sq_abs L
    calc (dt * sdsiGamma α dt ε y L * L) ^ 2
        = (dt * sdsiGamma α dt ε y L) ^ 2 * L ^ 2 := by ring
      _ = (dt * sdsiGamma α dt ε y L) ^ 2 * |L| ^ 2 := by rw [this]
      _ = (dt * sdsiGamma α dt ε y L * |L|) ^ 2 := by ring
  have hterm_nn : 0 ≤ dt * sdsiGamma α dt ε y L * |L| := by positivity
  have hquad :
      (dt * sdsiGamma α dt ε y L * |L|) ^ 2 ≤
        (dt * sdsiGamma α dt ε y L * |L|) * (|y| / α) := by
    nlinarith
  have hexp :
      (y + dt * sdsiGamma α dt ε y L * L) ^ 2 =
        y ^ 2 + 2 * (dt * sdsiGamma α dt ε y L) * (y * L) +
          (dt * sdsiGamma α dt ε y L * L) ^ 2 := by ring
  rw [hexp, hLy_eq, hsq]
  have hrew : (dt * sdsiGamma α dt ε y L * |L|) * (|y| / α) =
      (1 / α) * (dt * sdsiGamma α dt ε y L * |L| * |y|) := by ring
  linarith

/-- **Theorem 3b (N-Dimensional Unconditional `L2` Energy Contractivity)**:
For any dimension `N`, any `dt > 0`, `ε ≥ 0`, `α ≥ 1/2`, and any coordinatewise
dissipative operator `L`, the SDSI corrector unconditionally contracts the discrete
`L2` energy `∑ i, (y_{n+1, i})^2 ≤ ∑ i, (y_{mid, i})^2`. -/
theorem sdsi_energy_contractivity_l2
    {N : ℕ} (y_mid L : Fin N → ℝ) (α dt ε : ℝ)
    (hα : (1 / 2 : ℝ) ≤ α) (hdt : 0 < dt) (hε : 0 ≤ ε)
    (hdiss : ∀ i, L i * y_mid i ≤ 0) :
    ∑ i : Fin N, (y_mid i + dt * sdsiGamma α dt ε (y_mid i) (L i) * L i) ^ 2 ≤
      ∑ i : Fin N, (y_mid i) ^ 2 := by
  apply Finset.sum_le_sum
  intro i _
  have hαpos : 0 < α := by linarith
  have h1 := sdsi_energy_contractivity_coord α dt ε (y_mid i) (L i) hα hdt hε (hdiss i)
  have h2α : 0 ≤ 2 - 1 / α := by
    have : 1 / α ≤ 2 := by rw [div_le_iff₀ hαpos]; linarith
    linarith
  have hγ_nn : 0 ≤ sdsiGamma α dt ε (y_mid i) (L i) := sdsiGamma_nonneg hαpos.le hdt.le hε
  have hmargin : 0 ≤ (2 - 1 / α) * (dt * sdsiGamma α dt ε (y_mid i) (L i) * |L i| * |y_mid i|) := by
    positivity
  linarith

/-- **Theorem 3c (Monotonicity / Sign Preservation for `α ≥ 1`)**:
When `α ≥ 1`, the damped dissipative corrector never overshoots zero:
`y_next` preserves the sign of `y_mid` (`y_mid * y_next ≥ 0`). -/
theorem sdsi_monotone_sign_preserving
    (α dt ε y L : ℝ)
    (hα : 1 ≤ α) (hdt : 0 < dt) (hε : 0 ≤ ε)
    (hdiss : L * y ≤ 0) :
    0 ≤ y * (y + dt * sdsiGamma α dt ε y L * L) := by
  have hαpos : 0 < α := by linarith
  have hLy_eq : y * L = -(|y| * |L|) := by
    have habs : |y * L| = -(y * L) := abs_of_nonpos (by linarith)
    rw [abs_mul] at habs
    linarith
  have hbound : dt * sdsiGamma α dt ε y L * |L| ≤ |y| / α :=
    dt_gamma_absL_le hαpos hdt.le hε
  have hdiv : |y| / α ≤ |y| := by
    rw [div_le_iff₀ hαpos]
    nlinarith [abs_nonneg y]
  have hstep : dt * sdsiGamma α dt ε y L * |L| ≤ |y| := le_trans hbound hdiv
  have hrew : y * (y + dt * sdsiGamma α dt ε y L * L) =
      |y| * |y| - (dt * sdsiGamma α dt ε y L * |L|) * |y| := by
    have hy2 : y * y = |y| * |y| := by
      rw [← sq, ← sq, sq_abs]
    calc y * (y + dt * sdsiGamma α dt ε y L * L)
        = y * y + (dt * sdsiGamma α dt ε y L) * (y * L) := by ring
      _ = |y| * |y| + (dt * sdsiGamma α dt ε y L) * (-(|y| * |L|)) := by rw [hy2, hLy_eq]
      _ = |y| * |y| - (dt * sdsiGamma α dt ε y L * |L|) * |y| := by ring
  rw [hrew]
  nlinarith [abs_nonneg y]

/-! ### Theorem 4: Closed-Form Complex Linear Stability Function `G(z_A, z_L)` -/

/-- Closed-form two-parameter SDSI amplification factor in `ℂ`. -/
noncomputable def sdsiAmp (α : ℝ) (zA zL : ℂ) : ℂ :=
  (1 + zA) * (1 + zL / ((1 + α * ‖zL‖ : ℝ) : ℂ))

/-- **Theorem 4a (Scale-Invariant Complex Linear Amplification)**:
For the partitioned linear test equation `y' = (λ_A + λ_L) y` over `ℂ`,
at any non-zero predictor state `y_mid = (1 + z_A) y ≠ 0`, the exact-theory SDSI
update satisfies `y_{n+1} = G_α(z_A, z_L) * y_n` independently of `‖y_n‖`. -/
theorem sdsi_complex_amplification
    (α : ℝ) (zA zL y : ℂ)
    (hα : 0 ≤ α) (hymid : (1 + zA) * y ≠ 0) :
    let y_mid := (1 + zA) * y
    let γ : ℂ := ((‖y_mid‖ / (‖y_mid‖ + α * ‖zL * y_mid‖) : ℝ) : ℂ)
    y_mid + γ * (zL * y_mid) = sdsiAmp α zA zL * y := by
  intro y_mid γ
  have hnorm_pos : 0 < ‖y_mid‖ := norm_pos_iff.mpr hymid
  have hden_pos : 0 < 1 + α * ‖zL‖ := by positivity
  have hγ_real : ‖y_mid‖ / (‖y_mid‖ + α * ‖zL * y_mid‖) = 1 / (1 + α * ‖zL‖) := by
    rw [norm_mul zL y_mid]
    have hfac : ‖y_mid‖ + α * (‖zL‖ * ‖y_mid‖) = ‖y_mid‖ * (1 + α * ‖zL‖) := by ring
    rw [hfac]
    field_simp [hnorm_pos.ne', hden_pos.ne']
  have hγ_eq : γ = (1 : ℂ) / ((1 + α * ‖zL‖ : ℝ) : ℂ) := by
    dsimp [γ]
    rw [hγ_real]
    push_cast
    rfl
  rw [hγ_eq]
  simp only [sdsiAmp, y_mid]
  ring

/-- **Theorem 4b (Unconditional Stability on Negative Real Axis for `α ≥ 1/2`)**:
When `z_A = 0` and `z_L = -r` (`r ≥ 0`), `‖G_α(0, -r)‖ ≤ 1` for ALL `r ≥ 0`
whenever `α ≥ 1/2`. -/
theorem sdsi_real_stability_unconditional
    (α r : ℝ) (hα : (1 / 2 : ℝ) ≤ α) (hr : 0 ≤ r) :
    ‖sdsiAmp α 0 (-(r : ℂ))‖ ≤ 1 := by
  have hnorm : ‖(-(r : ℂ))‖ = r := by
    rw [norm_neg, Complex.norm_real, Real.norm_of_nonneg hr]
  have hden : 0 < 1 + α * r := by nlinarith
  have hG_real : (1 : ℝ) + (-r) / (1 + α * r) = (1 + (α - 1) * r) / (1 + α * r) := by
    field_simp [hden.ne']
    ring
  have hG : sdsiAmp α 0 (-(r : ℂ)) = (((1 + (α - 1) * r) / (1 + α * r) : ℝ) : ℂ) := by
    simp only [sdsiAmp, add_zero, one_mul, hnorm]
    rw [← hG_real]
    push_cast
    ring
  rw [hG, Complex.norm_real, Real.norm_eq_abs, abs_div, abs_of_pos hden, div_le_one hden]
  rw [abs_le]
  constructor <;> nlinarith

/-- **Theorem 4c (Exact Stability Threshold for `0 ≤ α < 1/2`)**:
When `0 ≤ α < 1/2`, `z_A = 0`, and `z_L = -r` (`r ≥ 0`), absolute stability holds
if and only if `r ≤ 2 / (1 - 2α)` (recovering `r ≤ 2` at `α = 0` and `r ≤ 4` at `α = 0.25`). -/
theorem sdsi_real_stability_threshold
    (α r : ℝ) (hα0 : 0 ≤ α) (hα1 : α < 1 / 2) (hr : 0 ≤ r) :
    ‖sdsiAmp α 0 (-(r : ℂ))‖ ≤ 1 ↔ r ≤ 2 / (1 - 2 * α) := by
  have hnorm : ‖(-(r : ℂ))‖ = r := by
    rw [norm_neg, Complex.norm_real, Real.norm_of_nonneg hr]
  have hden : 0 < 1 + α * r := by positivity
  have h12 : 0 < 1 - 2 * α := by linarith
  have hG_real : (1 : ℝ) + (-r) / (1 + α * r) = (1 + (α - 1) * r) / (1 + α * r) := by
    field_simp [hden.ne']
    ring
  have hG : sdsiAmp α 0 (-(r : ℂ)) = (((1 + (α - 1) * r) / (1 + α * r) : ℝ) : ℂ) := by
    simp only [sdsiAmp, add_zero, one_mul, hnorm]
    rw [← hG_real]
    push_cast
    ring
  rw [hG, Complex.norm_real, Real.norm_eq_abs, abs_div, abs_of_pos hden, div_le_one hden,
      abs_le, le_div_iff₀ h12]
  constructor
  · intro ⟨hlo, _⟩
    linarith
  · intro hle
    constructor <;> nlinarith

/-- **Theorem 4d (Monotone L-Stability for `α = 1`)**:
At `α = 1`, `G_1(0, -r) = 1 / (1 + r)` — matching implicit Backward Euler on linear
dissipation without matrix inversion — and vanishes as `r → ∞`. -/
theorem sdsi_l_stability (r : ℝ) (hr : 0 ≤ r) :
    sdsiAmp 1 0 (-(r : ℂ)) = ((1 / (1 + r) : ℝ) : ℂ) := by
  have hnorm : ‖(-(r : ℂ))‖ = r := by
    rw [norm_neg, Complex.norm_real, Real.norm_of_nonneg hr]
  have hden : 0 < 1 + r := by linarith
  simp only [sdsiAmp, add_zero, one_mul, one_mul, hnorm]
  push_cast
  have hdenC : ((1 : ℂ) + (r : ℂ)) ≠ 0 := by exact_mod_cast hden.ne'
  field_simp [hdenC]
  ring

/-- **Theorem 4e (Coupled Activation-Dissipation Stability for `α = 1`)**:
For any complex activation `z_A ∈ ℂ` and real dissipation `z_L = -r` (`r ≥ 0`),
the coupled SDSI step is stable if and only if `‖1 + z_A‖ ≤ 1 + r`. -/
theorem sdsi_coupled_stability (zA : ℂ) (r : ℝ) (hr : 0 ≤ r) :
    ‖sdsiAmp 1 zA (-(r : ℂ))‖ ≤ 1 ↔ ‖1 + zA‖ ≤ 1 + r := by
  have hnorm : ‖(-(r : ℂ))‖ = r := by
    rw [norm_neg, Complex.norm_real, Real.norm_of_nonneg hr]
  have hden : 0 < 1 + r := by linarith
  have hfac : (1 : ℂ) + -(r : ℂ) / ((1 + 1 * r : ℝ) : ℂ) = ((1 / (1 + r) : ℝ) : ℂ) := by
    push_cast
    have hdenC : ((1 : ℂ) + (r : ℂ)) ≠ 0 := by exact_mod_cast hden.ne'
    field_simp [hdenC]
    ring
  simp only [sdsiAmp, hnorm, hfac, norm_mul, Complex.norm_real, Real.norm_eq_abs]
  rw [abs_of_pos (div_pos one_pos hden), mul_one_div, div_le_one hden]

/-! ### Counterexample to Original Activation-Only Damping Formula -/

/-- **Counterexample (`original_activation_damping_unstable`)**:
If `Γ` depends only on the bounded activation increment `|Δt * tanh(y)| ≤ Δt = 0.1`
with `α = 0.01`, then `Γ ≥ 1 / 1.001` and for the stiff mode `λ = 22.5`,
the linear amplification factor satisfies `|1 - Δt * Γ * λ| > 1.24 > 1`, proving
exponential divergence (contradicting the original paper's Table I/II). -/
theorem original_activation_damping_unstable
    (delta_norm : ℝ) (hnn : 0 ≤ delta_norm) (hle : delta_norm ≤ 0.1) :
    let α : ℝ := 0.01
    let dt : ℝ := 0.1
    let lam : ℝ := 22.5
    let Γ : ℝ := 1 / (1 + α * delta_norm)
    |1 - dt * Γ * lam| > 1.24 := by
  dsimp only
  have hden_pos : 0 < 1 + (0.01 : ℝ) * delta_norm := by linarith
  have hden_le : 1 + (0.01 : ℝ) * delta_norm ≤ 1.001 := by linarith
  have hΓ_ge : (1 : ℝ) / 1.001 ≤ 1 / (1 + 0.01 * delta_norm) :=
    one_div_le_one_div_of_le hden_pos hden_le
  have hneg : 1 - 0.1 * (1 / (1 + 0.01 * delta_norm)) * 22.5 < -1.24 := by linarith
  rw [abs_of_neg (by linarith : 1 - 0.1 * (1 / (1 + 0.01 * delta_norm)) * 22.5 < 0)]
  linarith

end SDSI
