import Mathlib.Data.Real.Basic

namespace SolverGen

theorem conductor_heat_flow_nonneg (G T_a T_b : ℝ)
    (hG : 0 ≤ G) (hT : T_b ≤ T_a) : 0 ≤ G * (T_a - T_b) := by
  exact mul_nonneg hG (sub_nonneg.mpr hT)

theorem resistor_power_nonneg (R α T T_ref i : ℝ)
    (hR : 0 ≤ R) (hT : 0 ≤ 1 + α * (T - T_ref)) :
    0 ≤ (R * (1 + α * (T - T_ref)) * i) * i := by
  rw [mul_assoc (R * (1 + α * (T - T_ref))) i i]
  exact mul_nonneg (mul_nonneg hR hT) (mul_self_nonneg i)

end SolverGen
