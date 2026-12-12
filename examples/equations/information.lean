import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

noncomputable section
namespace SolverGen
open Real

-- All logs are natural. Rows of a joint law are indexed by the first variable.
def entropy {n : ℕ} (p : Fin n → ℝ) : ℝ := -∑ i, p i * log (p i)

theorem entropy_chain {m n : ℕ} (p : Fin m → Fin n → ℝ)
    (hp : ∀ i j, 0 ≤ p i j) :
    (∑ i, entropy (p i)) = entropy (fun i => ∑ j, p i j) -
      ∑ i, ∑ j, p i j * log (p i j / ∑ k, p i k) := by
  unfold entropy
  rw [← Finset.sum_neg_distrib, ← Finset.sum_sub_distrib]
  apply Finset.sum_congr rfl
  intro i _
  rw [Finset.sum_mul, ← Finset.sum_neg_distrib, ← Finset.sum_neg_distrib,
      ← Finset.sum_sub_distrib]
  apply Finset.sum_congr rfl
  intro j _
  by_cases h : p i j = 0
  · simp [h]
  have hrow : 0 < ∑ k, p i k :=
    lt_of_lt_of_le ((hp i j).lt_of_ne (Ne.symm h))
      (Finset.single_le_sum (f := p i) (fun k _ => hp i k) (Finset.mem_univ j))
  rw [log_div h hrow.ne']
  ring

def kl {n : ℕ} (p q : Fin n → ℝ) : ℝ := ∑ i, p i * log (p i / q i)

lemma log_term (p q : ℝ) (hp : 0 < p) (hq : 0 < q) :
    p - q ≤ p * log (p / q) := by
  have h := mul_le_mul_of_nonneg_left (one_sub_inv_le_log_of_pos (div_pos hp hq)) hp.le
  rwa [inv_div, mul_sub, mul_one, mul_div_cancel₀ _ hp.ne'] at h

theorem kl_nonneg {n : ℕ} (p q : Fin n → ℝ)
    (hp : ∀ i, 0 < p i) (hq : ∀ i, 0 < q i)
    (sp : ∑ i, p i = 1) (sq : ∑ i, q i = 1) : 0 ≤ kl p q := by
  have h := Finset.sum_le_sum (s := Finset.univ) (fun i _ => log_term _ _ (hp i) (hq i))
  rwa [Finset.sum_sub_distrib, sp, sq, sub_self] at h

lemma log_sum {n : ℕ} [NeZero n] (p q : Fin n → ℝ)
    (hp : ∀ i, 0 < p i) (hq : ∀ i, 0 < q i) :
    (∑ i, p i) * log ((∑ i, p i) / ∑ i, q i) ≤ kl p q := by
  have sp := Finset.sum_pos (s := Finset.univ) (fun i _ => hp i) Finset.univ_nonempty
  have sq := Finset.sum_pos (s := Finset.univ) (fun i _ => hq i) Finset.univ_nonempty
  let c := (∑ i, p i) / ∑ i, q i
  have hc : 0 < c := div_pos sp sq
  have H (i) : p i - c * q i ≤ p i * log (p i / q i) - p i * log c := by
    have h := log_term _ _ (hp i) (mul_pos hc (hq i))
    rw [log_div (hp i).ne' (mul_pos hc (hq i)).ne', log_mul hc.ne' (hq i).ne'] at h
    rw [log_div (hp i).ne' (hq i).ne']
    linarith
  have h := Finset.sum_le_sum (s := Finset.univ) (fun i _ => H i)
  rw [Finset.sum_sub_distrib, ← Finset.mul_sum, show c * (∑ i, q i) = ∑ i, p i from
        div_mul_cancel₀ _ sq.ne', sub_self, Finset.sum_sub_distrib, ← Finset.sum_mul] at h
  exact sub_nonneg.mp h

def through {m n : ℕ} (p : Fin m → ℝ) (w : Fin m → Fin n → ℝ) (j : Fin n) : ℝ :=
  ∑ i, p i * w i j

-- Applying the same channel to both laws contracts relative entropy.
theorem kl_contraction {m n : ℕ} [NeZero m] (p q : Fin m → ℝ) (w : Fin m → Fin n → ℝ)
    (hp : ∀ i, 0 < p i) (hq : ∀ i, 0 < q i)
    (hw : ∀ i j, 0 < w i j) (sw : ∀ i, ∑ j, w i j = 1) :
    kl (through p w) (through q w) ≤ kl p q := by
  have h (j : Fin n) := log_sum (fun i => p i * w i j) (fun i => q i * w i j)
    (fun i => mul_pos (hp i) (hw i j)) (fun i => mul_pos (hq i) (hw i j))
  refine le_trans (Finset.sum_le_sum (s := Finset.univ) (fun j _ => h j)) ?_
  unfold kl
  rw [Finset.sum_comm]
  apply Finset.sum_le_sum
  intro i _
  simp_rw [mul_div_mul_right _ _ (hw i _).ne']
  rw [← Finset.sum_mul, ← Finset.mul_sum, sw, mul_one]

-- a is P(X), p is P(Y|X), w is P(Z|Y). Average conditional KL to the marginal.
theorem data_processing {l m n : ℕ} [NeZero l] [NeZero m]
    (a : Fin l → ℝ) (p : Fin l → Fin m → ℝ) (w : Fin m → Fin n → ℝ)
    (ha : ∀ i, 0 < a i) (hp : ∀ i j, 0 < p i j) (hw : ∀ i j, 0 < w i j)
    (sw : ∀ i, ∑ j, w i j = 1) :
    (∑ i, a i * kl (through (p i) w) (through (through a p) w)) ≤
      ∑ i, a i * kl (p i) (through a p) := by
  have hq (j : Fin m) : 0 < through a p j :=
    Finset.sum_pos (fun i _ => mul_pos (ha i) (hp i j)) Finset.univ_nonempty
  exact Finset.sum_le_sum (fun i _ =>
    mul_le_mul_of_nonneg_left (kl_contraction _ _ w (hp i) hq hw sw) (ha i).le)

end SolverGen
