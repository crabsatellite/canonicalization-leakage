import Mathlib.Tactic

/- Local identities and the three exchange inequalities for comparison scores. -/
namespace RankChecks
set_option maxHeartbeats 1800000

noncomputable def point (a b : ℝ) : ℤ := if a < b then -1 else if b < a then 1 else 0

theorem sign_swap (a b : ℝ) : point a b = -point b a := by
  unfold point
  split_ifs <;> first | omega | linarith

theorem strongest (a b x y : ℝ) (h : b < a) (hy : y ≤ b) :
    point a y + point x b ≤ point a b + point x y := by
  unfold point
  split_ifs <;> first | omega | linarith

theorem weakest (a b x y : ℝ) (h : b < a) (hx : a ≤ x) :
    point a y + point x b ≤ point a b + point x y := by
  unfold point
  split_ifs <;> first | omega | linarith

theorem sacrifice (a b x y : ℝ) (hx : a ≤ x) (hx' : x ≤ b)
    (hy : a ≤ y) (hy' : y ≤ b) :
    point a y + point x b ≤ point a b + point x y := by
  unfold point
  split_ifs <;> first | omega | linarith

theorem tie_count (t : ℝ) :
    t^3-t = 3*t*(t-1) + t*(t-1)*(t-2) := by ring

theorem tie_pairs (t n : ℝ) (hl : 1 ≤ t) (hu : t ≤ n) :
    t^3-t ≤ (n+1)*t*(t-1) := by
  have z := mul_nonneg (mul_nonneg (sub_nonneg.mpr hu) (show 0 ≤ t by linarith))
    (sub_nonneg.mpr hl)
  linarith

theorem tie_error (r s : ℝ) (hr : |r| ≤ 1) (hs : 0 ≤ s) (hs' : s ≤ 1) :
    |r-r*s| ≤ 1-s^2 := by
  rw [show r - r * s = r * (1-s) by ring, abs_mul, abs_of_nonneg (sub_nonneg.mpr hs')]
  have z := mul_le_mul_of_nonneg_right hr (sub_nonneg.mpr hs')
  nlinarith [mul_nonneg hs (sub_nonneg.mpr hs')]

theorem overlap (p q t : ℝ) (a : t ≤ p) (b : t ≤ q) :
    t ≤ min p q := le_min a b

end RankChecks

#print axioms RankChecks.sign_swap
#print axioms RankChecks.strongest
#print axioms RankChecks.weakest
#print axioms RankChecks.sacrifice
#print axioms RankChecks.tie_count
#print axioms RankChecks.tie_pairs
#print axioms RankChecks.tie_error
#print axioms RankChecks.overlap
