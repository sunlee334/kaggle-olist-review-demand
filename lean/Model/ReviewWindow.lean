/-!
Source read at 4a411fa. This checks review-row selection in study.py:142-162
(features) for the dense Monday panel built by make_panel at study.py:101-139
and the delays passed by run at study.py:256-257. Week 0 is 2017-01-02.
Within each category there is one row per week, including empty weeks.
A positive group shift moves each observation forward, and the trailing
rolling window includes the current shifted row. Assume the panel contains
finite counts and no extra missing entries. The topic features in
study.py:157-160 reuse the same shifted rows. Membership tracks an observation
by answer week, without assumptions about when it became visible online.

## Approximations

- exact `features` study.py:144-145: the caller supplies an integer delay, with
  invalid delays and rows outside the output both represented by none.
- exact `features` study.py:150-151: for an ordered category the inclusive endpoints
  follow from shifting by 1 + delay before taking four trailing positions.
- exact `features` study.py:162: discard the first five weeks for both delays.
- over `features` study.py:13-14: Lean Int also admits hypothetical weeks past
  index 85 or before 0. Results for those rows are outside the observed panel.
-/

namespace ReviewWindow

/-- study.py:142-162. Inclusive source positions for each retained target row. -/
def features (t d : Int) : Option (Int × Int) :=
  if (d = 0 ∨ d = 1) ∧ t ≥ 5 then
    let shift := 1 + d
    some (t - (4 - 1) - shift, t - shift)
  else none

/-- Position s contributes iff its age after the reporting delay is 1 to 4. -/
def Exact (t d s : Int) (bounds : Option (Int × Int)) : Prop :=
  match bounds with
  | none => ¬ ((d = 0 ∨ d = 1) ∧ t ≥ 5)
  | some (lo, hi) =>
    (d = 0 ∨ d = 1) ∧ t ≥ 5 ∧
    lo = t - d - 4 ∧ hi = t - d - 1 ∧ 0 ≤ lo ∧ lo ≤ hi ∧ hi < t ∧
    (lo ≤ s ∧ s ≤ hi ↔ 1 ≤ t - s - d ∧ t - s - d ≤ 4)

instance (t d s : Int) (bounds : Option (Int × Int)) : Decidable (Exact t d s bounds) := by
  cases bounds <;> simp only [Exact] <;> infer_instance

theorem window_exact (t d s : Int) : Exact t d s (features t d) := by
  unfold features
  split <;> simp only [Exact] <;> omega

abbrev Input := Int × Int × Int

def boundary : List Input :=
  ([-1, 0, 1, 2] : List Int).flatMap fun d =>
    ((List.range 11).map Int.ofNat ++ [85]).flatMap fun t =>
      ((List.range 11).map Int.ofNat ++ [80, 81, 84, 85]).map fun s => (t, d, s)

def badInputs : List Input :=
  boundary.filter fun (t,d,s) => !decide (Exact t d s (features t d))

#eval badInputs
#guard badInputs.isEmpty
#guard boundary.any fun (t,d,_) => t == 5 && d == 1 && features t d == some (0,3)
#guard boundary.any fun (t,d,_) => t == 85 && d == 0 && features t d == some (81,84)

def vectors : List Input :=
  [(0,0,0), (4,0,0), (4,1,0), (5,-1,1), (5,2,1),
   (5,0,0), (5,0,1), (5,0,4), (5,0,5), (5,0,6),
   (5,1,0), (5,1,3), (5,1,4), (6,1,0), (6,1,1),
   (85,0,81), (85,0,84), (85,0,85), (85,1,80), (85,1,84)]

/-- Deterministic draws over all 86 actual weeks and both run() delays. -/
def generated : List Input := Id.run do
  let mut seed : Nat := 20261230
  let mut result : List Input := []
  for _ in [:256] do
    seed := (48271 * seed) % 2147483647
    result := (Int.ofNat (seed % 86), Int.ofNat ((seed / 86) % 2),
      Int.ofNat ((seed / 172) % 86)) :: result
  return result.reverse

def printVectors (inputs : List Input) : IO Unit := do
  for (t,d,s) in inputs do
    let seen := match features t d with
      | none => -1
      | some (lo,hi) => if lo ≤ s ∧ s ≤ hi then 1 else 0
    IO.println s!"{t},{d},{s},{seen}"

#eval do
  IO.println s!"VECTORS {vectors.length} hand-picked, {generated.length} generated"
  printVectors vectors

end ReviewWindow
