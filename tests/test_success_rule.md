# test_success_rule

Tests for `portable_force_skill.envs.insertion.seat_condition`, the success rule for one control
cycle. They place the tip by hand in the TRUE socket frame and need no body, so they also run in
CI.

The rule: a cycle counts toward success only when all three hold together:

- TRUE depth ≥ seat − 1 mm (`SEAT_TOL_M`),
- TRUE lateral distance √(x² + y²) of `tool_tip` from the socket axis ≤ 2 mm
  (`SUCCESS_LATERAL_M`),
- f_n ≥ 2 N (`SUCCESS_FN_MIN_N`), signed, positive = pressing, along GIVEN +z.

The lateral distance compares two face centres: `tool_tip` lies at x = y = 0 of the plug frame,
and the socket origin is the centre of the socket face, not the centre of its hole pattern (the
nema3 ground pin sits at y = 10–13 mm). Every hole is cut at its prong's (x, y), so the two
centres line up exactly when any plug type is seated.

All cases use a seat depth of 10.4 mm, and a depth of seat + 0.4 mm wherever the depth
condition should pass.

## 1. `test_hack_pose_is_not_success`

**Goal.** The pose a trained policy used to collect the success reward without inserting is
rejected.

**Case.** x = 120.9 mm, y = −39.4 mm, depth past the seat, f_n = 0 N. This is the end pose of a
deterministic replay of an earlier policy: the tip went beside the socket block and below the
face plane, with no contact. Depth alone passes; the rule must not.

## 2. `test_deep_and_centred_without_force_is_not_success`

**Goal.** Depth and alignment alone are not enough; the plug must press on the socket.

**Case.** On the axis, depth past the seat, f_n = 1.9 N.

## 3. `test_deep_and_pressing_off_axis_is_not_success`

**Goal.** Depth and force alone are not enough; the plug must be over the socket axis.

**Case.** 2.5 mm from the axis along the diagonal, depth past the seat, f_n = 5 N. On the
diagonal, x and y are each about 1.77 mm, inside 2 mm on their own, so a rule that checked the
two coordinates separately would wrongly pass.

## 4. `test_seated_pose_is_success`

**Goal.** Control case: with all three conditions met the rule passes, so tests 1–3 fail for the
reason each was built for. Also checked exactly at each limit (lateral 2 mm, depth seat − 1 mm,
f_n 2 N), which pass.

## 5. `test_nan_force_is_not_success`

**Goal.** A non-finite force reading never counts as pressing.

## Does not prove

- The 0.2 s hold (200 consecutive cycles) or the reset of the count when one cycle fails: the
  scripted seating test in test_insertion_env.md covers the full rule under physics.
- That a real seat produces f_n ≥ 2 N: also covered there, for every plug type.
