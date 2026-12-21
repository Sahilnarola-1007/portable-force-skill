# test_potential

Tests for the reward's progress potential `potential()` and the per-step reward formulas in
`portable_force_skill.envs.insertion`: `progress_reward`, `peak_penalty`, `jam_force_penalty`,
`jam_torque_penalty`, `is_sim_glitch`, `terminal_reward`, `tilt_deg_from_rot6` and
`tilt_penalty`. They use hand-picked values and need no body, so they also run in CI.

The potential, in metres, TRUE frame:

Φ = −( √(x² + y²) / 0.01 + (seat − depth) / 0.10 )

with `PHI_LATERAL_M` = 0.01 m and `PHI_DEPTH_M` = 0.10 m. The progress reward is
5 · (Φ_now − Φ_prev), with the real Φ on every step, including the step that ends the
episode.

The potential cases use a seat depth of 10.4 mm.

## 1. `test_seated_on_axis_is_zero`

**Goal.** On the socket axis at the seat depth, Φ is exactly 0.

## 2. `test_one_mm_sideways`

**Goal.** 1 mm from the axis at the seat depth gives Φ = −0.1, both along x and along the
diagonal, so the lateral term uses the distance from the axis, not each coordinate.

## 3. `test_ten_mm_above_seat`

**Goal.** On the axis, 10 mm short of the seat gives Φ = −0.1: 1 mm sideways weighs as much as
10 mm of depth.

## 4. `test_terms_add`

**Goal.** The lateral and depth terms add. 1 mm sideways and 10 mm short gives −0.2; a single
combined length would give about −0.141. A general pose (2.3 mm, −4.1 mm, 35 mm above the face)
matches the formula written out.

## 5. `test_progress_standing_still_is_zero`

**Goal.** A policy that does not move earns nothing from the progress term.

**Why.** Reward v0 used 5 · (0.99 · Φ_now − Φ_prev). With Φ < 0 that paid +0.05 · |Φ| on every
step for standing still. A 1M-step run learned to hover and collect it.

**Expected.** Φ_prev = Φ_now = −1.34 gives exactly 0.

## 6. `test_progress_one_mm_closer`

**Goal.** Moving the tip 1 mm closer to the socket axis, at the same depth, pays
5 · 0.1 = +0.5.

## 7. `test_progress_sums_to_end_minus_start`

**Goal.** Over several steps the progress terms add up to 5 · (Φ_end − Φ_start), whatever path
the tip takes in between. Three steps through four hand-placed tips are used.

## 8. `test_progress_last_step_uses_real_phi`

**Goal.** On the step that ends an episode, a tip that did not move earns 0.

**Why.** Reward v0 set Φ_now = 0 on that step, which paid back +5 · |Φ| on every abort. The case
uses a tip 25 mm off the axis (Φ < −2), and also shows the +5 · |Φ| that v0 would have paid.

**Expected.** `progress_reward(Φ, Φ)` = 0.

## 9. `test_peak_values`

**Goal.** The peak term is free up to 25 N and then −2 · ((f_n − 25) / 20)².

**Expected.** f_n 20 N → 0, 25 N → 0, 45 N → −2.0, 50 N → −3.125.

## 10. `test_peak_takes_largest_finite`

**Goal.** The peak term uses the step's largest finite f_n, and skips NaN cycles.

**Expected.**
- [3, 45, 10] N → −2.0.
- [NaN, 45, NaN] → −2.0.
- All NaN, or no cycles at all → 0.

## 11. `test_jam_force_values`

**Goal.** The sideways-force cost of one cycle is free up to 15 N and then
−2 · ((‖Fx, Fy‖ − 15) / 20)².

**Expected.** 8 N → 0, 15 N → 0, 30 N → −1.125.

## 12. `test_jam_force_mean_over_cycles`

**Goal.** The jam force term is the mean of the per-cycle costs over the step's cycles.
Non-finite cycles are left out of the mean.

**Expected.**
- [30, 0] N → −0.5625.
- [30, NaN] → −1.125.
- All NaN → 0.

## 13. `test_jam_torque_values`

**Goal.** The tilting-torque cost has the same shape as the force cost: free up to 1.5 N·m, then
−2 · ((‖τx, τy‖ − 1.5) / 2)².

**Expected.** 0.8 N·m → 0, 2.5 N·m → −0.5, 3.5 N·m → −2.0.

## 14. `test_peak_capped`

**Goal.** f_n above `PEAK_CAP_N` (50 N) costs the same as 50 N.

**Why.** The peak term grows with the square of f_n. A reading above 50 N already trips the
overload abort, which ends the episode with −50, so the term stops growing there.

**Expected.** 255 N → −3.125, 50 N → −3.125, [NaN, 255] N → −3.125 (the NaN is skipped, the
large reading is capped).

## 15. `test_jam_force_capped`

**Goal.** A sideways force above `JAM_CAP_N` (30 N) costs the same as 30 N, and the capped cycle
still counts once in the mean.

**Why.** 30 N is the lateral abort limit; above it the abort already ends the episode with −50.

**Expected.** 7685.7 N → −1.125, [0, 7685.7] N → −0.5625, 30 N → −1.125.

## 16. `test_jam_torque_capped`

**Goal.** A tilting torque above `JAM_CAP_NM` (3.5 N·m) costs the same as 3.5 N·m.

**Why.** There is no torque abort to match, so the cap is set where the term reaches −2.0 per
cycle.

**Expected.** 476.3 N·m → −2.0, [0, 476.3] N·m → −1.0.

## 17. `test_episode_635_abort_step`

**Goal.** Regression test for episode 635 of training run 2026-12-15_035511, cut down to two
cycles: one quiet cycle and the bad simulator reading.

**Why.** On that step the simulator reported 7,686 N sideways on one cycle. The squared jam force
term alone gave about −147,000, and the three force terms together about −203,460, on a single
step; that one value spoiled the critic for the rest of the run.

**Expected.** f_n [0, 34.7] N, ‖Fx, Fy‖ [0, 7685.7] N, ‖τx, τy‖ [0, 476.3] N·m give peak ≈ −0.470
(34.7 N is below the cap, so unchanged), jam force −0.5625 and jam torque −1.0; their sum is above
−2.1. The test prints the three terms and their sum.

## 18. `test_sim_glitch_threshold`

**Goal.** `is_sim_glitch` flags a step when any finite |F| (size of the TOOL-frame force) or f_n of
its cycles is above `SIM_GLITCH_N` (1000 N) in size, and skips non-finite values.

**Why.** In training run 2026-12-15_035511 the largest real impact in 2,820 episodes was 278 N
(episode 802). Episode 635 read 8,480 N |F| on one 1 ms cycle: the contact solver broke down, the
policy did not cause it. Such a step ends the episode as `sim_glitch` without the −50 abort. NaN
readings belong to the `nan` abort, not to this check.

**Expected.**
- |F| [278] N (episode 802) → False.
- |F| [999.9] N → False; [1000.1] N → True.
- |F| [0, 8479.5] N (episode 635: one quiet cycle, then the bad reading) → True.
- f_n [−1500] N → True: the size counts, not the sign.
- |F| [NaN, 50] N → False.

## 19. `test_terminal_reward`

**Goal.** The one-off reward on the step that ends an episode depends on the termination reason
alone.

**Why.** A simulator glitch (episode 635) must end the episode without charging the policy the
abort penalty; every real abort still costs −50.

**Expected.** `success` → +100; `None` (no termination, or a time-out) → 0; `sim_glitch` → 0;
`overload`, `off_axis`, `nan` → −50.

## 20. `test_tilt_deg_from_rot6` (one case per rotation)

**Goal.** `tilt_deg_from_rot6(c0, c1)` gives the angle between the tool's z axis and GIVEN +z, from
columns 0 and 1 of R_given_tool (observation elements [21:24] and [24:27]). The tool's z axis is
c0 × c1; the tilt is the arc cosine of its GIVEN-z component.

**Why.** The tilt cost and the tilt abort read the tilt from the observation the body builds, so
the angle must come out right for the column layout the body uses, and turning about GIVEN z must
not count.

**Expected.**
- Upright, ([1, 0, 0], [0, 1, 0]) → 0°.
- 10° about x, ([1, 0, 0], [0, cos 10°, sin 10°]) → 10°.
- 90° about x, ([1, 0, 0], [0, 0, 1]) → 90°.
- 10° about y, ([cos 10°, 0, −sin 10°], [0, 1, 0]) → 10°.
- 30° about z (yaw only), ([cos 30°, sin 30°, 0], [−sin 30°, cos 30°, 0]) → 0°: yaw is not tilt.

All to 1e-9°.

## 21. `test_tilt_deg_nan`

**Goal.** A NaN entry in either column gives a NaN tilt, so the env can tell a missing reading
from an upright tool.

## 22. `test_tilt_penalty_air` (one case per tilt)

**Goal.** Before the plug first touches the socket, the tilt term is free up to 5° and then
−0.05 · ((tilt − 5) / 5)², reaching −0.05 at the 10° abort level and staying there above it.

**Why.** Start tilt (up to 2° per axis) plus the told-orientation error (up to 3° per axis) can
leave the tool a few degrees off GIVEN +z before the policy does anything; that much costs
nothing. Above it, tilting in the air has no use.

**Expected.** 0° → 0, 5° → 0, 7.5° → −0.0125, 10° → −0.05, 20° → −0.05, NaN → 0.

## 23. `test_tilt_penalty_touched` (one case per tilt)

**Goal.** After the first touch the limits widen: free up to 20°, then
−0.05 · ((tilt − 20) / 10)², reaching −0.05 at the 30° abort level and staying there above it.

**Why.** Once in contact, the policy may lean a prong into its slot as a person would. 30° still
stops the plug from lying on the face, which training run 2026-12-15_035511 ended in 647 times
(60–115°).

**Expected.** 15° → 0, 20° → 0, 25° → −0.0125, 30° → −0.05, 40° → −0.05.

## 24. `test_terminal_reward_tilt`

**Goal.** A `tilt` abort costs −50, like every other abort.

**Expected.** `terminal_reward('tilt')` = −50.

## Does not prove

- That the env wires these formulas into its reward correctly. The formulas have body-free
  tests here. The env wiring (no `force` term, the progress total over a real episode that ends
  in an abort) is covered by `test_reward_v1_terms_and_summary` in test_insertion_env.md.
- Behaviour past the seat. The depth term is linear, so depth beyond the seat keeps raising Φ
  above 0; no case checks that region.
- That the free levels (25 N, 15 N, 1.5 N·m) and the caps (50 N, 30 N, 3.5 N·m) are the right
  values; these tests only check that the code applies them.
- That `PEAK_CAP_N` and `JAM_CAP_N` still equal the adapter's abort limits; nothing checks the
  two against each other.
- What the real episode 635 step looked like cycle by cycle; the regression case keeps only the
  quiet cycle and the bad reading.
- That the env wires `is_sim_glitch` into `step()` correctly (the per-cycle |F| list, the
  override of a body abort or a success, `terminated` set). No body test covers it, since a
  solver glitch cannot be produced on demand.
- That 1000 N is the right limit; it only sits well above the largest real impact seen (278 N)
  and well below the glitch reading (8,480 N).
- That the env picks the right tilt regime (the `touched` latch), reads the tilt from the right
  observation elements, or orders the `tilt` abort correctly against the others. The air case is
  covered by `test_rotation_in_air_aborts_tilt` in test_insertion_env.md; the touched regime and
  the 30° abort have no body test.
- That 5°/10° and 20°/30° and `W_TILT` = 0.05 are the right values; these tests only check that
  the code applies them.
