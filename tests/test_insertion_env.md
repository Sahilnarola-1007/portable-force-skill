# test_insertion_env

Tests for `portable_force_skill.envs.insertion.InsertionEnv`, the gymnasium environment for plug
insertion, on the `kinova_gen3_7dof` body: the real `ControlCycle`, `GravityCompensator` and
`PhaseDetector` under MuJoCo. They need the kinova-adapter workspace (see README.md) and are
skipped when that body cannot be imported.

## 1. `test_observation_shape_dtype_finite` (one case per plug type)

**Goal.** The observation keeps its contract shape, dtype and finiteness under arbitrary
actions, for every plug type.

**How.** Reset with a fixed seed and the plug type forced, then 50 steps of random actions in
[−1, 1]^6. An episode that ends (random angular commands often trip the GAP abort) is reset with
the next seed. Every observation, including each reset's, must have the observation space's
shape, dtype `float32`, and only finite values; every reward must be finite.

**Does not prove.** That the values mean anything; only that the contract's form holds.

## 2. `test_scripted_policy_seats` (one case per plug type)

**Goal.** With no error anywhere, the chain can seat each plug type well inside the episode
limit, so the success path of the env is reachable.

**Setup.** Nominal plug dimensions, clearance 1.5 mm, start 35 mm above the face with no x/y
offset, yaw or tilt, GIVEN frame = TRUE frame, believed tool offset = true, reflex kp
0.0003 m/s per N.

**Policy.** f_des 14 N until the OBSERVED depth (observation element `POS` z, index 20, the believed tip's
GIVEN z) reaches seat − 3 mm, then 5 N for the rest of the episode. All motion channels 0.

**Pass.** The episode terminates with reason `success` within 30 s. Success needs three
conditions together on every cycle of a 0.2 s hold: TRUE depth ≥ seat − 1 mm, TRUE lateral
distance of the tip from the socket axis ≤ 2 mm, and f_n ≥ 2 N (pressing). The episode
summary's final lateral distance must be ≤ 2 mm and its final f_n ≥ 2 N. The episode reaches
contact, so the summary's `mean_fn_contact_N` (mean f_n over the cycles in CONTACT or later)
must be a finite number. The scripted controller never commands a rotation, so the summary's
`max_tilt_deg` (largest angle between the tool's z axis and GIVEN +z, reset included) must be
below 6°, and `touched` must be True, since the plug reaches the socket; the tilt cost and the
tilt abort must not get in the way of a plain straight-down seat. The printed lines
(`pytest -s`) give the seat time, peak |F|, peak f_n, final lateral distance, final f_n, highest
phase, mean f_n in contact, the per-term reward totals, and the largest and final tilt.

**Does not prove.** Anything about contact handling on the way in: at 1.5 mm clearance and an
aligned start the prongs drop in without touching the hole walls. The only contact is the plug
body meeting the socket face at the end, which is what makes f_n reach 2 N; the true depth is
then the seat depth itself.

## 3. `test_scripted_policy_misses_shifted_socket` (one case per plug type)

**Goal.** The success criterion is not reached by descending blindly onto a socket that is not
where the adapter was told it is.

**Setup.** As test 2, but the TRUE socket is moved along its own x after the start is placed;
GIVEN stays on the unshifted pose. The shift is set per plug type:

shift = hole radius + clearance + 1 mm,

where the hole radius is the largest hole half-width along x (prong half-width plus half the
clearance), which for a round hole is its radius. At the test clearance of 1.5 mm this gives
5.625 mm (nema3), 4.100 mm (nema2), 8.750 mm (rect1) and 7.500 mm (round1).

**Why the shift scales with the hole.** A fixed shift does not miss every plug. A flat-tipped
prong enters only if it already fits, but a rounded nose is guided in whenever its axis lies
over the hole: the rim pushes it toward the hole centre, and the arm's lateral compliance lets
it slide. For round1 (hole radius 5.0 mm) a 3 mm shift is inside that region, and the plug
seats. Past the hole radius the same rim contact pushes the nose away.

**Pass.** The episode ends with any reason other than `success`. The printed line gives the
shift used.

## 4. `test_lateral_drift_aborts_off_axis`

**Goal.** A tip that moves too far sideways from the socket axis ends the episode with reason
`off_axis`, so a policy cannot reach depth beside the socket block instead of in it.

**Setup.** As test 2 with the nema3 plug, but f_des 0 (no descent) and vx at full scale
(0.03 m/s) along GIVEN x, which equals TRUE x since there is no frame error.

**Pass.** The episode terminates (not truncates) with reason `off_axis`, and the final lateral
distance is above 20 mm and below 25 mm. The check runs over every cycle of a policy step, but
the step runs to its end, so the tip can pass the limit by up to one step's travel. The printed
line gives the step count and the final lateral distance.

**Does not prove.** That the abort fires before the tip reaches below the face plane; it is a
distance limit, not a depth limit.

## 5. `test_reward_v1_terms_and_summary`

**Goal.** The env uses reward v1: there is no force-tracking term, the episode summary has the
mean pressing force in contact, and the step that ends the episode is scored with the real
progress potential Φ.

**Why.** Reward v0 set Φ = 0 on the step that ends the episode. Since Φ is negative, every
abort paid back +5 · |Φ| (an "abort refund"). This test guards against that rule coming back.

**Setup.** As test 4: no descent and full +x speed, so the episode ends `off_axis` more than
20 mm from the socket axis and never reaches contact. Φ_start is `env.phi_prev` right after
reset.

**How Φ_end is found.** Φ_end is computed from the episode summary's final position:

Φ_end = −( final_lateral / 0.01 + (seat − true_depth) / 0.10 ), in metres.

It is not read from `env.phi_prev`. At the end of every step, `step()` copies the Φ it used into
`phi_prev`. If the last step wrongly used Φ = 0, `phi_prev` would also be 0, the two would
agree, and the test would still pass.

**Pass.**
- Every step's `reward_terms` has exactly the terms `progress`, `peak`, `jam_force`,
  `jam_torque`, `tilt`, `roughness`, `time` and `terminal`, so there is no `force` term.
  (`tilt` was added to this set with the tilt term; it is the only change to this test.)
- The episode ends `off_axis`.
- The summary has `mean_fn_contact_N`, and it is NaN because contact was never reached.
- Φ_end < −2.0, so a refund of 5 · |Φ_end| (more than 10) would be easy to see.
- The episode's progress total ≈ 5 · (Φ_end − Φ_start), to 1e-9.

The printed line gives Φ_start, Φ_end, the progress total and the step count.

**Does not prove.** That the peak and jamming terms are correct inside the env: this episode
has no contact, so they stay 0. Their formulas are tested without the body in test_potential.md.
It also does not check `mean_fn_contact_N` on an episode with contact; test 2 only checks
that it is finite there.

## 6. `test_rotation_in_air_aborts_tilt`

**Goal.** Tilting the plug in the air ends the episode with reason `tilt` once the tilt passes
the air abort level (10°), and the tilt term is in every step's reward.

**Why.** The tool turns about its tip, so a pure rotation moves the tip nowhere and changes no
other reward term. Without the tilt term and abort, a policy could tilt the plug as far as it
liked; one training run ended hundreds of episodes with the plug lying on the socket face.

**Setup.** As test 4 (nema3 plug, f_des 0, so no descent), but with no sideways speed; instead
wx at the policy's largest command: normalised action +1 on the `wx` channel, which the contract maps to
`OMEGA_MAX` = 0.3 rad/s about GIVEN x. All other channels 0. The test first checks that the
action mapping gives exactly f_des 0, wx = 0.3 rad/s and nothing else.

**Pass.**
- Every step's `reward_terms` has a `tilt` entry.
- The episode terminates (not truncates) with reason `tilt` within 30 policy steps. At
  0.3 rad/s, 10° takes about 0.58 s, about 18 steps, plus the servo's lag.
- The summary's `touched` is False: the plug never reached CONTACT, so the air limits applied.
- The summary's `max_tilt_deg` is at least 10°.

The printed line gives the step count, the largest and final tilt, `touched` and the
episode's tilt-term total.

**Does not prove.** The touched regime (free 20°, abort 30°), the `touched` latch staying on
after contact is lost, or the order of the `tilt` abort against a body abort, a success or
`off_axis` on the same step; this episode exercises none of them. Nor that wy tilts the same
way; only wx is commanded.

## 7. `test_difficulty_zero_removes_frame_error`

**Goal.** At difficulty 0 there is no GIVEN-frame error at all: the body is told exactly where
the socket is.

**How.** Difficulty 0, then 20 resets with seeds 0–19 and no options.

**Pass.** On every reset, the drawn position, yaw and tilt errors are exactly 0, the GIVEN
origin and rotation equal the TRUE ones exactly, and the episode draw records difficulty 0.

## 8. `test_difficulty_scales_only_frame_error`

**Goal.** The difficulty scales the GIVEN-frame error and nothing else, and the default is the
full ranges.

**How.** For each of seeds 0–19, reset three times with the same seed: the env's default, then
difficulty 1.0, then difficulty 0.5.

**Pass.**
- The default draw is identical to difficulty 1.0, in every frame error and every other draw.
- At 1.0 the errors are within the constructor's ranges (±3 mm, ±3°, ±3°).
- At 0.5 every frame error is exactly half its value at 1.0.
- At 0.5 the plug (type and dimensions), clearance, start height, start x/y, start yaw and
  tilt, tool-offset error and the body's reflex kp are identical to 1.0.

**Does not prove.** That the halved draw is uniform over the halved range; that follows from
scaling a uniform draw, and is not sampled here.

## 9. `test_difficulty_in_summary`

**Goal.** The difficulty an episode was played at reaches the episode summary (and from there
the training CSV).

**How.** An env with a 0.1 s episode limit, difficulty 0.25, all-zero actions until the episode
ends.

**Pass.** The summary's `difficulty` is 0.25.

## 10. `test_force_trace_matches_summary`

**Goal.** With the force trace on, the episode's last step carries one trace row per control
cycle, consistent with the episode summary; with it off, no trace is attached.

**How.** An env with a 0.1 s episode limit, trace on, all-zero actions until the episode ends;
a second episode; then trace off and a third episode; then trace on again and a fourth.

**Pass.**
- The trace has exactly the keys `wrench_tool`, `f_n`, `twist_cmd_task`, `phase`,
  `true_lateral_m`, `true_depth_m`, `in_contact`, each with one row per cycle of the episode.
- `twist_cmd_task` is finite on every row, since this body reports it.
- The summary's `peak_F_N` and `peak_F_lat_N` equal the trace's largest |F| and ‖Fx, Fy‖.
- The last row's TRUE lateral distance and depth equal the summary's final values.
- The second episode's trace has its own length, not the two episodes together.
- With the trace off, `info` has no `force_trace`, and the summary still has `peak_F_lat_N`.
- Turned back on, the next episode again has one row per cycle (training turns the trace off
  when a window's quota is used up and on again at the next window).

**Does not prove.** The NaN fallback for a body without `twist_cmd_task`, or the growth of the
trace arrays past one episode plus one policy step; neither is reached here. The per-window
quota itself lives in `scripts/train_sac.py` and is not tested here.

## 11. `test_set_difficulty_rejects_out_of_range`

**Goal.** Only values in [0, 1] are accepted: −0.1, 1.1 and NaN each raise `ValueError`, and
leave the difficulty at its previous value.

## 12. `test_gymnasium_check_env`

**Goal.** gymnasium's own checker accepts the env: spaces, reset/step signatures and return
types, and reset determinism under a seed. The render check is skipped (no render modes). The
checker warns that the observation bounds are infinite; that is by design, the scales make the
values order one but do not bound them.
