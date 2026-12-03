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

**Pass.** The episode terminates with reason `success` (TRUE depth ≥ seat − 1 mm held 0.2 s)
within 30 s. The printed line (`pytest -s`) gives the seat time, peak |F|, peak f_n and the
per-term reward totals.

**Does not prove.** Anything about contact handling: at 1.5 mm clearance and an aligned start
the prongs drop in without touching, so success is reached before the plug body meets the face.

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

## 4. `test_gymnasium_check_env`

**Goal.** gymnasium's own checker accepts the env: spaces, reset/step signatures and return
types, and reset determinism under a seed. The render check is skipped (no render modes). The
checker warns that the observation bounds are infinite; that is by design, the scales make the
values order one but do not bound them.
