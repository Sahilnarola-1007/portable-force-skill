# test_potential

Tests for `portable_force_skill.envs.insertion.potential`, the potential Φ of the reward's
progress term. They place the tip by hand in the TRUE socket frame and need no body, so they
also run in CI.

The potential, in metres, TRUE frame:

Φ = −( √(x² + y²) / 0.01 + (seat − depth) / 0.10 )

with `PHI_LATERAL_M` = 0.01 m and `PHI_DEPTH_M` = 0.10 m. The progress reward is
5 · (0.99 · Φ_now − Φ_prev), with Φ_now = 0 on the step that ends the episode.

All cases use a seat depth of 10.4 mm.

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

## Does not prove

- That the env uses this function for the reward. The env computes Φ through it, but the
  progress term itself is only exercised by the with-body tests in test_insertion_env.md.
- Behaviour past the seat. The depth term is linear, so depth beyond the seat keeps raising Φ
  above 0; no case checks that region.
