"""The contract spec is self-consistent. No body needed."""

import numpy as np

from portable_force_skill import contract as C

SLICES = (C.WRENCH, C.POS, C.ROT6, C.LIN, C.ANG, C.PHASE, C.FORCE)


def test_slices_tile_the_observation_once():
    covered = np.zeros(C.OBS_DIM, dtype=int)
    for s in SLICES:
        covered[s] += 1
    assert np.all(covered == 1)
    assert [s.start for s in SLICES[1:]] == [s.stop for s in SLICES[:-1]]
    assert C.OBS_DIM == 39
    assert C.PHASE.stop - C.PHASE.start == len(C.PHASES) == 4


def test_scales_are_positive_and_normalize_divides_by_them():
    assert np.all(np.isfinite(C.OBS_SCALE)) and np.all(C.OBS_SCALE > 0.0)
    assert np.all(C.OBS_SCALE[C.ROT6] == 1.0) and np.all(C.OBS_SCALE[C.PHASE] == 1.0)
    out = C.normalize(C.OBS_SCALE)
    assert out.dtype == np.float32 and np.all(out == 1.0)


def test_action_map_ends_and_clipping():
    _, lo = C.action_to_command(-np.ones(6))
    _, hi = C.action_to_command(np.ones(6))
    assert lo[0] == 0.0 and hi[0] == C.F_DES_MAX
    assert np.all(hi[1:3] == C.V_TAN_MAX) and np.all(lo[1:3] == -C.V_TAN_MAX)
    assert np.all(hi[3:] == C.OMEGA_MAX) and np.all(lo[3:] == -C.OMEGA_MAX)
    a, cmd = C.action_to_command(2.0 * np.ones(6))
    assert np.all(a == 1.0) and np.all(cmd == hi)


def test_wrench_stack_fits_in_one_policy_period():
    assert (C.N_WRENCH_SAMPLES - 1) * C.WRENCH_SPACING_S < C.POLICY_PERIOD_S
