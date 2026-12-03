"""Every registered body builds the observation the contract specifies.

Run once per body in bodies.BODIES; a body whose backend cannot be imported is skipped.
See test_body_conformance.md for what each test proves and what it does not.
"""

import os

import numpy as np
import pytest

from portable_force_skill import contract as C
from portable_force_skill.bodies import BODIES, available, make_body
from portable_force_skill.tasks.plug_socket import insertion_object, nominal_plug

MODELS_DIR = os.environ.get('KINOVA_SIM_MODELS_DIR')

PERIOD_GATE_S = 1e-12
START_HEIGHT_M = 0.035
CLEARANCE_M = 0.0015
OVERLAP_ABORT_M = 0.0002
POS_GATE_M = 1e-3           # body kinematics vs the simulator's tip
ROT_GATE = 1e-3             # same, per rotation-matrix element
STILL_GATE = 1e-3           # [m/s], [rad/s] twist while holding still
GIVEN_YAW_RAD = 0.3
GIVEN_TILT_RAD = 0.1
STOP_AT_CYCLE = 5


def _rot_z(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _rot_x(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


@pytest.fixture(scope='module', params=sorted(BODIES))
def body(request):
    name = request.param
    if not available(name):
        pytest.skip(f'body {name} not importable')
    b = make_body(name, models_dir=MODELS_DIR)
    yield b
    b.close()


def _start(body, R_err=np.eye(3)):
    """Reset with the nominal nema3 socket START_HEIGHT_M below the settled tip, aligned with
    the tool; TRUE frame exact, GIVEN = TRUE rotated by R_err about the same origin, no tool
    offset error, kp drawn from a fixed seed."""
    obj = insertion_object(nominal_plug('nema3'), CLEARANCE_M)
    p_tip, R_tool = body.settled_tip(obj)
    o = p_tip + R_tool @ np.array([0.0, 0.0, START_HEIGHT_M])
    R_given = R_tool @ R_err
    res = body.reset(obj, (o, R_tool), (o, R_given), 0.0, OVERLAP_ABORT_M,
                     np.random.default_rng(0))
    return res, o, R_given


def test_phase_names_and_timing_match_the_spec(body):
    assert tuple(body.phase_names) == C.PHASES
    assert abs(body.policy_period_s - C.POLICY_PERIOD_S) <= PERIOD_GATE_S
    assert abs(body.wrench_spacing_s - C.WRENCH_SPACING_S) <= PERIOD_GATE_S
    assert C.F_DES_MAX < body.f_n_max_N


def test_reset_observation_layout_and_units(body):
    res, o, R_given = _start(body)
    obs = res.obs
    rec = res.cycles[-1]
    assert obs.shape == (C.OBS_DIM,) and np.all(np.isfinite(obs))
    assert list(obs[C.PHASE]) == [1.0 if p == 'APPROACH' else 0.0 for p in C.PHASES]
    assert np.all(obs[C.LIN] == 0.0) and np.all(obs[C.ANG] == 0.0)
    assert np.all(obs[C.FORCE] == 0.0)
    # Position in metres in the GIVEN frame: the believed tip against the simulator's tip.
    tip_given = R_given.T @ (rec.tip_base - o)
    assert np.max(np.abs(obs[C.POS] - tip_given)) <= POS_GATE_M
    assert abs(obs[C.POS][2] + START_HEIGHT_M) <= POS_GATE_M
    # Aligned start: R_given_tool is the identity, so columns 0 and 1 are x and y.
    assert np.max(np.abs(obs[C.ROT6] - np.array([1, 0, 0, 0, 1, 0]))) <= ROT_GATE
    for k in range(C.N_WRENCH_SAMPLES):
        assert np.array_equal(obs[C.WRENCH][6 * k:6 * k + 6], rec.wrench_tool)


def test_step_wrench_slots_and_force_channels(body):
    _start(body)
    cmd = np.array([2.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    res = body.step(cmd)
    n_period = int(round(C.POLICY_PERIOD_S / body.dt_s))
    n_spacing = int(round(C.WRENCH_SPACING_S / body.dt_s))
    assert len(res.cycles) == n_period and res.abort is None and not res.stopped
    # Samples at the period's last cycle and every spacing before it, oldest first.
    idx = [n_period - 1 - n_spacing * i for i in reversed(range(C.N_WRENCH_SAMPLES))]
    for k, i in enumerate(idx):
        assert np.array_equal(res.obs[C.WRENCH][6 * k:6 * k + 6], res.cycles[i].wrench_tool)
    f_n = res.cycles[-1].f_n
    assert res.obs[C.FORCE][0] == cmd[0]
    assert res.obs[C.FORCE][1] == cmd[0] - f_n


def test_holding_still_reads_zero_twist(body):
    _start(body)
    res = body.step(np.zeros(6))
    assert np.max(np.abs(res.obs[C.LIN])) <= STILL_GATE
    assert np.max(np.abs(res.obs[C.ANG])) <= STILL_GATE


def test_position_and_rotation_follow_the_given_frame(body):
    R_err = _rot_z(GIVEN_YAW_RAD) @ _rot_x(GIVEN_TILT_RAD)
    res, o, R_given = _start(body, R_err)
    rec = res.cycles[-1]
    assert np.max(np.abs(res.obs[C.POS] - R_given.T @ (rec.tip_base - o))) <= POS_GATE_M
    # The tool is aligned with TRUE, so R_given_tool = R_err^T.
    expected = np.concatenate([R_err.T[:, 0], R_err.T[:, 1]])
    assert np.max(np.abs(res.obs[C.ROT6] - expected)) <= ROT_GATE


def test_stop_callback_ends_the_step_after_that_cycle(body):
    _start(body)
    seen = []

    def stop(rec):
        seen.append(rec)
        return len(seen) == STOP_AT_CYCLE

    res = body.step(np.zeros(6), stop=stop)
    assert res.stopped and res.abort is None
    assert len(res.cycles) == STOP_AT_CYCLE and res.cycles == seen
