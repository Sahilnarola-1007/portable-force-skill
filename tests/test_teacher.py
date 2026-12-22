"""AlignTeacher in scripts/baseline_centering.py: the signs of its yaw and tilt corrections, no
descent while holding to line up, the descent-speed feedback, the hand-off to the search force
on contact, the spiral geometry, and one nema3 episode that the centering teacher cannot seat.

See test_teacher.md for what each test proves and what it does not.
"""

import math
import os
import sys

import numpy as np
import pytest

from portable_force_skill import contract as C
from portable_force_skill.bodies import available

# The teacher lives in a script, not in the package, so put scripts/ on the import path.
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                'scripts'))
import baseline_centering as BC  # noqa: E402

BODY = 'kinova_gen3_7dof'
MODELS_DIR = os.environ.get('KINOVA_SIM_MODELS_DIR')

TURN_DEG = 3.0                  # yaw or tilt put into the hand-made observations [deg]
START_Z_M = -0.035              # tip 35 mm above the GIVEN face, as at a typical reset
HOLD_Z_M = -0.004               # tip 4 mm above the face: inside the 5 mm HOLD check
HANDOFF_STEPS = 100             # steps of a stalled descent: enough to reach the 20 N cap
# Seed found by search on 10 candidates from baseline B: nema3, start yaw -3.07 deg, the
# centering teacher sits on the face until the time limit, the align teacher seats it.
SEAT_SEED = 37
MIN_START_YAW_DEG = 2.5


def _rot(axis, a):
    c, s = math.cos(a), math.sin(a)
    if axis == 'x':
        return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def make_obs(R=np.eye(3), pos=(0.0, 0.0, START_Z_M), phase='APPROACH', vz=0.0):
    """Normalised observation with the tool at `pos` (GIVEN frame, metres), turned by R
    (R_given_tool), moving down at vz [m/s] (GIVEN +z), in `phase`, and with no force."""
    o = np.zeros(C.OBS_DIM)
    o[C.POS] = pos
    o[C.ROT6] = np.concatenate([R[:, 0], R[:, 1]])
    o[C.LIN.start + 2] = vz
    o[C.PHASE.start + C.PHASES.index(phase)] = 1.0
    return C.normalize(o)


def f_des_of(a):
    """f_des [N] that an action maps to."""
    return C.action_to_command(a)[1][0]


def test_yaw_sign():
    # The tool turned +3 deg about GIVEN z must be turned back with a negative wz, and -3 deg
    # with a positive wz.
    for sign in (1.0, -1.0):
        t = BC.AlignTeacher()
        a = t.act(make_obs(_rot('z', math.radians(sign * TURN_DEG))))
        print(f'yaw {sign * TURN_DEG:+.1f} deg -> wz action {a[5]:+.4f}')
        assert -sign * a[5] > 0.0


def test_tilt_sign():
    # The tool tilted +3 deg about GIVEN x must be turned back with a negative wx, and must
    # get no wy.
    t = BC.AlignTeacher()
    a = t.act(make_obs(_rot('x', math.radians(TURN_DEG))))
    print(f'tilt +{TURN_DEG} deg about x -> wx action {a[3]:+.4f}, wy action {a[4]:+.4f}')
    assert a[3] < 0.0
    assert abs(a[4]) < 1e-9


def test_hold_keeps_f_des_at_zero():
    # Within 5 mm of the face and still turned 3 deg, the teacher stops to finish lining up and
    # must not ask for any force, so the body does not descend.
    t = BC.AlignTeacher()
    a = t.act(make_obs(_rot('z', math.radians(TURN_DEG)), pos=(0.0, 0.0, HOLD_Z_M)))
    print(f'stage {t.stage}, f_des {f_des_of(a)} N')
    assert t.stage == 'HOLD'
    assert f_des_of(a) == 0.0


def test_speed_feedback_sign():
    # Descending too slowly raises the force command (faster descent); too fast lowers it.
    slow = f_des_of(BC.AlignTeacher().act(make_obs(vz=0.0)))
    fast = f_des_of(BC.AlignTeacher().act(make_obs(vz=2.0 * BC.V_FAST)))
    print(f'start {BC.F_START} N; standing still -> {slow:.2f} N; at 2 x V_FAST -> {fast:.2f} N')
    assert slow > BC.F_START
    assert fast < BC.F_START


def test_contact_hands_off_to_search_force():
    # A low-kp arm: the descent never speeds up, so the speed feedback climbs to the 20 N
    # maximum. On the first CONTACT the force command must drop to the 5 N search force at
    # once, not carry the feedback's value into the landing.
    t = BC.AlignTeacher()
    for _ in range(HANDOFF_STEPS):
        a = t.act(make_obs(vz=0.0))
    before = f_des_of(a)
    a = t.act(make_obs(pos=(0.0, 0.0, 0.0), phase='CONTACT'))
    print(f'speed feedback {before:.2f} N, after CONTACT {f_des_of(a):.4f} N, stage {t.stage}')
    assert before == pytest.approx(C.F_DES_MAX)
    assert t.stage == 'SEARCH'
    assert f_des_of(a) == pytest.approx(BC.F_SEARCH, abs=1e-5)


def test_spiral_geometry():
    # The radius grows by one pitch per turn, and consecutive targets are one path step apart.
    for theta in (1.0, 10.0, 50.0):
        r0 = np.linalg.norm(BC.spiral_point(theta))
        r1 = np.linalg.norm(BC.spiral_point(theta + 2.0 * math.pi))
        assert r1 - r0 == pytest.approx(BC.SPIRAL_PITCH_M, rel=1e-9)
    dt = C.POLICY_PERIOD_S
    for theta in (0.0, 5.0, 50.0):
        step = BC.spiral_angle_step(theta, BC.V_SPIRAL, dt)
        moved = np.linalg.norm(BC.spiral_point(theta + step) - BC.spiral_point(theta))
        print(f'theta {theta:5.1f} rad: moved {moved * 1e3:.4f} mm in one step, '
              f'expected {BC.V_SPIRAL * dt * 1e3:.4f} mm')
        assert moved == pytest.approx(BC.V_SPIRAL * dt, rel=0.05)


@pytest.mark.skipif(not available(BODY), reason=f'body {BODY} not importable')
def test_align_teacher_seats_a_seed_centering_cannot():
    from portable_force_skill.envs.insertion import InsertionEnv
    env = InsertionEnv(body=BODY, models_dir=MODELS_DIR)
    options = {'frame_error': False}          # d = 0: GIVEN = the TRUE socket pose
    try:
        centering = BC.run_episode(env, SEAT_SEED, options)
        align = BC.run_episode(env, SEAT_SEED, options, BC.AlignTeacher())
    finally:
        env.close()
    print(f"seed {SEAT_SEED}: {centering['plug_type']}, start yaw "
          f"{centering['start_yaw_deg']:+.2f} deg; centering {centering['termination']}; "
          f"align {align['termination']} after {align['length_steps']} steps, "
          f"max tilt {align['max_tilt_deg']:.2f} deg")
    # The seed still draws the episode it was picked for.
    assert centering['plug_type'] == 'nema3'
    assert abs(centering['start_yaw_deg']) >= MIN_START_YAW_DEG
    assert centering['termination'] == 'time_limit'
    assert align['termination'] == 'success'
