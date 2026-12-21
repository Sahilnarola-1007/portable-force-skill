"""The reward's progress potential, potential(), and the per-step reward formulas
(progress_reward, peak_penalty, jam_force_penalty, jam_torque_penalty, tilt_penalty), on
hand-picked values, plus the tilt angle from the observation's rotation columns. Needs no body.

See test_potential.md for what each test proves and what it does not.
"""

import math

import pytest

from portable_force_skill.envs.insertion import (PHI_DEPTH_M, PHI_LATERAL_M, is_sim_glitch,
                                                  jam_force_penalty, jam_torque_penalty,
                                                  peak_penalty, potential, progress_reward,
                                                  terminal_reward, tilt_deg_from_rot6,
                                                  tilt_penalty)

# A plug's seat depth [m]; the potential does not depend on the plug type.
SEAT_M = 0.0104
NAN = float('nan')


def test_seated_on_axis_is_zero():
    # On the socket axis, exactly at the seat: nothing left to gain.
    assert potential((0.0, 0.0, SEAT_M), SEAT_M) == 0.0


def test_one_mm_sideways():
    # 1 mm off the axis at the seat depth: one tenth of a unit.
    assert potential((0.001, 0.0, SEAT_M), SEAT_M) == pytest.approx(-0.1, abs=1e-12)
    # The lateral term uses the distance from the axis, so the direction does not matter.
    d = 0.001 / math.sqrt(2.0)
    assert potential((d, -d, SEAT_M), SEAT_M) == pytest.approx(-0.1, abs=1e-12)


def test_ten_mm_above_seat():
    # On the axis, 10 mm short of the seat: also one tenth of a unit.
    assert potential((0.0, 0.0, SEAT_M - 0.010), SEAT_M) == pytest.approx(-0.1, abs=1e-12)


def test_terms_add():
    # Sideways and short of the seat at once: the two terms add, they are not combined into
    # one length (a combined length would give about -0.141 here, not -0.2).
    phi = potential((0.001, 0.0, SEAT_M - 0.010), SEAT_M)
    assert phi == pytest.approx(-0.2, abs=1e-12)
    # A general pose against the formula written out.
    x, y, depth = 0.0023, -0.0041, -0.0350
    expected = -(math.hypot(x, y) / PHI_LATERAL_M + (SEAT_M - depth) / PHI_DEPTH_M)
    assert potential((x, y, depth), SEAT_M) == pytest.approx(expected, rel=1e-12)


# ── progress term ─────────────────────────────────────────────────────────────

def test_progress_standing_still_is_zero():
    # No movement between two steps: no reward at all (reward v0 paid +0.05 * |Phi| here).
    assert progress_reward(-1.34, -1.34) == 0.0


def test_progress_one_mm_closer():
    # 1 mm closer to the socket axis, same depth: Phi rises by 0.1, times 5.
    before = potential((0.003, 0.0, -0.020), SEAT_M)
    after = potential((0.002, 0.0, -0.020), SEAT_M)
    assert progress_reward(after, before) == pytest.approx(0.5, abs=1e-12)


def test_progress_sums_to_end_minus_start():
    # Over several steps the terms add up to 5 * (Phi_end - Phi_start), whatever the path.
    tips = [(0.004, 0.001, -0.030), (0.002, -0.001, -0.025), (0.003, 0.0, -0.010),
            (0.0005, 0.0, 0.002)]
    phis = [potential(t, SEAT_M) for t in tips]
    total = sum(progress_reward(phis[i + 1], phis[i]) for i in range(3))
    assert total == pytest.approx(5.0 * (phis[-1] - phis[0]), rel=1e-12)


def test_progress_last_step_uses_real_phi():
    # The step that ends an episode, with no movement in it: the env passes the real Phi, so
    # the term is 0. Reward v0 put Phi_now = 0 here and paid +5 * |Phi| on every abort.
    phi = potential((0.025, 0.0, -0.010), SEAT_M)
    assert phi < -2.0
    assert progress_reward(phi, phi) == 0.0
    assert progress_reward(0.0, phi) == pytest.approx(5.0 * abs(phi))   # what v0 paid


# ── peak force term ──────────────────────────────────────────────────────────

@pytest.mark.parametrize('f_n, expected', [(20.0, 0.0), (25.0, 0.0), (45.0, -2.0),
                                           (50.0, -3.125)])
def test_peak_values(f_n, expected):
    # Free up to 25 N; above it -2 * ((f_n - 25) / 20)^2.
    assert peak_penalty([f_n]) == pytest.approx(expected, abs=1e-12)


def test_peak_takes_largest_finite():
    # The step's largest finite f_n counts; NaN cycles are skipped, and a step with no finite
    # f_n costs nothing.
    assert peak_penalty([3.0, 45.0, 10.0]) == pytest.approx(-2.0, abs=1e-12)
    assert peak_penalty([NAN, 45.0, NAN]) == pytest.approx(-2.0, abs=1e-12)
    assert peak_penalty([NAN, NAN]) == 0.0
    assert peak_penalty([]) == 0.0


# ── jamming terms ────────────────────────────────────────────────────────────

@pytest.mark.parametrize('F_lat, expected', [(8.0, 0.0), (15.0, 0.0), (30.0, -1.125)])
def test_jam_force_values(F_lat, expected):
    # Free up to 15 N; above it -2 * ((F_lat - 15) / 20)^2.
    assert jam_force_penalty([F_lat]) == pytest.approx(expected, abs=1e-12)


def test_jam_force_mean_over_cycles():
    # The per-cycle cost is averaged over the step's cycles: one cycle at 30 N and one at 0 N
    # cost half of 1.125. NaN cycles are left out of the mean; none finite costs nothing.
    assert jam_force_penalty([30.0, 0.0]) == pytest.approx(-0.5625, abs=1e-12)
    assert jam_force_penalty([30.0, NAN]) == pytest.approx(-1.125, abs=1e-12)
    assert jam_force_penalty([NAN, NAN]) == 0.0


@pytest.mark.parametrize('tau_lat, expected', [(0.8, 0.0), (2.5, -0.5), (3.5, -2.0)])
def test_jam_torque_values(tau_lat, expected):
    # Free up to 1.5 N.m; above it -2 * ((tau_lat - 1.5) / 2)^2.
    assert jam_torque_penalty([tau_lat]) == pytest.approx(expected, abs=1e-12)


# ── caps on the force terms ──────────────────────────────────────────────────

def test_peak_capped():
    # f_n above 50 N (the overload abort) costs the same as 50 N: -2 * ((50 - 25) / 20)^2.
    assert peak_penalty([255.0]) == pytest.approx(-3.125, abs=1e-12)
    assert peak_penalty([50.0]) == pytest.approx(-3.125, abs=1e-12)
    # A NaN cycle beside a huge reading: the NaN is skipped, the huge reading is capped.
    assert peak_penalty([NAN, 255.0]) == pytest.approx(-3.125, abs=1e-12)


def test_jam_force_capped():
    # ||Fx, Fy|| above 30 N (the lateral abort) costs the same as 30 N: -2 * ((30 - 15) / 20)^2.
    assert jam_force_penalty([7685.7]) == pytest.approx(-1.125, abs=1e-12)
    # The capped cycle still counts once in the mean: half of 1.125.
    assert jam_force_penalty([0.0, 7685.7]) == pytest.approx(-0.5625, abs=1e-12)
    assert jam_force_penalty([30.0]) == pytest.approx(-1.125, abs=1e-12)


def test_jam_torque_capped():
    # ||tx, ty|| above 3.5 N.m costs the same as 3.5 N.m: -2 * ((3.5 - 1.5) / 2)^2.
    assert jam_torque_penalty([476.3]) == pytest.approx(-2.0, abs=1e-12)
    assert jam_torque_penalty([0.0, 476.3]) == pytest.approx(-1.0, abs=1e-12)


def test_episode_635_abort_step():
    # The step that ended episode 635 of run 2026-12-15_035511, cut down to two cycles: one
    # quiet cycle and the bad simulator reading. Before the caps the three terms summed to
    # about -203,460 (jam force alone about -147,000).
    f_n = [0.0, 34.7]
    F_lat = [0.0, 7685.7]
    tau_lat = [0.0, 476.3]
    peak = peak_penalty(f_n)
    jam_f = jam_force_penalty(F_lat)
    jam_tau = jam_torque_penalty(tau_lat)
    total = peak + jam_f + jam_tau
    print(f'\nepisode 635 abort step: peak {peak:.4f}, jam force {jam_f:.4f}, '
          f'jam torque {jam_tau:.4f}, sum {total:.4f}')
    # 34.7 N is below the 50 N cap, so the peak term is unchanged: -2 * ((34.7 - 25) / 20)^2.
    assert peak == pytest.approx(-0.470450, abs=1e-6)
    assert jam_f == pytest.approx(-0.5625, abs=1e-12)
    assert jam_tau == pytest.approx(-1.0, abs=1e-12)
    assert total > -2.1


# ── simulator glitch and terminal reward ─────────────────────────────────────

@pytest.mark.parametrize('F, f_n, expected', [
    ([278.0], [], False),          # largest real impact of run 2026-12-15_035511 (episode 802)
    ([999.9], [], False),          # just below the 1000 N limit
    ([1000.1], [], True),          # just above it
    ([0.0, 8479.5], [], True),     # episode 635: one quiet cycle, then the bad reading
    ([], [-1500.0], True),         # f_n counts too, whatever its sign
    ([NAN, 50.0], [], False),      # NaN is skipped (the 'nan' abort owns it)
])
def test_sim_glitch_threshold(F, f_n, expected):
    # |F| or f_n above 1000 N in size on any cycle marks the step as a simulator glitch.
    assert is_sim_glitch(F, f_n) is expected


@pytest.mark.parametrize('reason, expected', [
    ('success', 100.0),
    (None, 0.0),                   # episode goes on, or ends by time-out
    ('sim_glitch', 0.0),           # ends the episode without the abort penalty
    ('overload', -50.0),
    ('off_axis', -50.0),
    ('nan', -50.0),
])
def test_terminal_reward(reason, expected):
    assert terminal_reward(reason) == expected


# ── tilt ─────────────────────────────────────────────────────────────────────

def _c(deg):
    """cos and sin of an angle given in degrees."""
    r = math.radians(deg)
    return math.cos(r), math.sin(r)


def _tilt_cases():
    """(name, column 0, column 1, expected tilt [deg]) of R_given_tool."""
    c10, s10 = _c(10.0)
    c30, s30 = _c(30.0)
    return [
        # The tool's axes line up with GIVEN: no tilt.
        ('upright', [1, 0, 0], [0, 1, 0], 0.0),
        # Turned 10 deg about x: the tool's y axis leans into GIVEN z.
        ('10 deg about x', [1, 0, 0], [0, c10, s10], 10.0),
        # Turned 90 deg about x: the tool lies on its side.
        ('90 deg about x', [1, 0, 0], [0, 0, 1], 90.0),
        # Turned 10 deg about y: the tool's x axis leans out of GIVEN z.
        ('10 deg about y', [c10, 0, -s10], [0, 1, 0], 10.0),
        # Turned 30 deg about z (yaw): the tool's z axis is still GIVEN z, so no tilt.
        ('30 deg yaw', [c30, s30, 0], [-s30, c30, 0], 0.0),
    ]


@pytest.mark.parametrize('name, c0, c1, expected', _tilt_cases(),
                         ids=[case[0] for case in _tilt_cases()])
def test_tilt_deg_from_rot6(name, c0, c1, expected):
    assert tilt_deg_from_rot6(c0, c1) == pytest.approx(expected, abs=1e-9), name


def test_tilt_deg_nan():
    # A NaN anywhere in the two columns gives a NaN tilt.
    assert math.isnan(tilt_deg_from_rot6([1, 0, 0], [0, NAN, 1]))
    assert math.isnan(tilt_deg_from_rot6([NAN, 0, 0], [0, 1, 0]))


@pytest.mark.parametrize('tilt, expected', [
    (0.0, 0.0),
    (5.0, 0.0),                    # free level in the air
    (7.5, -0.0125),                # halfway to the abort: -0.05 * 0.5^2
    (10.0, -0.05),                 # abort level
    (20.0, -0.05),                 # above the abort: costs the same as the abort level
    (NAN, 0.0),                    # a NaN tilt is left to the 'nan' abort
])
def test_tilt_penalty_air(tilt, expected):
    assert tilt_penalty(tilt, touched=False) == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize('tilt, expected', [
    (15.0, 0.0),
    (20.0, 0.0),                   # free level after the first touch
    (25.0, -0.0125),               # halfway to the abort
    (30.0, -0.05),                 # abort level
    (40.0, -0.05),                 # above the abort: costs the same as the abort level
])
def test_tilt_penalty_touched(tilt, expected):
    assert tilt_penalty(tilt, touched=True) == pytest.approx(expected, abs=1e-12)


def test_terminal_reward_tilt():
    # A tilt abort is an abort like any other: -50.
    assert terminal_reward('tilt') == -50.0
