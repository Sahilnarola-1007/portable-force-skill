"""InsertionEnv: observation contract, scripted seating, a missed socket, the off-axis abort,
the reward v1 terms, the tilt abort in the air, the difficulty scale on the GIVEN-frame error,
the force trace, gymnasium's checker.

See test_insertion_env.md for what each test proves and what it does not.
"""

import math
import os

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from portable_force_skill import contract as C
from portable_force_skill.bodies import available
from portable_force_skill.contract import F_DES_MAX, POS_SCALE
from portable_force_skill.envs.insertion import (OFF_AXIS_ABORT_M, PHI_DEPTH_M, PHI_LATERAL_M,
                                                  SUCCESS_FN_MIN_N, SUCCESS_LATERAL_M,
                                                  TILT_ABORT_AIR_DEG, W_PROGRESS, InsertionEnv)
from portable_force_skill.tasks.plug_socket import PLUG_TYPES, nominal_plug

BODY = 'kinova_gen3_7dof'
MODELS_DIR = os.environ.get('KINOVA_SIM_MODELS_DIR')

pytestmark = pytest.mark.skipif(not available(BODY), reason=f'body {BODY} not importable')

RANDOM_STEPS = 50
SCRIPT_CLEARANCE_M = 0.0015
SCRIPT_KP = 0.0003                # [m/s per N]
SCRIPT_START_HEIGHT_M = 0.035
SCRIPT_F_APPROACH = 14.0          # [N]
SCRIPT_F_SEAT = 5.0               # [N]
SCRIPT_SWITCH_BEFORE_SEAT_M = 0.003
MISS_MARGIN_M = 0.001             # beyond hole radius + clearance
SCRIPT_MAX_TILT_DEG = 6.0         # [deg] largest tilt allowed in a scripted (no rotation) seat
TILT_TEST_MAX_STEPS = 30          # the wx test must end 'tilt' within this many policy steps


def miss_shift_m(plug_type, clearance):
    """TRUE-socket shift along socket x [m] that puts the plug outside its hole's catch region.

    Hole radius = the largest hole half-width along x (prong half-width + clearance / 2), which
    for a round hole is its radius. A rounded nose is guided in while its axis is over the
    hole, so the shift has to clear the whole radius, not just the clearance.
    """
    hole_r = max(p.hx + clearance / 2 for p in nominal_plug(plug_type).prongs)
    return hole_r + clearance + MISS_MARGIN_M


@pytest.fixture
def env():
    e = InsertionEnv(body=BODY, models_dir=MODELS_DIR)
    yield e
    e.close()


def _check_obs(env, obs):
    assert obs.shape == env.observation_space.shape
    assert obs.dtype == np.float32
    assert np.all(np.isfinite(obs))


@pytest.mark.parametrize('plug_type', PLUG_TYPES)
def test_observation_shape_dtype_finite(env, plug_type):
    env.action_space.seed(7)
    obs, _ = env.reset(seed=11, options={'plug_type': plug_type})
    _check_obs(env, obs)
    episode = 0
    for _ in range(RANDOM_STEPS):
        obs, reward, terminated, truncated, _ = env.step(env.action_space.sample())
        _check_obs(env, obs)
        assert np.isfinite(reward)
        if terminated or truncated:
            episode += 1
            obs, _ = env.reset(seed=11 + episode, options={'plug_type': plug_type})
            _check_obs(env, obs)


def _scripted_episode(env, plug_type, shift_xy=(0.0, 0.0)):
    """f_des 14 N until the observed depth reaches seat - 3 mm, then 5 N; no motion."""
    obs, _ = env.reset(seed=3, options={
        'plug_type': plug_type, 'nominal_plug': True, 'clearance_m': SCRIPT_CLEARANCE_M,
        'kp': SCRIPT_KP, 'start_height_m': SCRIPT_START_HEIGHT_M, 'aligned': True,
        'frame_error': False, 'tool_offset_error_m': 0.0, 'true_shift_xy_m': shift_xy})
    seat = env.plug.seat_depth
    f = SCRIPT_F_APPROACH
    while True:
        depth = float(obs[C.POS][2]) * POS_SCALE[2]    # GIVEN z of the believed tip [m]
        if depth >= seat - SCRIPT_SWITCH_BEFORE_SEAT_M:
            f = SCRIPT_F_SEAT
        a = np.zeros(6, dtype=np.float32)
        a[0] = 2.0 * f / F_DES_MAX - 1.0
        obs, _, terminated, truncated, info = env.step(a)
        if terminated or truncated:
            return info['episode_summary']


@pytest.mark.parametrize('plug_type', PLUG_TYPES)
def test_scripted_policy_seats(env, plug_type):
    s = _scripted_episode(env, plug_type)
    print(f"\n[{plug_type}] {s['termination']} at {s['length_s']:.3f} s, peak |F| "
          f"{s['peak_F_N']:.3f} N, peak f_n {s['peak_f_n_N']:.3f} N, true depth "
          f"{s['true_depth_m']*1e3:.3f} mm of seat {s['seat_m']*1e3:.3f} mm, seated disagree "
          f"{s['seated_disagree_steps']}, interventions {s['interventions']}")
    print(f"[{plug_type}] final lateral {s['final_lateral_mm']:.3f} mm, final f_n "
          f"{s['final_fn_N']:.3f} N, max phase {s['max_phase']}, mean f_n in contact "
          f"{s['mean_fn_contact_N']:.3f} N")
    print(f"[{plug_type}] reward totals {s['reward_totals']}")
    print(f"[{plug_type}] max tilt {s['max_tilt_deg']:.3f} deg, final tilt "
          f"{s['final_tilt_deg']:.3f} deg, touched {s['touched']}")
    assert s['termination'] == 'success'
    # The scripted controller never commands a rotation, so the plug stays close to upright
    # (within the 5 deg free level in the air plus a margin), and it does touch the socket.
    assert s['max_tilt_deg'] < SCRIPT_MAX_TILT_DEG
    assert s['touched'] is True
    # This episode reaches contact, so the mean pressing force in contact is a number.
    assert math.isfinite(s['mean_fn_contact_N'])
    assert s['length_s'] <= 30.0
    # The success rule's lateral and force conditions, seen in the summary.
    assert s['final_lateral_mm'] <= SUCCESS_LATERAL_M * 1e3
    assert s['final_fn_N'] >= SUCCESS_FN_MIN_N


@pytest.mark.parametrize('plug_type', PLUG_TYPES)
def test_scripted_policy_misses_shifted_socket(env, plug_type):
    shift = miss_shift_m(plug_type, SCRIPT_CLEARANCE_M)
    s = _scripted_episode(env, plug_type, shift_xy=(shift, 0.0))
    print(f"\n[{plug_type}] shifted {shift*1e3:.3f} mm: {s['termination']} at "
          f"{s['length_s']:.3f} s, true depth {s['true_depth_m']*1e3:.3f} mm, peak |F| "
          f"{s['peak_F_N']:.3f} N")
    assert s['termination'] != 'success'


def test_lateral_drift_aborts_off_axis(env):
    # No error anywhere, f_des 0 so the tool does not descend, and full +x speed along GIVEN x
    # (= TRUE x here). The tip drifts sideways until it passes OFF_AXIS_ABORT_M.
    obs, _ = env.reset(seed=3, options={
        'plug_type': 'nema3', 'nominal_plug': True, 'clearance_m': SCRIPT_CLEARANCE_M,
        'kp': SCRIPT_KP, 'start_height_m': SCRIPT_START_HEIGHT_M, 'aligned': True,
        'frame_error': False, 'tool_offset_error_m': 0.0})
    a = np.zeros(6, dtype=np.float32)
    a[0] = -1.0                       # f_des = 0 N
    a[1] = 1.0                        # vx at full scale
    while True:
        obs, _, terminated, truncated, info = env.step(a)
        if terminated or truncated:
            s = info['episode_summary']
            break
    print(f"\n{s['termination']} after {s['length_steps']} steps ({s['length_s']:.3f} s), "
          f"final lateral {s['final_lateral_mm']:.3f} mm, true depth "
          f"{s['true_depth_m']*1e3:.3f} mm")
    assert terminated and not truncated
    assert s['termination'] == 'off_axis'
    # Past the limit, by at most one step's travel (the step runs to its end).
    assert OFF_AXIS_ABORT_M * 1e3 < s['final_lateral_mm'] < OFF_AXIS_ABORT_M * 1e3 + 5.0


REWARD_V1_TERMS = {'progress', 'peak', 'jam_force', 'jam_torque', 'tilt', 'roughness', 'time',
                   'terminal'}


def test_reward_v1_terms_and_summary(env):
    # Same set-up as the off-axis test: the tip drifts sideways with no descent until the
    # episode ends 'off_axis', more than 20 mm from the socket axis, never in contact.
    env.reset(seed=3, options={
        'plug_type': 'nema3', 'nominal_plug': True, 'clearance_m': SCRIPT_CLEARANCE_M,
        'kp': SCRIPT_KP, 'start_height_m': SCRIPT_START_HEIGHT_M, 'aligned': True,
        'frame_error': False, 'tool_offset_error_m': 0.0})
    phi_start = env.phi_prev             # Phi of the tip right after reset
    a = np.zeros(6, dtype=np.float32)
    a[0] = -1.0                          # f_des = 0 N
    a[1] = 1.0                           # vx at full scale
    while True:
        _, _, terminated, truncated, info = env.step(a)
        # Reward v1 has no force-tracking term.
        assert set(info['reward_terms']) == REWARD_V1_TERMS
        if terminated or truncated:
            s = info['episode_summary']
            break
    assert s['termination'] == 'off_axis'
    # Never in contact, so there is no mean pressing force in contact.
    assert 'mean_fn_contact_N' in s
    assert math.isnan(s['mean_fn_contact_N'])
    # Phi at the end, worked out from the summary's final position. It is NOT read from
    # env.phi_prev: step() copies its Phi into phi_prev, so phi_prev would agree with a wrong
    # Phi = 0 on the last step and the check below would still pass.
    phi_end = -(s['final_lateral_mm'] * 1e-3 / PHI_LATERAL_M
                + (s['seat_m'] - s['true_depth_m']) / PHI_DEPTH_M)
    print(f"\nPhi start {phi_start:.4f}, Phi end {phi_end:.4f}, progress total "
          f"{s['reward_totals']['progress']:.4f}, steps {s['length_steps']}")
    # More than 20 mm off the axis: Phi below -2, so an abort refund of 5 * |Phi| would show.
    assert phi_end < -2.0
    # The progress terms add up to 5 * (Phi_end - Phi_start): the last step used the real Phi.
    assert s['reward_totals']['progress'] == pytest.approx(W_PROGRESS * (phi_end - phi_start),
                                                           rel=1e-9, abs=1e-9)


def test_rotation_in_air_aborts_tilt(env):
    # No error anywhere, f_des 0 so the tool does not descend, and the largest wx the policy
    # can command, through the contract's action mapping. The tool turns about its tip, so the
    # tip stays where it is while the plug tilts, until the tilt passes the air abort level.
    env.reset(seed=3, options={
        'plug_type': 'nema3', 'nominal_plug': True, 'clearance_m': SCRIPT_CLEARANCE_M,
        'kp': SCRIPT_KP, 'start_height_m': SCRIPT_START_HEIGHT_M, 'aligned': True,
        'frame_error': False, 'tool_offset_error_m': 0.0})
    a = np.zeros(6, dtype=np.float32)
    a[0] = -1.0                          # f_des = 0 N
    a[C.ACTION_NAMES.index('wx')] = 1.0  # wx at full scale
    # Check that the mapping turns this into f_des 0 and the largest wx, nothing else.
    _, cmd = C.action_to_command(a)
    assert cmd[0] == 0.0 and cmd[3] == C.OMEGA_MAX
    assert np.all(cmd[[1, 2, 4, 5]] == 0.0)
    for _ in range(TILT_TEST_MAX_STEPS):
        _, _, terminated, truncated, info = env.step(a)
        assert 'tilt' in info['reward_terms']
        if terminated or truncated:
            break
    assert terminated or truncated, f'no termination within {TILT_TEST_MAX_STEPS} steps'
    s = info['episode_summary']
    print(f"\n{s['termination']} after {s['length_steps']} steps ({s['length_s']:.3f} s), "
          f"max tilt {s['max_tilt_deg']:.3f} deg, final tilt {s['final_tilt_deg']:.3f} deg, "
          f"touched {s['touched']}, tilt total {s['reward_totals']['tilt']:.4f}")
    assert terminated and not truncated
    assert s['termination'] == 'tilt'
    # Never touched the socket, so the air limits applied.
    assert s['touched'] is False
    assert s['max_tilt_deg'] >= TILT_ABORT_AIR_DEG


DIFFICULTY_SEEDS = range(20)
FRAME_KEYS = ('frame_pos_err_m', 'frame_yaw_err_rad', 'frame_tilt_err_rad')
# Draws the difficulty must leave unchanged.
OTHER_KEYS = ('clearance_m', 'start_height_m', 'start_xy_m', 'start_yaw_rad', 'start_tilt_rad',
              'tool_offset_error_m')


def test_difficulty_zero_removes_frame_error(env):
    env.set_difficulty(0.0)
    for seed in DIFFICULTY_SEEDS:
        env.reset(seed=seed)
        for key in FRAME_KEYS:
            assert np.all(np.asarray(env.ep[key]) == 0.0), (seed, key)
        # With no error, the GIVEN frame is exactly the TRUE socket pose.
        assert np.array_equal(env.o_given, env.o_true), seed
        assert np.array_equal(env.R_given, env.R_true), seed
        assert env.ep['difficulty'] == 0.0


def _draws(env, seed, d=None):
    """The episode draw and the body's kp for one seed, at difficulty d (None = default)."""
    if d is not None:
        env.set_difficulty(d)
    env.reset(seed=seed)
    return dict(env.ep), env.body.kp


def test_difficulty_scales_only_frame_error(env):
    pos_max = env.pos_err_m
    yaw_max = np.radians(env.yaw_err_deg)
    tilt_max = np.radians(env.tilt_err_deg)
    for seed in DIFFICULTY_SEEDS:
        default, kp_default = _draws(env, seed)          # the env's default, d = 1.0
        full, kp_full = _draws(env, seed, 1.0)
        half, kp_half = _draws(env, seed, 0.5)
        env.set_difficulty(1.0)
        # The default is d = 1: the same draw as setting 1.0 explicitly.
        for key in FRAME_KEYS + OTHER_KEYS:
            assert np.array_equal(default[key], full[key]), (seed, key)
        # d = 1 stays inside the full ranges.
        assert np.all(np.abs(full['frame_pos_err_m']) <= pos_max)
        assert abs(full['frame_yaw_err_rad']) <= yaw_max
        assert np.all(np.abs(full['frame_tilt_err_rad']) <= tilt_max)
        # d = 0.5 halves every frame error exactly ...
        for key in FRAME_KEYS:
            assert np.array_equal(np.asarray(half[key]), 0.5 * np.asarray(full[key])), (seed, key)
        # ... and changes nothing else.
        assert half['plug'] == full['plug'], seed
        for key in OTHER_KEYS:
            assert np.array_equal(half[key], full[key]), (seed, key)
        assert kp_default == kp_full == kp_half, seed


def test_difficulty_in_summary():
    # A 0.1 s episode limit ends the episode (truncated) after a few steps.
    e = InsertionEnv(body=BODY, models_dir=MODELS_DIR, episode_s=0.1)
    try:
        e.set_difficulty(0.25)
        e.reset(seed=0)
        a = np.zeros(6, dtype=np.float32)
        while True:
            _, _, terminated, truncated, info = e.step(a)
            if terminated or truncated:
                break
        assert info['episode_summary']['difficulty'] == 0.25
    finally:
        e.close()


TRACE_KEYS = ('wrench_tool', 'f_n', 'twist_cmd_task', 'phase', 'true_lateral_m',
              'true_depth_m', 'in_contact')


def _short_episode(e, seed):
    """Reset, then all-zero actions until the episode ends; returns the last step's info."""
    e.reset(seed=seed)
    a = np.zeros(6, dtype=np.float32)
    while True:
        _, _, terminated, truncated, info = e.step(a)
        if terminated or truncated:
            return info


def test_force_trace_matches_summary():
    # A 0.1 s episode limit ends the episode (truncated) after a few steps.
    e = InsertionEnv(body=BODY, models_dir=MODELS_DIR, episode_s=0.1)
    try:
        e.set_force_trace(True)
        info = _short_episode(e, seed=0)
        s = info['episode_summary']
        t = info['force_trace']
        assert set(t) == set(TRACE_KEYS)
        # One row per control cycle of the episode.
        n = int(round(s['length_s'] / e.body.dt_s))
        for key in TRACE_KEYS:
            assert len(t[key]) == n, key
        # The Kinova body reports the commanded twist, so no row is left at NaN.
        assert np.all(np.isfinite(t['twist_cmd_task']))
        # The summary's peaks are the trace's peaks (both start from 0).
        assert s['peak_F_N'] == max(0.0, float(np.max(np.linalg.norm(t['wrench_tool'][:, :3],
                                                                     axis=1))))
        assert s['peak_F_lat_N'] == max(0.0, float(np.max(np.hypot(t['wrench_tool'][:, 0],
                                                                   t['wrench_tool'][:, 1]))))
        # The trace's last row is the episode's final position.
        assert t['true_lateral_m'][-1] * 1e3 == pytest.approx(s['final_lateral_mm'], rel=1e-12)
        assert t['true_depth_m'][-1] == s['true_depth_m']
        # A second episode starts its trace from its own first cycle.
        info2 = _short_episode(e, seed=1)
        assert len(info2['force_trace']['f_n']) == int(round(
            info2['episode_summary']['length_s'] / e.body.dt_s))
        # With the trace off, no trace is attached.
        e.set_force_trace(False)
        info3 = _short_episode(e, seed=2)
        assert 'force_trace' not in info3
        assert 'peak_F_lat_N' in info3['episode_summary']
        # Turned back on (as training does at the start of each quota window), the next
        # episode is recorded again from its first cycle.
        e.set_force_trace(True)
        info4 = _short_episode(e, seed=3)
        assert len(info4['force_trace']['f_n']) == int(round(
            info4['episode_summary']['length_s'] / e.body.dt_s))
    finally:
        e.close()


def test_set_difficulty_rejects_out_of_range(env):
    for bad in (-0.1, 1.1, float('nan')):
        with pytest.raises(ValueError):
            env.set_difficulty(bad)
    # A rejected value leaves the difficulty unchanged.
    assert env.difficulty == 1.0


def test_gymnasium_check_env(env):
    check_env(env, skip_render_check=True)
