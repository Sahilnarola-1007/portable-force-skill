"""InsertionEnv: observation contract, scripted seating, a missed socket, gymnasium's checker.

See test_insertion_env.md for what each test proves and what it does not.
"""

import os

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from portable_force_skill import contract as C
from portable_force_skill.bodies import available
from portable_force_skill.contract import F_DES_MAX, POS_SCALE
from portable_force_skill.envs.insertion import InsertionEnv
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
    print(f"[{plug_type}] reward totals {s['reward_totals']}")
    assert s['termination'] == 'success'
    assert s['length_s'] <= 30.0


@pytest.mark.parametrize('plug_type', PLUG_TYPES)
def test_scripted_policy_misses_shifted_socket(env, plug_type):
    shift = miss_shift_m(plug_type, SCRIPT_CLEARANCE_M)
    s = _scripted_episode(env, plug_type, shift_xy=(shift, 0.0))
    print(f"\n[{plug_type}] shifted {shift*1e3:.3f} mm: {s['termination']} at "
          f"{s['length_s']:.3f} s, true depth {s['true_depth_m']*1e3:.3f} mm, peak |F| "
          f"{s['peak_F_N']:.3f} N")
    assert s['termination'] != 'success'


def test_gymnasium_check_env(env):
    check_env(env, skip_render_check=True)
