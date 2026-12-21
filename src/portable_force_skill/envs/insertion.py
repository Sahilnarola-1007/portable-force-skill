"""Gymnasium environment for force-conditioned plug insertion, on any registered body.

The env is the task above the contract: the episode draw, the TRUE and GIVEN socket frames, the
reward, the success criterion and the time limit. Below the contract runs the body backend,
which holds one command for one policy period and returns the observation in physical units
plus one privileged record per control cycle. The env applies the contract's fixed scales.

Two kinds of quantity, kept apart on purpose:

  observed   what the body builds from its own sensors, in the GIVEN task frame.
  true       the TRUE tool_tip in the TRUE socket frame, from the body's privileged records,
             used only for the reward and the success criterion. Never observed.

Success needs three things on every cycle of a 0.2 s hold: the TRUE depth reaches the seat,
the plug axis is over the socket axis (TRUE lateral distance), and the plug presses on the
socket (f_n). An episode also ends if the tip wanders too far sideways from the socket axis,
or if the plug tilts too far from the GIVEN insertion axis.

Frames. BASE = the body's world frame. Socket frames have their origin at the centre of the
socket face, +z INTO the socket. TRUE = where the socket is; GIVEN = where the body is told it
is (TRUE plus a pose error); GIVEN is the task frame. Units: metres, radians, newtons, seconds.
"""

import math

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .. import contract as C
from ..bodies import make_body
from ..tasks.plug_socket import PLUG_TYPES, insertion_object, sample_clearance, sample_plug

DEFAULT_BODY = 'kinova_gen3_7dof'

# Episode randomisation.
START_HEIGHT_M = (0.030, 0.040)   # tip above the TRUE socket face, along TRUE -z
START_XY_M = 0.005                # tip offset in TRUE x and y, +-
START_YAW_DEG = 5.0               # tool about TRUE z, +-
START_TILT_DEG = 2.0              # tool about TRUE x and about TRUE y, each +-
TOOL_OFFSET_ERR_M = 0.001         # believed minus true tool offset, +-
EPISODE_S = 30.0

# Success and aborts. Success = all three success conditions (depth, lateral, force) true
# together on SEAT_HOLD_CYCLES consecutive cycles.
SEAT_TOL_M = 0.001                # TRUE depth >= seat - this, and ...
SUCCESS_LATERAL_M = 0.002         # ... TRUE tool_tip within this of the TRUE socket axis, and ...
SUCCESS_FN_MIN_N = 2.0            # ... f_n (GIVEN +z, positive = pressing) at least this ...
SEAT_HOLD_CYCLES = 200            # ... for this many consecutive cycles (0.2 s)
OVERLAP_ABORT_M = 0.0002          # plug-socket penetration that means the solver broke down
OFF_AXIS_ABORT_M = 0.020          # TRUE lateral distance beyond this ends the episode
# Force readings that cannot be real. In training run 2026-12-15_035511 the largest real impact
# in 2,820 episodes was 278 N (episode 802). Episode 635 read 8,480 N |F| (7,686 N of it
# sideways) on one 1 ms cycle: the contact solver broke down for a moment, the policy did not
# cause it. A step with such a reading ends the episode as 'sim_glitch', with no -50 abort
# penalty, so the policy is not punished for a simulator fault.
SIM_GLITCH_N = 1000.0             # [N] any |F| or f_n above this is not physical here

# Reward v1, per policy step. Written into each training run's config.json.
REWARD_VERSION = 'v1.3'
#
# Progress term: W_PROGRESS * (Phi_now - Phi_prev), with Phi from potential() worked out from
# the real tip position on every step, the step that ends the episode included. Over a whole
# episode the terms add up to W_PROGRESS * (Phi_end - Phi_start), so the policy is paid only
# for getting closer, and a policy that stands still gets exactly 0.
#
# Why not the usual discounted form W_PROGRESS * (gamma * Phi_now - Phi_prev) with Phi_now = 0
# at the end (reward v0): Phi is negative, so that form pays a small bonus on every step just
# for staying alive (+0.05 * |Phi| per step), and it pays back +W_PROGRESS * |Phi| on the step
# of every abort. A long training run learned to hover and collect both. The undiscounted form
# removes the bonus. The price: it is no longer the shaping form that is guaranteed to leave
# the best policy unchanged; we accept that.
W_PROGRESS = 5.0
# Peak force term: penalises the largest pressing force along the insertion axis in a step.
W_PEAK = 2.0
PEAK_FREE_N = 25.0               # f_n (along GIVEN +z, positive = pressing) above this is penalised
# Jamming terms: sideways force and tilting torque on the tool. Below a free level they cost
# nothing, so normal contact during insertion is not charged; above it the cost grows with the
# square of the excess.
W_JAM_F = 2.0
JAM_FREE_N = 15.0                # [N] ||Fx, Fy|| (TOOL frame) above this is penalised
W_JAM_TAU = 2.0
# [N.m] ||tx, ty|| (TOOL frame) above this is penalised. Picked as about the torque of the
# 15 N free sideways force on a lever of roughly 0.1 m; an approximate value, not a measured one.
JAM_FREE_NM = 1.5
# Caps on the force readings used by the peak and jamming terms. Each reading is cut down to
# its cap before the free level is taken off and the excess is squared, so one step can never
# cost more than a fixed amount: at most -3.125 for peak, -1.125 for jam force and -2.0 for
# jam torque.
# Why: the penalty grows with the square of the reading, so a single absurd reading can swamp
# everything else. In training run 2026-12-15_035511 (episode 635) the simulator reported
# 7,686 N sideways on one cycle; squared by the jam term, that gave a reward of about -147,000
# on a single step, and that one value spoiled the critic for the rest of the run. A reading
# above an abort limit already ends the episode with R_ABORT (-50), which is the price of
# going there, so the shaping terms stop growing at the abort limit. (Above SIM_GLITCH_N the
# reading is treated as a simulator fault instead: the episode ends as 'sim_glitch' with a
# terminal reward of 0, not R_ABORT.)
# The first two caps must stay equal to the adapter's abort limits (kForceOverloadN and
# kLateralOverloadN in kinova_lowlevel's LoopConstants.hpp); if either limit changes, change
# the cap with it.
PEAK_CAP_N = 50.0                 # [N] f_n, same as the overload abort
JAM_CAP_N = 30.0                  # [N] ||Fx, Fy|| (TOOL frame), same as the lateral abort
# [N.m] ||tx, ty|| (TOOL frame). There is no torque abort to match; at 3.5 N.m the torque term
# is -2.0 per cycle.
JAM_CAP_NM = 3.5
W_ROUGH = 0.05
W_TIME = 0.01
R_SUCCESS = 100.0
R_ABORT = -50.0
# Scales of the two terms of the progress potential (see potential()): 1 mm of sideways
# distance from the socket axis counts as much as 10 mm still to go in depth.
PHI_LATERAL_M = 0.01              # [m] TRUE lateral distance per unit of potential
PHI_DEPTH_M = 0.10                # [m] (seat - TRUE depth) per unit of potential
REWARD_SCALE_F = 20.0             # [N]
REWARD_SCALE_TAU = 2.0            # [N.m]

# Tilt of the plug: the angle between the tool's z axis and the GIVEN +z axis (the insertion
# direction the body was told), worked out from the rotation columns in the observation.
# Turning about GIVEN z (yaw) is not tilt and costs nothing.
# Why: in training run 2026-12-15_035511 the wx, wy commands tilted the plug with nothing to
# stop it. In the 50 saved force traces it passed 15 deg after a median of 1.6 s and touched
# the socket at a median of 44 deg; 647 episodes ended with the plug lying on the face
# (60-115 deg). The tool turns about the tip, so tilting moved the tip nowhere, changed no
# reward term, and the critic had no signal against it.
# Two regimes. In the air, tilt is free up to what the episode can start with, then costs more
# and more up to an abort. After the plug has first touched the socket, it may tilt much more,
# so the policy can lean a prong into its slot as a person would; the abort there still stops
# the plug lying on the face. Between the free level and the abort the cost grows with the
# square of the excess, reaching -W_TILT at the abort.
# [deg] Free tilt in the air. The TRUE socket axis is at most about 4.2 deg from the GIVEN axis
# (up to 3 deg about each of x and y, combined), so a plug lined up with the real socket is
# inside the free zone. The start (up to 2 deg per axis on top of that) can reach about 6 deg
# (2.5 % of resets at difficulty 1); that costs about -0.002 per step until the plug
# straightens.
TILT_FREE_AIR_DEG = 5.0
TILT_ABORT_AIR_DEG = 10.0         # [deg] above this in the air the episode ends as 'tilt'
TILT_FREE_CONTACT_DEG = 20.0      # [deg] after the first touch: room to tilt a prong into a slot
TILT_ABORT_CONTACT_DEG = 30.0     # [deg] after the first touch; still stops lying on the face
W_TILT = 0.05

TERMINATIONS = ('success', 'overload', 'lateral', 'hold', 'gap', 'nan', 'overlap', 'off_axis',
                'tilt', 'sim_glitch')

_CONTACT = C.PHASES.index('CONTACT')
_SEATED = C.PHASES.index('SEATED')


def seat_condition(tip_true, f_n, seat):
    """True when one control cycle meets all three success conditions.

    tip_true: TRUE tool_tip in the TRUE socket frame [m]. f_n [N]: force along GIVEN +z,
    positive = pressing, the same value the controller uses. seat: seat depth [m].
    """
    x, y, depth = tip_true
    # Lateral distance between the plug axis and the socket axis. tool_tip sits at x = y = 0
    # of the plug frame, and the socket origin is the centre of the socket face (not the
    # centre of its hole pattern). Every hole is cut at its prong's (x, y), so the two
    # centres line up exactly when the plug is seated, for every plug type.
    lateral = math.hypot(x, y)
    # Deep enough, over the socket axis, and pressing. A NaN f_n fails the last test.
    return (depth >= seat - SEAT_TOL_M and lateral <= SUCCESS_LATERAL_M
            and f_n >= SUCCESS_FN_MIN_N)


def potential(tip_true, seat):
    """Progress potential Phi; 0 is best, more negative is worse.

    tip_true: TRUE tool_tip in the TRUE socket frame [m]. seat: seat depth [m].
    Phi = -( lateral / PHI_LATERAL_M + (seat - depth) / PHI_DEPTH_M ): two separate terms
    added together, one for how far the tip is from the socket axis and one for how much
    depth is still to go. They are added rather than combined into one length, so getting
    deeper never hides a sideways error.

    The progress reward (see progress_reward()) pays the change in Phi from one step to the
    next, so it is a measure of where the tip is, not a reward in itself.
    """
    x, y, depth = tip_true
    return -(math.hypot(x, y) / PHI_LATERAL_M + (seat - depth) / PHI_DEPTH_M)


def progress_reward(phi_now, phi_prev):
    """Progress term of one policy step: W_PROGRESS * (Phi_now - Phi_prev).

    phi_now: Phi at the end of this step; phi_prev: Phi at the end of the previous step (or
    at reset). Both come from potential() on the real tip position, also on the step that ends
    the episode. Positive when the tip got closer, exactly 0 when it did not move.
    """
    return W_PROGRESS * (phi_now - phi_prev)


def _finite(values):
    """The finite entries of a sequence of numbers, as floats."""
    return [float(v) for v in values if math.isfinite(v)]


def peak_penalty(f_n_cycles):
    """Peak force term of one policy step (0 or negative).

    f_n_cycles: f_n [N] of each control cycle of the step, along GIVEN +z, positive = pressing.
    Takes the largest finite f_n of the step (0 if no cycle has a finite one) and cuts it down
    to PEAK_CAP_N; only the part above PEAK_FREE_N costs, growing with its square.
    """
    # Largest finite f_n of the step, then capped, so the term can never go below
    # -W_PEAK * ((PEAK_CAP_N - PEAK_FREE_N) / REWARD_SCALE_F)^2.
    peak = min(max(_finite(f_n_cycles), default=0.0), PEAK_CAP_N)
    return -W_PEAK * max(0.0, (peak - PEAK_FREE_N) / REWARD_SCALE_F) ** 2


def _mean_excess_sq(values, free, scale, cap):
    """Mean over the finite entries of max(0, (min(v, cap) - free) / scale)^2; 0 if none is
    finite."""
    vals = _finite(values)
    if not vals:
        return 0.0
    # Each value is cut down to the cap first, so one huge reading adds at most a fixed
    # amount to the mean.
    return sum(max(0.0, (min(v, cap) - free) / scale) ** 2 for v in vals) / len(vals)


def jam_force_penalty(F_lat_cycles):
    """Sideways-force term of one policy step (0 or negative).

    F_lat_cycles: ||Fx, Fy|| [N] of each control cycle of the step, TOOL frame. Each cycle's
    value is cut down to JAM_CAP_N, then costs max(0, (F_lat - JAM_FREE_N) / REWARD_SCALE_F)^2;
    the term is -W_JAM_F times the mean of that cost over the step's cycles. Cycles with a
    non-finite value are left out of the mean.
    """
    return -W_JAM_F * _mean_excess_sq(F_lat_cycles, JAM_FREE_N, REWARD_SCALE_F, JAM_CAP_N)


def jam_torque_penalty(tau_lat_cycles):
    """Tilting-torque term of one policy step (0 or negative).

    tau_lat_cycles: ||tx, ty|| [N.m] of each control cycle of the step, TOOL frame. Same shape
    as jam_force_penalty(), with JAM_CAP_NM, JAM_FREE_NM, REWARD_SCALE_TAU and W_JAM_TAU.
    """
    return -W_JAM_TAU * _mean_excess_sq(tau_lat_cycles, JAM_FREE_NM, REWARD_SCALE_TAU,
                                        JAM_CAP_NM)


def is_sim_glitch(F_cycles, f_n_cycles):
    """True when some control cycle of one policy step read a force no real contact could give.

    F_cycles: |F| [N] of each control cycle of the step, the size of the TOOL-frame force.
    f_n_cycles: f_n [N] of each control cycle, along GIVEN +z, positive = pressing.
    True if any finite value in either list is larger than SIM_GLITCH_N in size (either sign).
    Non-finite values are skipped here; the 'nan' abort deals with them.
    """
    return any(abs(v) > SIM_GLITCH_N for v in _finite(F_cycles) + _finite(f_n_cycles))


def tilt_deg_from_rot6(c0, c1):
    """Tilt of the tool [deg]: angle between the tool's z axis and GIVEN +z.

    c0, c1: columns 0 and 1 of R_given_tool, i.e. the tool's x and y axes written in the GIVEN
    frame (observation elements [21:24] and [24:27], physical units, before normalising).
    Any NaN in -> NaN out.
    """
    c0 = np.asarray(c0, dtype=float)
    c1 = np.asarray(c1, dtype=float)
    # The tool's z axis is x cross y, so the third column of R_given_tool is c0 x c1. Its
    # GIVEN-z component is the cosine of the tilt angle. Turning about GIVEN z (yaw) leaves
    # that component unchanged, so yaw does not count as tilt.
    z_component = float(np.cross(c0, c1)[2])
    if not math.isfinite(z_component):
        return float('nan')
    # The clip keeps rounding error (e.g. 1.0000000002) from making arccos return NaN.
    return math.degrees(math.acos(min(1.0, max(-1.0, z_component))))


def tilt_limits(touched):
    """(free level, abort level) of the tilt in degrees.

    touched: True once the plug has reached CONTACT at least once in the episode. Before that
    the air limits apply; from then on the wider contact limits.
    """
    if touched:
        return TILT_FREE_CONTACT_DEG, TILT_ABORT_CONTACT_DEG
    return TILT_FREE_AIR_DEG, TILT_ABORT_AIR_DEG


def tilt_penalty(tilt_deg, touched):
    """Tilt term of one policy step (0 or negative).

    tilt_deg: tilt at the end of the step [deg] (see tilt_deg_from_rot6). touched: see
    tilt_limits. Free up to the free level; above it -W_TILT * (excess / band)^2, where band is
    the gap between the free and the abort level, so the term reaches -W_TILT at the abort.
    Tilt above the abort level costs the same as the abort level (the abort itself is charged
    by the terminal reward). A non-finite tilt costs nothing; the 'nan' abort deals with it.
    """
    if not math.isfinite(tilt_deg):
        return 0.0
    free, abort = tilt_limits(touched)
    return -W_TILT * (max(0.0, min(tilt_deg, abort) - free) / (abort - free)) ** 2


def terminal_reward(reason):
    """One-off reward on the step that ends an episode, from its termination reason.

    reason: one of TERMINATIONS, or None while the episode goes on (a time-out also passes
    None, since it is not a termination). Success pays R_SUCCESS. A simulator glitch pays 0:
    the episode ends, but the policy is not charged for it. Every other reason is an abort and
    costs R_ABORT.
    """
    if reason == 'success':
        return R_SUCCESS
    if reason is None or reason == 'sim_glitch':
        return 0.0
    return R_ABORT


def _rot(axis, a):
    c, s = math.cos(a), math.sin(a)
    if axis == 'x':
        return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])
    if axis == 'y':
        return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


class InsertionEnv(gym.Env):
    """Plug insertion through the locked contract: 6 actions in, OBS_DIM observations out.

    reset() options override one episode's draw (every random number is still drawn, in the
    same order, so a seed means the same episode whatever is overridden):
      plug_type        one of PLUG_TYPES
      nominal_plug     True: mid-range dimensions instead of random ones
      clearance_m      hole minus prong size, per axis [m]
      kp               the body's reflex P gain [m/s per N]
      servo_tau_s      the body's joint servo time constant [s]: how far each joint lags
                       behind its command per unit joint speed
      start_height_m   tip above the TRUE face [m]
      aligned          True: no start x/y offset, yaw or tilt
      frame_error      False: GIVEN = the unshifted socket pose
      tool_offset_error_m  believed minus true tool offset [m]
      true_shift_xy_m  (dx, dy) [m]: the TRUE socket is moved this far in its own x, y after
                       the start is placed, while GIVEN stays on the unshifted pose
    """

    metadata = {'render_modes': []}

    def __init__(self, body=DEFAULT_BODY, models_dir=None, work_dir=None, pos_err_m=0.003,
                 yaw_err_deg=3.0, tilt_err_deg=3.0, episode_s=EPISODE_S):
        """body: a name in bodies.BODIES; models_dir and work_dir go to its backend.

        pos_err_m, yaw_err_deg, tilt_err_deg: GIVEN-frame error ranges, +-, uniform.
        pos_err_m in TRUE x and y; yaw_err_deg about z; tilt_err_deg about x and about y,
        each drawn independently. Each range is multiplied by the difficulty (see
        set_difficulty), which is 1.0 unless changed, so by default the ranges are as given.
        """
        super().__init__()
        self.body = make_body(body, models_dir=models_dir, work_dir=work_dir)
        self.pos_err_m = float(pos_err_m)
        self.yaw_err_deg = float(yaw_err_deg)
        self.tilt_err_deg = float(tilt_err_deg)
        # Scale of the GIVEN-frame error, 0 (none) .. 1 (full ranges). Only a curriculum
        # changes it; nothing else in the episode draw depends on it.
        self.difficulty = 1.0
        self.episode_cycles = int(round(episode_s / self.body.dt_s))
        # Per-cycle force trace (see set_force_trace). None while recording is off, so an
        # env that never records keeps no per-cycle data at all.
        self._trace = None
        self._trace_n = 0

        self.action_space = spaces.Box(-1.0, 1.0, shape=(C.ACTION_DIM,), dtype=np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(C.OBS_DIM,), dtype=np.float32)

    # ── episode set-up ──────────────────────────────────────────────────────

    def set_difficulty(self, d):
        """Scale of the GIVEN-frame error draws, 0 (none) .. 1 (full ranges); used from the
        next reset. A method rather than a plain attribute, so a training library can call it
        through its vectorised-env wrapper."""
        d = float(d)
        if not (math.isfinite(d) and 0.0 <= d <= 1.0):
            raise ValueError(f'insertion_env: difficulty {d} is not in [0, 1]')
        self.difficulty = d

    def set_force_trace(self, on):
        """Turn the per-cycle force trace on or off; takes effect from the next cycle.

        While on, every control cycle writes one row (see _trace_row) into arrays that are
        allocated once, here, and reused for every episode. The step that ends an episode
        then puts a copy of that episode's rows in info['force_trace']. While off, nothing is
        stored per cycle and no trace is attached. A method rather than a plain attribute, so
        a training library can call it through its vectorised-env wrapper.
        """
        if not on:
            self._trace = None
            return
        if self._trace is None:
            # Room for a whole episode plus one extra policy step, since the time limit is
            # checked only at the end of a step. _trace_row grows the arrays if ever needed.
            cap = self.episode_cycles + int(round(self.body.policy_period_s / self.body.dt_s))
            self._trace = self._new_trace(cap)
            self._trace_n = 0

    @staticmethod
    def _new_trace(cap):
        """Empty trace arrays with room for `cap` cycles."""
        return dict(
            wrench_tool=np.full((cap, 6), np.nan),    # Fx Fy Fz [N], tx ty tz [N.m], TOOL frame
            f_n=np.full(cap, np.nan),                 # [N] along GIVEN +z, positive = pressing
            twist_cmd_task=np.full((cap, 6), np.nan), # vx vy vz [m/s], wx wy wz [rad/s], TASK
            phase=np.zeros(cap, dtype=np.int8),       # PhaseDetector phase, index into PHASES
            true_lateral_m=np.full(cap, np.nan),      # TRUE tip distance from the socket axis
            true_depth_m=np.full(cap, np.nan),        # TRUE tip depth, + = into the socket
            in_contact=np.zeros(cap, dtype=bool),     # ControlCycle's contact switch
        )

    def _trace_row(self, rec, tip_true):
        """Write one control cycle into the trace. Only called while the trace is on."""
        i = self._trace_n
        cap = len(self._trace['f_n'])
        if i >= cap:
            # Out of room: copy everything into arrays twice the size.
            bigger = self._new_trace(2 * cap)
            for key, arr in self._trace.items():
                bigger[key][:cap] = arr
            self._trace = bigger
        t = self._trace
        t['wrench_tool'][i] = rec.wrench_tool
        t['f_n'][i] = rec.f_n
        # The commanded twist is an optional record field: a body that does not report it
        # leaves NaN in the trace.
        twist = getattr(rec, 'twist_cmd_task', None)
        t['twist_cmd_task'][i] = np.nan if twist is None else twist
        t['phase'][i] = int(rec.phase)
        t['true_lateral_m'][i] = math.hypot(tip_true[0], tip_true[1])
        t['true_depth_m'][i] = tip_true[2]
        t['in_contact'][i] = bool(rec.in_contact)
        self._trace_n = i + 1

    def _draw(self, options):
        """Every random number of the task's episode draw, in a fixed order, then the overrides."""
        rng = self.np_random
        o = dict(options or {})
        # The GIVEN-frame error draws below are drawn at full range and then multiplied by d:
        # the same as drawing from the range times d, and it keeps every draw in the same
        # order, so a seed gives the same plug, start pose and gains at every difficulty.
        d = self.difficulty
        plug_type = PLUG_TYPES[rng.integers(len(PLUG_TYPES))]
        plug_type = o.get('plug_type', plug_type)
        plug = sample_plug(rng, plug_type, nominal=bool(o.get('nominal_plug', False)))
        ep = dict(
            plug=plug,
            clearance_m=sample_clearance(rng),
            start_height_m=float(rng.uniform(*START_HEIGHT_M)),
            start_xy_m=rng.uniform(-START_XY_M, START_XY_M, 2),
            start_yaw_rad=math.radians(rng.uniform(-START_YAW_DEG, START_YAW_DEG)),
            start_tilt_rad=np.radians(rng.uniform(-START_TILT_DEG, START_TILT_DEG, 2)),
            frame_pos_err_m=d * rng.uniform(-self.pos_err_m, self.pos_err_m, 2),
            frame_yaw_err_rad=d * math.radians(rng.uniform(-self.yaw_err_deg, self.yaw_err_deg)),
            frame_tilt_err_rad=d * np.radians(rng.uniform(-self.tilt_err_deg, self.tilt_err_deg,
                                                          2)),
            tool_offset_error_m=float(rng.uniform(-TOOL_OFFSET_ERR_M, TOOL_OFFSET_ERR_M)),
            true_shift_xy_m=np.zeros(2),
            difficulty=d,
        )
        for key in ('clearance_m', 'start_height_m', 'tool_offset_error_m'):
            if key in o:
                ep[key] = float(o[key])
        if o.get('aligned', False):
            ep['start_xy_m'] = np.zeros(2)
            ep['start_yaw_rad'] = 0.0
            ep['start_tilt_rad'] = np.zeros(2)
        if o.get('frame_error', True) is False:
            ep['frame_pos_err_m'] = np.zeros(2)
            ep['frame_yaw_err_rad'] = 0.0
            ep['frame_tilt_err_rad'] = np.zeros(2)
        if 'true_shift_xy_m' in o:
            ep['true_shift_xy_m'] = np.asarray(o['true_shift_xy_m'], dtype=float)
        unknown = set(o) - {'plug_type', 'nominal_plug', 'clearance_m', 'kp', 'servo_tau_s',
                            'start_height_m', 'aligned', 'frame_error', 'tool_offset_error_m',
                            'true_shift_xy_m'}
        if unknown:
            raise ValueError(f'insertion_env: unknown reset options {sorted(unknown)}')
        return ep

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        ep = self._draw(options)
        plug = ep['plug']
        obj = insertion_object(plug, ep['clearance_m'])
        p_tip, R_tool = self.body.settled_tip(obj)

        # Unshifted socket pose S0 from the start draw: the tool, seen from S0, is turned by
        # yaw then tilt and sits at (dx, dy, -h).
        R_s0_tool = (_rot('z', ep['start_yaw_rad']) @ _rot('x', ep['start_tilt_rad'][0])
                     @ _rot('y', ep['start_tilt_rad'][1]))
        R0 = R_tool @ R_s0_tool.T
        dx, dy = ep['start_xy_m']
        o0 = p_tip - R0 @ np.array([dx, dy, -ep['start_height_m']])

        sx, sy = ep['true_shift_xy_m']
        self.R_true = R0
        self.o_true = o0 + R0 @ np.array([sx, sy, 0.0])
        ex, ey = ep['frame_pos_err_m']
        R_err = (_rot('z', ep['frame_yaw_err_rad']) @ _rot('x', ep['frame_tilt_err_rad'][0])
                 @ _rot('y', ep['frame_tilt_err_rad'][1]))
        self.R_given = R0 @ R_err
        self.o_given = o0 + R0 @ np.array([ex, ey, 0.0])

        # The reflex gain and the servo time constant are drawn by the body, not here. If the
        # caller gave either one as a reset option, pass it on so the body uses it instead of
        # its own draw; None means "use the draw".
        kp_gain = (options or {}).get('kp')
        servo_tau_s = (options or {}).get('servo_tau_s')
        res = self.body.reset(obj, (self.o_true, self.R_true), (self.o_given, self.R_given),
                              ep['tool_offset_error_m'], OVERLAP_ABORT_M, self.np_random,
                              kp_gain=kp_gain, servo_tau_s=servo_tau_s)

        self.ep = ep
        self.plug = plug
        self.seat = plug.seat_depth
        self.k = 0
        self.steps = 0
        self.seat_run = 0
        self.a_prev = None
        self.sum_f_des = 0.0
        self.peak_f_n = 0.0
        self.peak_F = 0.0
        self.peak_F_lat = 0.0            # largest ||Fx, Fy||, TOOL frame, this episode [N]
        # Sum and count of the finite f_n of the cycles in CONTACT or a later phase, for the
        # episode's mean pressing force in contact.
        self.fn_contact_sum = 0.0
        self.fn_contact_n = 0
        self._trace_n = 0                # the trace (if on) starts again with this episode
        self.disagree = 0
        self.term_totals = {}
        rec = res.cycles[-1]
        # Episode-summary values, started from the reset record and updated every step.
        self.max_phase = int(rec.phase)
        self.final_lateral_m = self._lateral(rec.tip_base)
        self.final_f_n = rec.f_n
        # Tilt at reset counts toward the episode's largest tilt. A NaN tilt is not kept, so
        # the largest stays a number (NaN only if no step ever has a finite tilt).
        tilt = self._tilt(res.obs)
        self.final_tilt_deg = tilt
        self.max_tilt_deg = tilt
        self.phi_prev = self._phi(rec.tip_base)
        obs = C.normalize(res.obs)
        return obs, self._step_info(self._true_depth(rec.tip_base), rec.believed_depth_m,
                                    rec.phase, {}, None)

    # ── helpers ─────────────────────────────────────────────────────────────

    def _true_tip(self, tip_base):
        """TRUE tool_tip in the TRUE socket frame [m]; z is the TRUE depth."""
        return self.R_true.T @ (tip_base - self.o_true)

    def _true_depth(self, tip_base):
        return float(self._true_tip(tip_base)[2])

    def _lateral(self, tip_base):
        """TRUE distance [m] of tool_tip from the TRUE socket axis, in the socket's x-y plane."""
        x, y, _ = self._true_tip(tip_base)
        return math.hypot(x, y)

    def _phi(self, tip_base):
        """Progress potential of one cycle's tip position (see potential())."""
        return float(potential(self._true_tip(tip_base), self.seat))

    @staticmethod
    def _tilt(obs_physical):
        """Tilt [deg] from an observation in physical units (before C.normalize)."""
        rot6 = np.asarray(obs_physical, dtype=float)[C.ROT6]
        return tilt_deg_from_rot6(rot6[:3], rot6[3:])

    def _note_tilt(self, tilt):
        """Keep the episode's last and largest tilt; a NaN tilt leaves the largest as it is."""
        self.final_tilt_deg = tilt
        if math.isfinite(tilt) and not (tilt <= self.max_tilt_deg):
            # 'not (tilt <= max)' is also true when the stored max is still NaN.
            self.max_tilt_deg = tilt

    def _step_info(self, true_depth, believed_depth, phase, terms, reason):
        return dict(reward_terms=terms, true_depth_m=true_depth, believed_depth_m=believed_depth,
                    phase=int(phase), termination=reason)

    def _seat_check(self, rec):
        """Per-cycle success check, run by the body on every cycle.

        Counts consecutive cycles that meet all three success conditions; any cycle that
        misses one of them starts the count again from zero.
        """
        ok = seat_condition(self._true_tip(rec.tip_base), rec.f_n, self.seat)
        self.seat_run = self.seat_run + 1 if ok else 0
        return self.seat_run >= SEAT_HOLD_CYCLES

    # ── policy step ─────────────────────────────────────────────────────────

    def step(self, action):
        a, cmd = C.action_to_command(action)
        f_des = cmd[0]
        res = self.body.step(cmd, stop=self._seat_check)
        reason = res.abort if res.abort is not None else ('success' if res.stopped else None)

        peak_F = 0.0                     # largest |F| in this step, for logging only [N]
        # Per-cycle values of this step, for the peak and jamming reward terms and the
        # simulator-glitch check.
        F_cycles = []                    # |F| [N], size of the TOOL-frame force
        f_n_cycles = []                  # f_n [N], along GIVEN +z, positive = pressing
        F_lat_cycles = []                # ||Fx, Fy|| [N], TOOL frame
        tau_lat_cycles = []              # ||tx, ty|| [N.m], TOOL frame
        max_lat = 0.0                    # largest TRUE lateral distance in this step [m]
        for rec in res.cycles:
            tip_true = self._true_tip(rec.tip_base)
            max_lat = max(max_lat, math.hypot(tip_true[0], tip_true[1]))
            self.max_phase = max(self.max_phase, int(rec.phase))
            w = rec.wrench_tool
            self.k += 1
            F = float(np.linalg.norm(w[:3]))
            peak_F = max(peak_F, F)
            # Sideways force on the tool (TOOL frame x-y), used by the jamming term and
            # logged as the episode's peak.
            F_lat = float(np.hypot(w[0], w[1]))
            self.peak_F_lat = max(self.peak_F_lat, F_lat)
            if self._trace is not None:
                self._trace_row(rec, tip_true)
            F_cycles.append(F)
            f_n_cycles.append(rec.f_n)
            F_lat_cycles.append(F_lat)
            tau_lat_cycles.append(float(np.hypot(w[3], w[4])))
            # Pressing force while in contact, for the episode's mean_fn_contact_N.
            if rec.phase >= _CONTACT and math.isfinite(rec.f_n):
                self.fn_contact_sum += rec.f_n
                self.fn_contact_n += 1
            self.peak_f_n = max(self.peak_f_n, rec.f_n) if math.isfinite(rec.f_n) else self.peak_f_n
        last = res.cycles[-1]
        true_depth = self._true_depth(last.tip_base)
        believed_depth = last.believed_depth_m
        self.final_lateral_m = self._lateral(last.tip_base)
        self.final_f_n = last.f_n

        # Has the plug touched the socket at any point in this episode (this step included)?
        # Latched for the episode on purpose, rather than read from the current phase: the
        # PhaseDetector drops back to APPROACH when contact is lost, and a tilted plug's contact
        # flickers on and off. A switch on the current phase would put a plug that lifts off
        # for a moment straight back under the tighter air limit and abort it.
        touched = self.max_phase >= _CONTACT
        # Tilt of the tool against GIVEN +z at the end of this step, once per step, from the
        # observation in physical units (before normalising).
        tilt = self._tilt(res.obs)
        self._note_tilt(tilt)

        # Off-axis abort: the tip went too far sideways from the socket axis on some cycle of
        # this step. The body cannot stop part-way through a step for it, so the step runs to
        # its end first. A body abort or a success on this step takes precedence.
        if reason is None and max_lat > OFF_AXIS_ABORT_M:
            reason = 'off_axis'

        # Tilt abort: the plug is tilted past the abort level of its regime (air or touched).
        # Checked on the end of the step only. A body abort, a success or an off-axis abort on
        # this step takes precedence. A NaN tilt fails the comparison and is left to the 'nan'
        # abort below.
        if reason is None and tilt > tilt_limits(touched)[1]:
            reason = 'tilt'

        # Simulator glitch: some cycle of this step read a force no real contact could give.
        # It replaces any other reason on this step, a body abort or a success included,
        # because nothing measured on this step can be trusted. The episode still ends (so
        # the learner does not look past this step), but without the abort penalty.
        if is_sim_glitch(F_cycles, f_n_cycles):
            reason = 'sim_glitch'

        self.steps += 1
        self.sum_f_des += f_des
        self.peak_F = max(self.peak_F, peak_F)

        terminated = reason is not None
        truncated = (not terminated) and self.k >= self.episode_cycles

        # Reward v1. Phi comes from the real tip position on every step, the last one included
        # (see the comment above W_PROGRESS).
        phi_now = self._phi(last.tip_base)
        terms = {
            'progress': progress_reward(phi_now, self.phi_prev),
            'peak': peak_penalty(f_n_cycles),
            'jam_force': jam_force_penalty(F_lat_cycles),
            'jam_torque': jam_torque_penalty(tau_lat_cycles),
            'tilt': tilt_penalty(tilt, touched),
            'roughness': 0.0 if self.a_prev is None
            else -W_ROUGH * float(np.sum((a - self.a_prev) ** 2)),
            'time': -W_TIME,
            'terminal': terminal_reward(reason),
        }
        for key, v in terms.items():
            if not math.isfinite(v):
                terms[key] = 0.0         # a NaN step is scored by its terminal alone
        reward = float(sum(terms.values()))
        for key, v in terms.items():
            self.term_totals[key] = self.term_totals.get(key, 0.0) + v
        self.phi_prev = phi_now
        self.a_prev = a

        believed_seated = last.phase == _SEATED
        true_seated = self.seat_run >= SEAT_HOLD_CYCLES
        if believed_seated != true_seated:
            self.disagree += 1

        obs = C.normalize(res.obs)
        if not np.all(np.isfinite(obs)):
            obs = np.nan_to_num(obs, nan=0.0, posinf=0.0, neginf=0.0)
            if not terminated:
                reason, terminated, truncated = 'nan', True, False
        info = self._step_info(true_depth, believed_depth, last.phase, terms, reason)
        if terminated or truncated:
            info['episode_summary'] = self._episode_summary(
                reason if terminated else 'time_limit', true_depth, believed_depth)
            # With the trace on, hand over a copy of this episode's rows; the arrays
            # themselves are reused by the next episode.
            if self._trace is not None:
                info['force_trace'] = {key: arr[:self._trace_n].copy()
                                       for key, arr in self._trace.items()}
        return obs, reward, terminated, truncated, info

    def _episode_summary(self, reason, true_depth, believed_depth):
        return dict(
            plug_type=self.plug.plug_type, clearance_m=self.ep['clearance_m'], kp=self.body.kp,
            servo_tau_s=self.body.servo_tau_s,
            tool_offset_true_m=self.body.tool_offset_true,
            tool_offset_believed_m=self.body.tool_offset_believed,
            termination=reason, true_depth_m=true_depth, believed_depth_m=believed_depth,
            seat_m=self.seat, mean_f_des_N=self.sum_f_des / self.steps,
            # Mean f_n over the cycles in CONTACT or a later phase; NaN if the episode never
            # reached contact.
            mean_fn_contact_N=(self.fn_contact_sum / self.fn_contact_n if self.fn_contact_n
                               else float('nan')),
            peak_f_n_N=self.peak_f_n, peak_F_N=self.peak_F, peak_F_lat_N=self.peak_F_lat,
            length_steps=self.steps,
            length_s=self.k * self.body.dt_s, seated_disagree_steps=self.disagree,
            max_phase=self.max_phase, final_lateral_mm=self.final_lateral_m * 1e3,
            final_fn_N=self.final_f_n,
            # Tilt of the tool against GIVEN +z [deg]: the largest over the episode (reset
            # included) and the last one. touched: the plug reached CONTACT at least once.
            max_tilt_deg=self.max_tilt_deg, final_tilt_deg=self.final_tilt_deg,
            touched=bool(self.max_phase >= _CONTACT),
            difficulty=self.ep['difficulty'],
            reward_totals=dict(self.term_totals),
            interventions=self.body.interventions())

    def close(self):
        self.body.close()
        super().close()
