"""Scripted baselines (teachers) on the insertion environment.

Hand-written policies, no learning. Both only see the observation, so they only know the GIVEN
frame: they aim at where the body was told the socket is, not where the socket really is. Their
success rate is the bar a policy that uses force has to beat.

--teacher centering (default; centering_action)
  On every policy step it steers the tool tip toward the GIVEN socket axis and presses down
  with a constant force:
    vx, vy = -K * (tip x, y in the GIVEN task frame), clipped to the action range
    f_des  = F_DES
    wx, wy, wz = 0 (no orientation correction)

--teacher align (AlignTeacher)
  Why it exists: the centering teacher never turns the plug. In baseline B (no frame error)
  33 of 100 episodes sat centred on the socket face for the full 30 s and never went in;
  22 of them started with the plug turned 2.5 deg or more about the socket axis (yaw), 18 of
  those were nema3. A nema plug only enters inside a narrow yaw window: about 1-4 deg for
  nema3 and 2-7 deg for nema2, over 0.5-1.5 mm clearance. With frame error on, the yaw the
  body is told is itself off by up to 3 deg, so the last few degrees have to be found by feel.
  The centering teacher's other big failure, 32 'lateral' aborts, came from it still pushing
  sideways while the plug was stuck part-way in the hole: the blocked sideways command winds
  up the joint targets until the sideways force trips the limit.
  So this teacher works in these stages, centring the tip and holding the tilt in all of them:
    DESCEND  come down at a set speed (fast while far, slow in the last 5 mm), measured from
             the observation, while turning the yaw and the tilt to zero
    HOLD     only if not yet lined up 5 mm above the face: stop and finish lining up (max 3 s)
    SEARCH   on the face: if the plug does not drop in, slide in a spiral around the touch
             point, then sweep the yaw. If only the long nema3 ground pin drops in (a partial
             drop), search again from there with a small spiral and a small yaw sweep.
    INSERT   once the body reports INSERT: stop all sideways and yaw commands, press harder
  Only the body's INSERT phase counts as entry. A depth gain on its own does not: on nema3
  the ground pin can drop in by its lead (longest minus shortest prong) while the blades still
  stand on the face.

Outputs, all in --out-dir (default ~/kinova_learning/runs/baseline/<timestamp>_<tag>):
  config.json    arguments, the teacher and its gains, git SHAs of both repos
  episodes.csv   one row per seed: outcome, and the errors drawn for that episode

Run with the same environment as training (ROS and kinova-adapter sourced):
  PYTHONPATH=src:$PYTHONPATH KINOVA_SIM_MODELS_DIR=$KA/install/kinova_sim/share/kinova_sim/models \\
    ~/venvs/kinova_sim/bin/python scripts/baseline_centering.py --frame-error on --teacher align
"""

# Standard-library modules: command-line parsing, file output, timing and running git.
import argparse
import collections
import csv
import datetime
import json
import math
import os
import subprocess
import sys

import numpy as np

# This package: the observation/action contract, the list of bodies, and the environment.
from portable_force_skill import contract as C
from portable_force_skill.bodies import BODIES
from portable_force_skill.envs.insertion import InsertionEnv, tilt_deg_from_rot6

# The root folder of this repository (one level above scripts/). Used to record its git state.
REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Centering gain [1/s]: commanded sideways speed per metre of tip offset. At 5 /s the command
# reaches the 0.03 m/s action limit at 6 mm of offset, and the offset shrinks with a time
# constant of 0.2 s (about 6 policy steps), slow enough not to overshoot between steps.
K = 5.0
# Constant force command [N]. Before contact the descent speed is kp * f_des, so 8 N gives
# 2.4-8 mm/s over the drawn kp range: the 30-40 mm descent fits well inside the 30 s limit.
# Once seated, 8 N is well above the 2 N success threshold and below the 25 N peak penalty.
F_DES = 8.0

# Bins of the GIVEN-frame position error magnitude [mm] for the success-rate printout.
# The last bin catches draws where the x/y error together exceed 3 mm.
ERR_BINS_MM = ((0.0, 1.0), (1.0, 2.0), (2.0, 3.0), (3.0, math.inf))

# ── AlignTeacher constants ──────────────────────────────────────────────────
# Yaw gain [1/s]: commanded turn rate about GIVEN z per radian of yaw. 2 /s closes the yaw with
# a time constant of 0.5 s (15 policy steps), far from overshooting between steps.
K_YAW = 2.0
# Tilt gain [1/s]: commanded turn rate per radian of tilt, turning tool z back to GIVEN +z.
# Same reasoning as K_YAW.
K_TILT = 2.0
# Largest turn rate the yaw and tilt corrections may command [rad/s]. Slow, so the joints
# follow closely and the plug does not swing about.
W_ALIGN_MAX = 0.1
# Lined up means: yaw below this [deg] ...
ALIGN_YAW_DEG = 0.5
# ... and the tip within this of the GIVEN axis [m] ...
ALIGN_LATERAL_M = 0.0003
# ... and the tilt below this [deg].
ALIGN_TILT_DEG = 0.5

# Descent speed targets [m/s], along GIVEN +z: fast while the tip is more than 5 mm above the
# face, slow for the last 5 mm, so the plug lands gently (the landing force peak grows by
# about 4.4 N per mm/s of landing speed).
V_FAST = 0.006
V_SLOW = 0.0025
# Depth [m] (GIVEN z, negative above the face) where the slow speed and the HOLD check start.
Z_SLOW = -0.005
# Speed feedback [N per m/s, per policy step]: each step the force command grows by this times
# (target speed - measured speed). Before contact the body descends at kp * f_des, kp in
# 0.0003-0.001 m/s per N, so one step closes 9-30 % of the speed error: it settles in about
# 3-11 steps and does not overshoot. 6 mm/s at the lowest kp needs exactly the 20 N maximum.
K_FV = 300.0
# Force command [N] the speed feedback starts from at the top of the descent.
F_START = 5.0
# HOLD (5 mm above the face, not yet lined up) gives up after this long [s] and the descent
# goes on anyway, so a start it cannot line up fully still gets a try.
HOLD_MAX_S = 3.0

# Force command while searching on the face [N]. Gentle, so the plug can still slide and turn.
# It is set the moment the phase first reads CONTACT, whatever the speed feedback had reached.
F_SEARCH = 5.0
# Force command once the body reports INSERT [N], to push the plug to the seat.
F_INSERT = 8.0
# After a touch (or a partial drop), wait this long [s] for the plug to drop in before moving.
# Also: a falling plug counts as stopped once its depth has not grown for this long.
SEARCH_WAIT_S = 0.3
# Depth gain since the touch [m] that means the plug is falling into something: the search
# stops sliding and turning, and waits.
CATCH_M = 0.0002
# Depth gain [m] that still counts as falling: a deeper reading than the deepest so far by more
# than this restarts the SEARCH_WAIT_S "has it stopped" timer.
SETTLE_M = 0.00005
# Depth gain since the touch [m] that, once the plug has stopped falling without the body
# reporting INSERT, counts as a partial drop: on nema3 the long ground pin has gone in, the
# blades stand on the face. Smaller stops (a dip at a hole edge) just resume the search.
PARTIAL_DROP_M = 0.0005

# Archimedean spiral in GIVEN x, y around the touch point: radius = pitch * turns.
# Pitch 0.5 mm = the tightest clearance (hole minus prong), so neighbouring loops pass within
# 0.25 mm of every point, the per-side play of the tightest hole.
SPIRAL_PITCH_M = 0.0005
# Largest radius [m]: 4.5 mm covers the GIVEN position error (up to 3 mm in x and in y, 4.24 mm
# corner to centre) plus the measured-vs-true tip offset (about 0.35 mm).
SPIRAL_R_MAX_M = 0.0045
# Largest radius after a partial drop [m]: the ground pin is in its hole, so the plug can only
# move within that hole's play: 0.35 mm offset plus the largest per-side clearance (0.75 mm).
SPIRAL_R_PARTIAL_M = 0.001
# Path speed along the spiral [m/s], constant. Path length out to radius R is about
# pi * R^2 / pitch: to 4.5 mm that is pi * 4.5^2 / 0.5 = 127 mm, so 15.9 s at 8 mm/s,
# 21.2 s at 6 mm/s and 31.8 s at 4 mm/s; to 1.0 mm (after a partial drop) 6.3 mm, about 1 s.
# Time budget, worst case: 35 mm at 6 mm/s (5.8 s) + 5 mm at 2.5 mm/s (2 s) + HOLD (up to
# 3 s) + wait (0.3 s) = 11.1 s before the spiral, leaving 18.9 s: at 6 mm/s that reaches about
# 4.2 mm, the GIVEN-error corner; the full 4.5 mm only when the descent is quicker. 6 mm/s
# was chosen from trials on seeds 0-99 with full GIVEN-frame error: 4, 6 and 8 mm/s seated
# 39, 43 and 41 (no frame error: 98, 97, 90), with 11, 16 and 30 lateral/overload aborts.
V_SPIRAL = 0.006

# Turn rate of the yaw sweep [rad/s] while searching on the face.
SWEEP_WZ = 0.05
# The sweep turns back and forth between the yaw at touch minus and plus this [deg].
SWEEP_HALF_DEG = 4.0
# After a partial drop the ground pin sits 10-13 mm from the plug centre, so every degree of
# yaw pushes it about 0.2 mm sideways: sweep only this far either side of the drop yaw [deg].
SWEEP_HALF_PARTIAL_DEG = 1.0
# Sideways force [N] (TOOL frame, newest wrench sample) above which the search stops all
# sideways and yaw commands for that step, so a stuck plug does not wind up the joints.
JAM_STOP_N = 15.0

# Landing force peak for the episode log: the largest f_n over this long [s] after the first
# control cycle in contact.
LANDING_WINDOW_S = 0.2

# Phase indices from the contract, for reading the observation's one-hot.
_CONTACT = C.PHASES.index('CONTACT')
_INSERT = C.PHASES.index('INSERT')


# Reads the command-line options.
def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    # 'off' passes the env's reset option that makes GIVEN = the TRUE socket pose; every
    # other draw stays fully random either way.
    p.add_argument('--frame-error', choices=('on', 'off'), default='on')
    # Which scripted policy plays the episodes; centering by default, so earlier baselines
    # reproduce with the same command.
    p.add_argument('--teacher', choices=('centering', 'align'), default='centering')
    # Short name added to the output folder; by default A with frame error, B without, with
    # '_align' added for the align teacher.
    p.add_argument('--tag', default=None,
                   help='default A (frame error on) or B (off), plus _align for --teacher align')
    # Number of episodes; the seeds are 0 .. seeds-1.
    p.add_argument('--seeds', type=int, default=100)
    p.add_argument('--out-dir', default=None,
                   help='default ~/kinova_learning/runs/baseline/<timestamp>_<tag>')
    p.add_argument('--body', default='kinova_gen3_7dof', choices=sorted(BODIES))
    p.add_argument('--models-dir', default=os.environ.get('KINOVA_SIM_MODELS_DIR'))
    return p.parse_args()


# Records which version of the code produced the run: commit SHA and whether there were
# uncommitted changes. Returns None outside a git repository. Same as in train_sac.py.
def git_state(path):
    def git(*a):
        return subprocess.run(['git', '-C', path, *a], capture_output=True, text=True,
                              check=True).stdout.strip()
    try:
        return dict(root=git('rev-parse', '--show-toplevel'), sha=git('rev-parse', 'HEAD'),
                    dirty=bool(git('status', '--porcelain')))
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


# The scripted policy: one action in [-1, 1]^6 from one normalised observation.
def centering_action(obs):
    # Tip x and y in the GIVEN task frame [m], undoing the observation scale.
    x, y = np.asarray(obs[C.POS][:2], dtype=float) * C.POS_SCALE[:2]
    a = np.zeros(C.ACTION_DIM, dtype=np.float32)
    # f_des: the action maps -1..1 to 0..F_DES_MAX.
    a[0] = 2.0 * F_DES / C.F_DES_MAX - 1.0
    # vx, vy: move against the offset. A positive vx moves the tip toward +x of the same
    # frame the position is in, so the minus sign steers toward the axis.
    a[1] = np.clip(-K * x / C.V_TAN_MAX, -1.0, 1.0)
    a[2] = np.clip(-K * y / C.V_TAN_MAX, -1.0, 1.0)
    # wx, wy, wz stay 0: no orientation correction.
    return a


# Point on the Archimedean spiral at angle theta [rad]: (x, y) [m] from the spiral centre.
# The radius grows by one pitch per full turn: r = pitch * theta / (2 pi).
def spiral_point(theta, pitch=SPIRAL_PITCH_M):
    r = pitch * theta / (2.0 * math.pi)
    return np.array([r * math.cos(theta), r * math.sin(theta)])


# Velocity [m/s] along the spiral at angle theta when theta grows at theta_dot [rad/s]: the
# time derivative of spiral_point, used as the feedforward part of the slide command.
def spiral_velocity(theta, theta_dot, pitch=SPIRAL_PITCH_M):
    b = pitch / (2.0 * math.pi)
    return theta_dot * b * np.array([math.cos(theta) - theta * math.sin(theta),
                                     math.sin(theta) + theta * math.cos(theta)])


# Angle step [rad] that moves the spiral point by `speed * dt` along the path. The path
# speed at angle theta is theta_dot * sqrt(b^2 + r^2), b = pitch / (2 pi), so the angle
# step shrinks as the radius grows and the path speed stays constant.
def spiral_angle_step(theta, speed, dt, pitch=SPIRAL_PITCH_M):
    b = pitch / (2.0 * math.pi)
    r = b * theta
    return speed * dt / math.hypot(b, r)


# The align teacher: lines up yaw and tilt while descending at a set speed, then searches by
# feel on the socket face (spiral slide, then yaw sweep). It keeps some memory (its stage, the
# speed feedback's force, the search centre and progress), so it is a class: reset() at the
# start of every episode, then act(obs) once per policy step. It reads nothing but the
# observation it is given.
class AlignTeacher:
    STAGES = ('DESCEND', 'HOLD', 'SEARCH', 'INSERT')

    def __init__(self):
        self.reset()

    # Forgets everything from the last episode.
    def reset(self):
        self.stage = 'DESCEND'
        self.t = 0.0                 # time since the episode started [s], one period per act()
        self.f_speed = F_START       # force command of the speed feedback [N]
        self.slow = False            # has the tip passed Z_SLOW (slow speed from then on)?
        self.held = False            # has the HOLD check run (it runs once per episode)?
        self.t_hold = None           # time HOLD started [s]
        self.catches = 0             # times the search saw the plug start to fall
        self.partial_drops = 0       # partial drops (ground pin in, blades on the face)
        self._new_search(None, None, None, None, partial=False)

    # Starts a search (after the first touch, or again after a partial drop) from the current
    # measured tip (x, y, z [m], GIVEN) and yaw [rad].
    def _new_search(self, x, y, z, yaw, partial):
        self.centre = None if x is None else np.array([x, y])   # spiral centre [m], GIVEN
        self.z0 = z                  # depth at the start of this search [m]
        self.yaw_hold = yaw          # yaw held during the search [rad]
        self.t_search = self.t       # time this search started [s]
        self.partial = partial       # True after a partial drop: small spiral and sweep
        self.sub = 'WAIT'            # WAIT -> SPIRAL -> SWEEP, or FALL while the plug drops
        self.sub_before_fall = 'WAIT'  # the sub-stage a FALL returns to after a small dip
        self.theta = 0.0             # spiral angle [rad]
        self.sweep_dir = 1.0         # +1 turns toward +yaw, -1 toward -yaw
        self.z_deep = z              # deepest depth seen while falling [m]
        self.t_deep = self.t         # time that depth was reached [s]

    # Constants of this teacher, for config.json.
    @staticmethod
    def constants():
        return dict(K_per_s=K, K_YAW_per_s=K_YAW, K_TILT_per_s=K_TILT,
                    W_ALIGN_MAX_rad_s=W_ALIGN_MAX, ALIGN_YAW_DEG=ALIGN_YAW_DEG,
                    ALIGN_LATERAL_M=ALIGN_LATERAL_M, ALIGN_TILT_DEG=ALIGN_TILT_DEG,
                    V_FAST_m_s=V_FAST, V_SLOW_m_s=V_SLOW, Z_SLOW_M=Z_SLOW, K_FV=K_FV,
                    F_START_N=F_START, HOLD_MAX_S=HOLD_MAX_S, F_SEARCH_N=F_SEARCH,
                    F_INSERT_N=F_INSERT, SEARCH_WAIT_S=SEARCH_WAIT_S, CATCH_M=CATCH_M,
                    SETTLE_M=SETTLE_M, PARTIAL_DROP_M=PARTIAL_DROP_M,
                    SPIRAL_PITCH_M=SPIRAL_PITCH_M, SPIRAL_R_MAX_M=SPIRAL_R_MAX_M,
                    SPIRAL_R_PARTIAL_M=SPIRAL_R_PARTIAL_M, V_SPIRAL_m_s=V_SPIRAL,
                    SWEEP_WZ_rad_s=SWEEP_WZ, SWEEP_HALF_DEG=SWEEP_HALF_DEG,
                    SWEEP_HALF_PARTIAL_DEG=SWEEP_HALF_PARTIAL_DEG, JAM_STOP_N=JAM_STOP_N)

    # One action in [-1, 1]^6 from one normalised observation.
    def act(self, obs):
        o = np.asarray(obs, dtype=float)
        dt = C.POLICY_PERIOD_S

        # ── What the teacher measures, all from the observation ──
        # Tip position in the GIVEN task frame [m]; z is the depth, growing into the socket.
        x, y, z = o[C.POS] * C.POS_SCALE
        lateral = math.hypot(x, y)
        # Tip speed along GIVEN +z [m/s], positive = moving down into the socket.
        vz_meas = o[C.LIN][2] * C.LIN_SCALE[2]
        # Tool x and y axes written in the GIVEN frame (ROT6 has scale 1, so no unscaling).
        c0, c1 = o[C.ROT6][:3], o[C.ROT6][3:]
        # Yaw: how far the tool x axis is turned about GIVEN z, from its x and y components.
        yaw = math.atan2(c0[1], c0[0])
        # Tool z axis in the GIVEN frame (x cross y) and its angle from GIVEN +z.
        tool_z = np.cross(c0, c1)
        tilt_deg = tilt_deg_from_rot6(c0, c1)
        # Phase from the one-hot: the index of its largest entry.
        phase = int(np.argmax(o[C.PHASE]))
        # Sideways force on the tool [N], TOOL frame, from the newest wrench sample (the
        # samples are stored oldest first, 6 numbers each, force first).
        newest = o[C.WRENCH][6 * (C.N_WRENCH_SAMPLES - 1):]
        f_side = math.hypot(newest[0], newest[1]) * C.F_SCALE
        aligned = (abs(math.degrees(yaw)) < ALIGN_YAW_DEG and lateral < ALIGN_LATERAL_M
                   and tilt_deg < ALIGN_TILT_DEG)

        # ── Stage changes. The stage only ever moves forward (HOLD returns to DESCEND). ──
        # The body reports INSERT: the plug is really in. Go to INSERT from any stage.
        if phase >= _INSERT:
            self.stage = 'INSERT'
        # First touch: start searching around where the tip is now, holding the yaw it has.
        if self.stage in ('DESCEND', 'HOLD') and phase >= _CONTACT:
            self.stage = 'SEARCH'
            self._new_search(x, y, z, yaw, partial=False)
        # Reaching 5 mm above the face for the first time: from here on the slow speed. The
        # descent speed is kp * f_des before contact, so the force that gave the fast speed,
        # scaled by slow / fast, gives the slow one; the feedback then trims it.
        if self.stage == 'DESCEND' and not self.slow and z >= Z_SLOW:
            self.slow = True
            self.f_speed *= V_SLOW / V_FAST
            # Not lined up yet: stop here and finish lining up first (once per episode).
            if not aligned and not self.held:
                self.stage, self.held, self.t_hold = 'HOLD', True, self.t
        # HOLD ends once lined up, or after HOLD_MAX_S anyway.
        if self.stage == 'HOLD' and (aligned or self.t - self.t_hold >= HOLD_MAX_S):
            self.stage = 'DESCEND'

        # ── The building blocks of the command ──
        # Centring: the same law as centering_action, move against the tip offset.
        vx = -K * x
        vy = -K * y
        # Yaw hold: turn about GIVEN z against the yaw, no faster than W_ALIGN_MAX.
        wz = float(np.clip(-K_YAW * yaw, -W_ALIGN_MAX, W_ALIGN_MAX))
        # Tilt hold: turn about the axis tool_z x (+z), which brings tool z back to GIVEN +z.
        # That axis is (tool_z[1], -tool_z[0], 0); its length is sin(tilt), close to the tilt
        # in radians. The turn rate is scaled down as a whole if it is above W_ALIGN_MAX, so
        # its direction is kept.
        w_tilt = K_TILT * np.array([tool_z[1], -tool_z[0]])
        n = float(np.linalg.norm(w_tilt))
        if n > W_ALIGN_MAX:
            w_tilt *= W_ALIGN_MAX / n
        wx, wy = w_tilt

        # ── The command of each stage ──
        if self.stage == 'DESCEND':
            # Speed feedback: too slow -> more force (faster descent), too fast -> less.
            v_target = V_SLOW if self.slow else V_FAST
            self.f_speed = float(np.clip(self.f_speed + K_FV * (v_target - vz_meas),
                                         0.0, C.F_DES_MAX))
            f_des = self.f_speed
        elif self.stage == 'HOLD':
            # No force command, so the body does not descend while the plug is lined up.
            f_des = 0.0
        elif self.stage == 'SEARCH':
            # Always the search force, never the speed feedback's value.
            f_des = F_SEARCH
            vx, vy, wz = self._search(x, y, z, yaw)
            # Pushing hard sideways: stop the sideways and yaw commands for this step, so the
            # joints do not wind up against a stuck plug.
            if f_side > JAM_STOP_N:
                vx = vy = wz = 0.0
        else:  # INSERT
            # Let the holes guide the plug: no sideways or yaw command, only the tilt hold.
            f_des = F_INSERT
            vx = vy = wz = 0.0

        self.t += dt

        # ── Physical command -> action in [-1, 1] ──
        a = np.zeros(C.ACTION_DIM, dtype=np.float32)
        a[0] = 2.0 * f_des / C.F_DES_MAX - 1.0        # f_des: -1..1 maps to 0..F_DES_MAX
        a[1] = np.clip(vx / C.V_TAN_MAX, -1.0, 1.0)
        a[2] = np.clip(vy / C.V_TAN_MAX, -1.0, 1.0)
        a[3] = np.clip(wx / C.OMEGA_MAX, -1.0, 1.0)
        a[4] = np.clip(wy / C.OMEGA_MAX, -1.0, 1.0)
        a[5] = np.clip(wz / C.OMEGA_MAX, -1.0, 1.0)
        return a

    # One step of SEARCH: returns (vx [m/s], vy [m/s], wz [rad/s]) in GIVEN.
    def _search(self, x, y, z, yaw):
        dt = C.POLICY_PERIOD_S
        pos = np.array([x, y])
        # Yaw relative to the held yaw, wrapped to (-pi, pi].
        d_yaw = math.atan2(math.sin(yaw - self.yaw_hold), math.cos(yaw - self.yaw_hold))
        # Yaw hold toward the held yaw, no faster than W_ALIGN_MAX.
        wz = float(np.clip(-K_YAW * d_yaw, -W_ALIGN_MAX, W_ALIGN_MAX))

        # Falling: the depth has grown past CATCH_M since this search started. Stop sliding
        # and turning, and wait until the plug stops going deeper.
        if self.sub != 'FALL' and z - self.z0 > CATCH_M:
            self.catches += 1
            self.sub_before_fall = self.sub
            self.sub, self.z_deep, self.t_deep = 'FALL', z, self.t
        if self.sub == 'FALL':
            if z > self.z_deep + SETTLE_M:
                self.z_deep, self.t_deep = z, self.t           # still going deeper
            if self.t - self.t_deep < SEARCH_WAIT_S:
                return 0.0, 0.0, 0.0
            # Stopped without the body reporting INSERT (INSERT is handled in act()).
            if z - self.z0 >= PARTIAL_DROP_M:
                # Partial drop: the ground pin is in, the blades stand on the face. Search
                # again from here, with the small spiral and the small yaw sweep, holding the
                # yaw the plug has now.
                self.partial_drops += 1
                self._new_search(x, y, z, yaw, partial=True)
                return 0.0, 0.0, 0.0
            # Only a small dip (an edge): carry on where the search was, measuring any new
            # fall from this depth.
            self.z0 = z
            self.sub = self.sub_before_fall

        if self.sub == 'WAIT':
            # Hold still at the search centre, to give the plug a moment to drop in.
            v = K * (self.centre - pos)
            if self.t - self.t_search >= SEARCH_WAIT_S:
                self.sub = 'SPIRAL'
            return v[0], v[1], wz

        if self.sub == 'SPIRAL':
            r_max = SPIRAL_R_PARTIAL_M if self.partial else SPIRAL_R_MAX_M
            # Move the spiral target one step along the path, then slide toward it: the
            # path's own velocity plus the centring law on the remaining error.
            d_theta = spiral_angle_step(self.theta, V_SPIRAL, dt)
            self.theta += d_theta
            target = self.centre + spiral_point(self.theta)
            v = spiral_velocity(self.theta, d_theta / dt) + K * (target - pos)
            if SPIRAL_PITCH_M * self.theta / (2.0 * math.pi) >= r_max:
                self.sub = 'SWEEP'                              # spiral done, no drop
            return v[0], v[1], wz

        # SWEEP: back at the spiral centre, turn the yaw back and forth around the held yaw.
        half = math.radians(SWEEP_HALF_PARTIAL_DEG if self.partial else SWEEP_HALF_DEG)
        if d_yaw >= half:
            self.sweep_dir = -1.0
        elif d_yaw <= -half:
            self.sweep_dir = 1.0
        v = K * (self.centre - pos)
        return v[0], v[1], self.sweep_dir * SWEEP_WZ


# Runs one episode from one seed and returns its CSV row. teacher: None plays
# centering_action; otherwise an AlignTeacher, which is reset before the episode.
def run_episode(env, seed, options, teacher=None):
    # Per-cycle force trace on, for the landing force peak below (allocated once per env).
    env.set_force_trace(True)
    obs, _ = env.reset(seed=seed, options=options)
    # The errors this seed drew, read before the episode runs.
    ep = env.ep
    if teacher is not None:
        teacher.reset()
    act = centering_action if teacher is None else teacher.act
    while True:
        obs, _, terminated, truncated, info = env.step(act(obs))
        if terminated or truncated:
            s = info['episode_summary']
            trace = info['force_trace']
            break
    # Landing force peak: the largest f_n over LANDING_WINDOW_S from the first control cycle
    # in contact (ControlCycle's contact switch). NaN if the plug never touched.
    touch = np.flatnonzero(trace['in_contact'])
    if len(touch):
        n_win = int(round(LANDING_WINDOW_S / env.body.dt_s))
        landing_peak = float(np.nanmax(trace['f_n'][touch[0]:touch[0] + n_win]))
    else:
        landing_peak = float('nan')
    return {
        'seed': seed,
        'plug_type': s['plug_type'],
        'clearance_mm': s['clearance_m'] * 1e3,
        'kp': s['kp'],
        # Joint servo time constant this episode was played with [s].
        'servo_tau_s': s['servo_tau_s'],
        'termination': s['termination'],
        'success': int(s['termination'] == 'success'),
        'max_phase': s['max_phase'],
        'final_lateral_mm': s['final_lateral_mm'],
        'final_fn_N': s['final_fn_N'],
        # Largest tilt of tool z from GIVEN +z over the episode, reset included [deg].
        'max_tilt_deg': s['max_tilt_deg'],
        'length_steps': s['length_steps'],
        # Episode length [s]; for a success, the time to success.
        'time_s': s['length_s'],
        # Largest f_n [N] in the first LANDING_WINDOW_S after the first contact.
        'landing_peak_fn_N': landing_peak,
        # Align teacher only (empty for centering): times the search saw the plug start to
        # fall, and partial drops (ground pin in, blades on the face).
        'catches': '' if teacher is None else teacher.catches,
        'partial_drops': '' if teacher is None else teacher.partial_drops,
        'return': sum(s['reward_totals'].values()),
        # GIVEN-frame error: how far the body's idea of the socket is from the real one.
        'frame_pos_err_mm': float(np.hypot(*ep['frame_pos_err_m'])) * 1e3,
        'frame_yaw_err_deg': math.degrees(ep['frame_yaw_err_rad']),
        'frame_tilt_x_deg': math.degrees(ep['frame_tilt_err_rad'][0]),
        'frame_tilt_y_deg': math.degrees(ep['frame_tilt_err_rad'][1]),
        # Start pose: where the tip starts relative to the TRUE socket.
        'start_xy_mm': float(np.hypot(*ep['start_xy_m'])) * 1e3,
        'start_yaw_deg': math.degrees(ep['start_yaw_rad']),
        'start_tilt_x_deg': math.degrees(ep['start_tilt_rad'][0]),
        'start_tilt_y_deg': math.degrees(ep['start_tilt_rad'][1]),
    }


# Prints success rate, termination counts and highest-phase counts for one group of rows.
def print_group(name, rows):
    n = len(rows)
    ok = sum(r['success'] for r in rows)
    terms = collections.Counter(r['termination'] for r in rows)
    phases = collections.Counter(C.PHASES[r['max_phase']] for r in rows)
    print(f'{name:8s} n={n:3d}  success {ok}/{n} ({100.0 * ok / n:.0f} %)')
    print(f'         terminations {dict(sorted(terms.items()))}')
    print(f'         max_phase    {dict(phases)}')
    # Largest tilt of any episode in the group; NaN tilts are left out.
    tilts = [r['max_tilt_deg'] for r in rows if math.isfinite(r['max_tilt_deg'])]
    print(f'         max tilt     {max(tilts):.2f} deg' if tilts else '         max tilt     n/a')
    # Landing force peaks of the episodes that touched: median and largest.
    peaks = [r['landing_peak_fn_N'] for r in rows if math.isfinite(r['landing_peak_fn_N'])]
    if peaks:
        print(f'         landing peak median {np.median(peaks):.1f} N, max {max(peaks):.1f} N')
    # Time to success of the successful episodes: median and largest.
    times = [r['time_s'] for r in rows if r['success']]
    if times:
        print(f'         time to success median {np.median(times):.1f} s, max {max(times):.1f} s')


def main():
    args = parse_args()
    tag = args.tag or (('A' if args.frame_error == 'on' else 'B')
                       + ('_align' if args.teacher == 'align' else ''))
    stamp = datetime.datetime.now().strftime('%Y-%m-%d_%H%M%S')
    out_dir = os.path.abspath(os.path.expanduser(
        args.out_dir or os.path.join('~/kinova_learning/runs/baseline', f'{stamp}_{tag}')))
    # Stop rather than overwrite an earlier run.
    os.makedirs(out_dir, exist_ok=False)

    # No reset options at all with frame error on, so every draw is the default one.
    options = None if args.frame_error == 'on' else {'frame_error': False}

    env = InsertionEnv(body=args.body, models_dir=args.models_dir)
    body_module = sys.modules[BODIES[args.body][0]]
    # The align teacher, or None for centering_action.
    teacher = AlignTeacher() if args.teacher == 'align' else None
    config = dict(started=stamp, args=vars(args), tag=tag, teacher=args.teacher,
                  K_per_s=K, F_DES_N=F_DES,
                  align_constants=AlignTeacher.constants() if teacher is not None else None,
                  reset_options=options,
                  git=dict(portable_force_skill=git_state(REPO_DIR),
                           body=git_state(os.path.dirname(os.path.abspath(body_module.__file__)))))
    with open(os.path.join(out_dir, 'config.json'), 'w') as f:
        json.dump(config, f, indent=2)

    # One episode per seed; each row is written and flushed as soon as it is done.
    rows = []
    try:
        with open(os.path.join(out_dir, 'episodes.csv'), 'w', newline='') as f:
            writer = None
            for seed in range(args.seeds):
                row = run_episode(env, seed, options, teacher)
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                f.flush()
                rows.append(row)
    finally:
        env.close()

    # Summary: overall, then per plug type, then success by GIVEN-frame position error.
    print(f'[{tag}] teacher {args.teacher}, frame error {args.frame_error}, K {K} /s, '
          f'f_des {F_DES if teacher is None else (F_SEARCH, F_INSERT)} N'
          f'{"" if teacher is None else f", spiral {V_SPIRAL * 1e3:g} mm/s"}, {out_dir}')
    print_group('all', rows)
    for plug_type in sorted({r['plug_type'] for r in rows}):
        print_group(plug_type, [r for r in rows if r['plug_type'] == plug_type])
    print('success by frame_pos_err_mm:')
    for lo, hi in ERR_BINS_MM:
        sel = [r for r in rows if lo <= r['frame_pos_err_mm'] < hi]
        if sel:
            ok = sum(r['success'] for r in sel)
            print(f'  [{lo:.0f}, {hi:.0f}) mm  {ok}/{len(sel)}')


# Runs main() only when this file is run as a script, not when it is imported.
if __name__ == '__main__':
    main()
