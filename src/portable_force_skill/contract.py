"""The interface contract between the policy and a body: layouts, dimensions, fixed scales.

A body backend builds the observation in PHYSICAL units in the layout below and takes the
command in physical units; this module is the only place the scales live. They are fixed for
every body and never re-fit per robot. Several were first chosen against the Kinova Gen3
adapter's bounds; each line says where its number comes from.

Frames: TOOL = the body's tool frame (+z along the tool, out of the flange). TASK = the GIVEN
task frame handed to the body, +z = the press/insertion direction. Units: metres, radians,
newtons, seconds.
"""

import numpy as np

# ── Phases ──────────────────────────────────────────────────────────────────
# Index = position in the observation's one-hot.
PHASES = ('APPROACH', 'CONTACT', 'INSERT', 'SEATED')

# ── Timing ──────────────────────────────────────────────────────────────────
POLICY_PERIOD_S = 0.033     # one action is held this long (about 30 Hz)
WRENCH_SPACING_S = 0.011    # between the stacked wrench samples; the newest ends the period

# ── Action: a in [-1, 1]^6 -> TASK-frame command ───────────────────────────
ACTION_DIM = 6
ACTION_NAMES = ('f_des', 'vx', 'vy', 'wx', 'wy', 'wz')
# [N] a[0] = -1..1 -> f_des 0..F_DES_MAX along TASK +z. Gen3: 1 N below its safety filter's
# 15 N force cap, so a full command is never clipped there.
F_DES_MAX = 14.0
# [m/s] vx, vy. Not a body bound; fixed v0 value, inside the Gen3 tangential speed cap
# (0.15 m/s).
V_TAN_MAX = 0.03
# [rad/s] wx, wy, wz. Not a body bound; fixed v0 value, inside the Gen3 angular speed cap
# (0.5 rad/s).
OMEGA_MAX = 0.3

# ── Observation ─────────────────────────────────────────────────────────────
N_WRENCH_SAMPLES = 3

WRENCH = slice(0, 6 * N_WRENCH_SAMPLES)         # per sample Fx Fy Fz [N], tx ty tz [N.m]; TOOL
                                                # frame, gravity-compensated, oldest first
POS = slice(WRENCH.stop, WRENCH.stop + 3)       # tool tip in TASK [m]
ROT6 = slice(POS.stop, POS.stop + 6)            # columns 0 and 1 of R_task_tool
LIN = slice(ROT6.stop, ROT6.stop + 3)           # tool tip linear velocity in TASK [m/s]
ANG = slice(LIN.stop, LIN.stop + 3)             # tool angular velocity in TASK [rad/s]
PHASE = slice(ANG.stop, ANG.stop + len(PHASES))  # one-hot, PHASES order
FORCE = slice(PHASE.stop, PHASE.stop + 2)       # last f_des [N], f_des - f_n [N]
OBS_DIM = FORCE.stop

# Scales: observation = physical value / scale. Fixed for all bodies.
F_SCALE = 20.0                          # [N] Not a body bound; fixed v0 value.
TAU_SCALE = 2.0                         # [N.m] Not a body bound; fixed v0 value.
POS_SCALE = np.array([0.05, 0.05, 0.10])  # [m] TASK x, y, z. 0.05 m in x/y, 0.10 m in z:
                                          # expected start errors of a few centimetres.
LIN_SCALE = np.array([0.15, 0.15, 0.02])  # [m/s] TASK x, y: the Gen3 tangential speed cap;
                                          # TASK z: the Gen3 admittance reflex's |vz| limit.
ANG_SCALE = 0.5                         # [rad/s] The Gen3 angular speed cap.
F_DES_SCALE = 20.0                      # [N] Not a body bound; fixed v0 value.


def _obs_scale():
    s = np.ones(OBS_DIM)
    for k in range(N_WRENCH_SAMPLES):
        s[WRENCH.start + 6 * k: WRENCH.start + 6 * k + 3] = F_SCALE
        s[WRENCH.start + 6 * k + 3: WRENCH.start + 6 * k + 6] = TAU_SCALE
    s[POS] = POS_SCALE
    s[LIN] = LIN_SCALE
    s[ANG] = ANG_SCALE
    s[FORCE] = F_DES_SCALE
    return s


# ROT6 and PHASE are already order one and keep scale 1.
OBS_SCALE = _obs_scale()


def normalize(obs_physical):
    """Physical observation (OBS_DIM,) -> the policy's float32 observation."""
    return (np.asarray(obs_physical, dtype=float) / OBS_SCALE).astype(np.float32)


def action_to_command(action):
    """a in [-1, 1]^6 (clipped) -> (clipped a, command [f_des N, vx, vy m/s, wx, wy, wz rad/s])."""
    a = np.clip(np.asarray(action, dtype=float).reshape(ACTION_DIM), -1.0, 1.0)
    f_des = 0.5 * (a[0] + 1.0) * F_DES_MAX
    cmd = np.array([f_des, a[1] * V_TAN_MAX, a[2] * V_TAN_MAX,
                    a[3] * OMEGA_MAX, a[4] * OMEGA_MAX, a[5] * OMEGA_MAX])
    return a, cmd
