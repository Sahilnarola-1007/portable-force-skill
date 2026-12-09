"""Scripted centering baseline on the insertion environment.

A fixed, hand-written policy, no learning. On every policy step it steers the tool tip toward
the GIVEN socket axis and presses down with a constant force:

  vx, vy = -K * (tip x, y in the GIVEN task frame), clipped to the action range
  f_des  = F_DES
  wx, wy, wz = 0 (no orientation correction)

It only knows the GIVEN frame, so it aims at where the body was told the socket is, not where
the socket really is. Its success rate is the bar a policy that uses force has to beat.

Outputs, all in --out-dir (default ~/kinova_learning/runs/baseline/<timestamp>_<tag>):
  config.json    arguments, the two gains, git SHAs of both repos
  episodes.csv   one row per seed: outcome, and the errors drawn for that episode

Run with the same environment as training (ROS and kinova-adapter sourced):
  PYTHONPATH=src:$PYTHONPATH KINOVA_SIM_MODELS_DIR=$KA/install/kinova_sim/share/kinova_sim/models \\
    ~/venvs/kinova_sim/bin/python scripts/baseline_centering.py --frame-error on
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
from portable_force_skill.envs.insertion import InsertionEnv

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


# Reads the command-line options.
def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    # 'off' passes the env's reset option that makes GIVEN = the TRUE socket pose; every
    # other draw stays fully random either way.
    p.add_argument('--frame-error', choices=('on', 'off'), default='on')
    # Short name added to the output folder; by default A with frame error, B without.
    p.add_argument('--tag', default=None, help='default A (frame error on) or B (off)')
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


# Runs one episode from one seed and returns its CSV row.
def run_episode(env, seed, options):
    obs, _ = env.reset(seed=seed, options=options)
    # The errors this seed drew, read before the episode runs.
    ep = env.ep
    while True:
        obs, _, terminated, truncated, info = env.step(centering_action(obs))
        if terminated or truncated:
            s = info['episode_summary']
            break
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
        'length_steps': s['length_steps'],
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


def main():
    args = parse_args()
    tag = args.tag or ('A' if args.frame_error == 'on' else 'B')
    stamp = datetime.datetime.now().strftime('%Y-%m-%d_%H%M%S')
    out_dir = os.path.abspath(os.path.expanduser(
        args.out_dir or os.path.join('~/kinova_learning/runs/baseline', f'{stamp}_{tag}')))
    # Stop rather than overwrite an earlier run.
    os.makedirs(out_dir, exist_ok=False)

    # No reset options at all with frame error on, so every draw is the default one.
    options = None if args.frame_error == 'on' else {'frame_error': False}

    env = InsertionEnv(body=args.body, models_dir=args.models_dir)
    body_module = sys.modules[BODIES[args.body][0]]
    config = dict(started=stamp, args=vars(args), tag=tag, K_per_s=K, F_DES_N=F_DES,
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
                row = run_episode(env, seed, options)
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                f.flush()
                rows.append(row)
    finally:
        env.close()

    # Summary: overall, then per plug type, then success by GIVEN-frame position error.
    print(f'[{tag}] frame error {args.frame_error}, K {K} /s, f_des {F_DES} N, {out_dir}')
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
