"""Train a SAC policy on the insertion environment.

Stable-Baselines3 SAC with MlpPolicy and the library defaults. No VecNormalize: the
observation is already normalised by the fixed scales in contract.py, and a running
normaliser would make the policy depend on the statistics of the body it was trained on.

Outputs, all in --out-dir (default ~/kinova_learning/runs/train/<timestamp>):
  config.json       arguments, SAC hyperparameters, package versions, git SHAs of both repos
  episodes.csv      one row per finished episode
  tb/               TensorBoard logs
  checkpoints/      a model every --checkpoint-every environment steps
  final_model.zip   the model after --steps environment steps

Run with the venv that carries the training stack and the Kinova body on the path:
  PYTHONPATH=src:$KA/install/kinova_py/lib/python3.12/site-packages \\
    ~/venvs/kinova_sim/bin/python scripts/train_sac.py --seed 0 --steps 2000
"""

# Standard-library modules: command-line parsing, file output, timing and running git.
import argparse
import csv
import datetime
import json
import os
import platform
import subprocess
import sys
import time

# The training stack: the environment interface, numbers, the SAC algorithm and its callbacks.
import gymnasium
import numpy as np
import stable_baselines3
import torch
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback

# This package: the observation/action contract, the list of available robot bodies, and the
# insertion environment together with the discount factor its reward was designed for.
from portable_force_skill import contract as C
from portable_force_skill.bodies import BODIES
from portable_force_skill.envs.insertion import GAMMA, InsertionEnv

# The root folder of this repository (one level above scripts/). Used to record its git state.
REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# The SAC discount. Reward v0's progress term is potential-based shaping with the same factor;
# with any other discount the shaping no longer leaves the optimal policy unchanged.
SAC_GAMMA = 0.99
# Stop at once if the two discount factors ever drift apart.
assert SAC_GAMMA == GAMMA, f'SAC gamma {SAC_GAMMA} != reward-shaping GAMMA {GAMMA}'


# Reads the command-line options. The program description is the first line of the
# docstring at the top of this file.
def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    # Which robot body to train on; only names registered in bodies.py are accepted.
    p.add_argument('--body', default='kinova_gen3_7dof', choices=sorted(BODIES))
    # Random seed for SAC, so a run can be repeated.
    p.add_argument('--seed', type=int, default=0)
    # How many policy steps to train for in total.
    p.add_argument('--steps', type=int, default=1_000_000, help='environment (policy) steps')
    # Where the run's files go; when left out, a new timestamped folder is made (see main).
    p.add_argument('--out-dir', default=None,
                   help='default ~/kinova_learning/runs/train/<timestamp>')
    # How often a copy of the model is saved during training.
    p.add_argument('--checkpoint-every', type=int, default=50_000,
                   help='environment steps between checkpoints')
    # Folder holding the simulation model files; read from the environment variable by default.
    p.add_argument('--models-dir', default=os.environ.get('KINOVA_SIM_MODELS_DIR'),
                   help="passed to the body backend; default $KINOVA_SIM_MODELS_DIR, else the "
                        "backend's own default")
    return p.parse_args()


# Records which version of the code produced a run: the commit SHA, and whether there were
# uncommitted changes ("dirty"). Returns None if the path is not inside a git repository or
# git is not installed.
def git_state(path):
    """SHA and dirty flag of the git repository containing `path`, or None outside one."""
    # Small helper: runs one git command in `path` and returns its printed output.
    # check=True turns a failing git command into an exception, caught below.
    def git(*a):
        return subprocess.run(['git', '-C', path, *a], capture_output=True, text=True,
                              check=True).stdout.strip()
    try:
        # "status --porcelain" prints nothing when the working tree is clean.
        return dict(root=git('rev-parse', '--show-toplevel'), sha=git('rev-parse', 'HEAD'),
                    dirty=bool(git('status', '--porcelain')))
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


# Finds the folder of the Python module that implements the chosen body (for the Kinova body,
# this lives in kinova-adapter), so that repository's git state can be recorded too.
def body_repo_path(body):
    """A path inside the repository that provides the body backend's module."""
    # BODIES[body][0] is the module name; it is already imported once the environment exists.
    module = sys.modules[BODIES[body][0]]
    return os.path.dirname(os.path.abspath(module.__file__))


# A training callback: Stable-Baselines3 calls it after every environment step. When an
# episode has just ended, it writes one row describing that episode to episodes.csv.
class EpisodeCsv(BaseCallback):
    """Writes the environment's episode summary as one CSV row per finished episode."""

    # Stores the file path only; the file itself is opened when the first episode ends.
    def __init__(self, path):
        super().__init__()
        self.path = path
        self.file = None
        self.writer = None
        self.episodes = 0

    # Turns the environment's end-of-episode summary into one CSV row (a dict of columns).
    def _row(self, s):
        totals = s['reward_totals']
        row = {
            'episode': self.episodes,
            'timesteps': self.num_timesteps,
            # The episode's return is the sum of all reward terms over the episode.
            'return': sum(totals.values()),
            'success': int(s['termination'] == 'success'),
            'termination': s['termination'],
            'plug_type': s['plug_type'],
            'clearance_m': s['clearance_m'],
            'kp': s['kp'],
            'length_steps': s['length_steps'],
            'length_s': s['length_s'],
            'mean_f_des_N': s['mean_f_des_N'],
            # Highest phase reached (0 APPROACH, 1 CONTACT, 2 INSERT, 3 SEATED).
            'max_phase': s['max_phase'],
            # Where the episode ended: TRUE distance of the tip from the socket axis [mm],
            # and the force along the contact normal [N], positive = pressing.
            'final_lateral_mm': s['final_lateral_mm'],
            'final_fn_N': s['final_fn_N'],
        }
        # One column per reward term, e.g. r_progress, r_roughness, r_terminal.
        row.update({f'r_{k}': v for k, v in totals.items()})
        row['seated_disagree_steps'] = s['seated_disagree_steps']
        return row

    # Called after every step. The environment puts 'episode_summary' in its info only on
    # the step that ends an episode, so all other steps are skipped.
    def _on_step(self):
        for info in self.locals['infos']:
            s = info.get('episode_summary')
            if s is None:
                continue
            row = self._row(s)
            # First finished episode: open the file and write the header, taking the column
            # names from this first row.
            if self.writer is None:
                self.file = open(self.path, 'w', newline='')
                self.writer = csv.DictWriter(self.file, fieldnames=list(row))
                self.writer.writeheader()
            self.writer.writerow(row)
            # Flush after each row so the file is readable while training is still running.
            self.file.flush()
            self.episodes += 1
        # Returning True tells Stable-Baselines3 to keep training.
        return True

    # Called once when training finishes; closes the file if one was opened.
    def _on_training_end(self):
        if self.file is not None:
            self.file.close()


# A training callback that prints how long each block of 1000 steps took in real time,
# to show training speed.
class WallClock(BaseCallback):
    """Prints the wall time of every 1000 environment steps, simulation and updates together."""

    def __init__(self, every=1000):
        super().__init__()
        self.every = every
        self.t = None

    # Starts the timer when training begins.
    def _on_training_start(self):
        self.t = time.perf_counter()

    # Every `every` steps, prints the time since the last print and restarts the timer.
    def _on_step(self):
        if self.num_timesteps % self.every == 0:
            now = time.perf_counter()
            print(f'[wall] steps {self.num_timesteps - self.every}-{self.num_timesteps}: '
                  f'{now - self.t:.1f} s', flush=True)
            self.t = now
        return True


# The whole training run: make the output folder, build the environment and the SAC model,
# save the run's configuration, train, and save the final model.
def main():
    args = parse_args()
    # Output folder: --out-dir if given, otherwise a new folder named by the current time.
    # exist_ok=False makes the script stop rather than overwrite an earlier run.
    stamp = datetime.datetime.now().strftime('%Y-%m-%d_%H%M%S')
    out_dir = os.path.abspath(os.path.expanduser(
        args.out_dir or os.path.join('~/kinova_learning/runs/train', stamp)))
    os.makedirs(out_dir, exist_ok=False)

    # The insertion environment on the chosen body, and a SAC agent with library defaults
    # apart from the discount factor and the seed.
    env = InsertionEnv(body=args.body, models_dir=args.models_dir)
    model = SAC('MlpPolicy', env, gamma=SAC_GAMMA, seed=args.seed,
                tensorboard_log=os.path.join(out_dir, 'tb'), verbose=0)
    # Checks that SAC really uses the discount the reward was designed for.
    assert model.gamma == GAMMA

    # Everything needed to understand or repeat this run later: the arguments, the SAC
    # settings actually in use, the observation and action sizes, library versions, and the
    # git state of both this repository and the body's repository.
    config = dict(
        started=stamp,
        args=vars(args),
        out_dir=out_dir,
        algorithm='SAC',
        policy='MlpPolicy',
        sac=dict(gamma=model.gamma, learning_rate=model.learning_rate,
                 buffer_size=model.buffer_size, learning_starts=model.learning_starts,
                 batch_size=model.batch_size, tau=model.tau, train_freq=model.train_freq.frequency,
                 gradient_steps=model.gradient_steps, ent_coef=str(model.ent_coef),
                 target_entropy=float(model.target_entropy),
                 net_arch=str(model.policy.net_arch), device=str(model.device)),
        vec_normalize=False,
        obs_dim=C.OBS_DIM, action_dim=C.ACTION_DIM,
        versions=dict(python=platform.python_version(), numpy=np.__version__,
                      torch=torch.__version__, stable_baselines3=stable_baselines3.__version__,
                      gymnasium=gymnasium.__version__),
        git=dict(portable_force_skill=git_state(REPO_DIR),
                 body=git_state(body_repo_path(args.body))),
    )
    # Written before training starts, so it exists even if training crashes.
    with open(os.path.join(out_dir, 'config.json'), 'w') as f:
        json.dump(config, f, indent=2)

    # The three callbacks that run during training: periodic model checkpoints, the
    # per-episode CSV, and the speed printout.
    callbacks = CallbackList([
        CheckpointCallback(save_freq=args.checkpoint_every,
                           save_path=os.path.join(out_dir, 'checkpoints'), name_prefix='sac'),
        EpisodeCsv(os.path.join(out_dir, 'episodes.csv')),
        WallClock(),
    ])
    # Train, then save the final model. The environment is closed even if training fails
    # or is interrupted.
    try:
        model.learn(total_timesteps=args.steps, callback=callbacks, tb_log_name='sac')
        model.save(os.path.join(out_dir, 'final_model'))
    finally:
        env.close()
    print(f'[done] {out_dir}')


# Runs main() only when this file is run as a script, not when it is imported.
if __name__ == '__main__':
    main()
