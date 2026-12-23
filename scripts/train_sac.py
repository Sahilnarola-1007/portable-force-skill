"""Train a SAC policy on the insertion environment.

Stable-Baselines3 SAC with MlpPolicy and the library defaults. No VecNormalize: the
observation is already normalised by the fixed scales in contract.py, and a running
normaliser would make the policy depend on the statistics of the body it was trained on.

Outputs, all in --out-dir (default ~/kinova_learning/runs/train/<timestamp>):
  config.json       arguments, SAC hyperparameters, package versions, git SHAs of both repos,
                    and the demonstration statistics when --demos is used
  demo_episodes.csv one row per demonstration episode, in play order (only with --demos)
  episodes.csv      one row per finished training episode
  force_traces/     ep<N>.npz, a per-cycle force trace of training episodes that ended in
                    'overload' or 'lateral' or had a peak |F| above FORCE_TRACE_PEAK_N, at
                    most FORCE_TRACE_PER_WINDOW in each FORCE_TRACE_WINDOW_STEPS timesteps;
                    N is the episode column of episodes.csv
  tb/               TensorBoard logs: the library's own, plus episode/* with one point per
                    finished training episode (x-axis = timesteps)
  checkpoints/      a model every --checkpoint-every environment steps
  final_model.zip   the model after --steps environment steps

--demos fills the replay buffer, before training starts, with episodes of the scripted align
teacher (AlignTeacher in scripts/baseline_centering.py). The episodes are balanced over
buckets: every plug type at difficulty 0 and at difficulty 1. Each new episode goes to the
next bucket in a fixed rotation, skipping buckets that already have --demo-successes
successes. It stops when every bucket has its quota, or when --demo-max-steps transitions are
in (the running episode is still played to its end). Every episode goes into the buffer,
success or not. These episodes are not in episodes.csv and do not count toward --steps or the
curriculum.

Run with the venv that carries the training stack and the Kinova body on the path:
  PYTHONPATH=src:$KA/install/kinova_py/lib/python3.12/site-packages \\
    ~/venvs/kinova_sim/bin/python scripts/train_sac.py --seed 0 --steps 2000
"""

# Standard-library modules: command-line parsing, file output, timing and running git.
import argparse
import collections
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
from stable_baselines3.common.logger import TensorBoardOutputFormat

# This package: the observation/action contract, the list of available robot bodies, and the
# insertion environment together with its reward version and its list of termination reasons.
from portable_force_skill import contract as C
from portable_force_skill.bodies import BODIES
from portable_force_skill.curriculum import CurriculumLevels
from portable_force_skill.envs.insertion import REWARD_VERSION, TERMINATIONS, InsertionEnv
from portable_force_skill.tasks.plug_socket import PLUG_TYPES

# The scripted align teacher used for the demonstrations. It lives beside this script in
# scripts/, which Python puts first on the import path when this file is run; importing it
# does not run its main().
from baseline_centering import AlignTeacher

# The root folder of this repository (one level above scripts/). Used to record its git state.
REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# The SAC discount factor. The reward does not use it (reward v1's progress term has no
# discount in it), so it can be changed without touching the environment.
SAC_GAMMA = 0.99

# TensorBoard: rolling success rate and termination shares over this many training episodes.
TB_ROLLING_EPISODES = 100

# Force traces: save the per-cycle trace of at most FORCE_TRACE_PER_WINDOW training episodes
# in each window of FORCE_TRACE_WINDOW_STEPS timesteps (window = timesteps // this) ...
FORCE_TRACE_PER_WINDOW = 5
FORCE_TRACE_WINDOW_STEPS = 100_000
# ... that ended in one of these terminations, or whose peak |F| went above FORCE_TRACE_PEAK_N.
FORCE_TRACE_TERMINATIONS = ('overload', 'lateral')
FORCE_TRACE_PEAK_N = 40.0

# Demonstration episodes use seeds from here upward, far from the seeds training starts at.
DEMO_SEED_START = 10000
# The difficulties the demonstrations are balanced over: no GIVEN-frame error, and the full
# error. Together with PLUG_TYPES they make the buckets (see demo_buckets).
DEMO_DIFFICULTIES = (0.0, 1.0)
# Columns of demo_episodes.csv, one row per demonstration episode.
DEMO_CSV_FIELDS = ('episode', 'bucket', 'seed', 'plug_type', 'difficulty', 'termination',
                   'success', 'length_steps', 'return')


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
    # Start with no GIVEN-frame error and raise it in levels as the policy succeeds (see
    # portable_force_skill/curriculum.py). Off: the full error ranges from the first episode.
    p.add_argument('--curriculum', action='store_true',
                   help='curriculum on the GIVEN-frame error')
    # Fill the replay buffer with scripted align-teacher episodes before training. Off by
    # default; the two options after it only matter when it is on.
    p.add_argument('--demos', action='store_true',
                   help='demonstrations from the align teacher before training')
    # How many successful episodes each (plug type, difficulty) bucket must collect.
    p.add_argument('--demo-successes', type=int, default=10,
                   help='successes per (plug type, difficulty) bucket')
    # Most transitions the demonstrations may add; the episode that reaches it still ends.
    p.add_argument('--demo-max-steps', type=int, default=300_000,
                   help='stop starting new demonstration episodes at this many transitions')
    args = p.parse_args()
    # A quota or a cap below 1 would collect nothing; refuse it instead of running silently.
    if args.demo_successes < 1:
        p.error('--demo-successes must be at least 1')
    if args.demo_max_steps < 1:
        p.error('--demo-max-steps must be at least 1')
    return args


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
            # Joint servo time constant this episode was played with [s].
            'servo_tau_s': s['servo_tau_s'],
            'length_steps': s['length_steps'],
            'length_s': s['length_s'],
            'mean_f_des_N': s['mean_f_des_N'],
            # Mean f_n over the cycles in CONTACT or later [N]; NaN if contact was never reached.
            'mean_fn_contact_N': s['mean_fn_contact_N'],
            # Highest phase reached (0 APPROACH, 1 CONTACT, 2 INSERT, 3 SEATED).
            'max_phase': s['max_phase'],
            # Tilt of the tool against GIVEN +z [deg]: largest over the episode and the last
            # one; touched = 1 if the plug reached CONTACT at least once.
            'max_tilt_deg': s['max_tilt_deg'],
            'final_tilt_deg': s['final_tilt_deg'],
            'touched': int(s['touched']),
            # Where the episode ended: TRUE distance of the tip from the socket axis [mm],
            # and the force along the contact normal [N], positive = pressing.
            'final_lateral_mm': s['final_lateral_mm'],
            'final_fn_N': s['final_fn_N'],
            # Largest forces over the episode [N]: |F| (TOOL frame), f_n (along GIVEN +z,
            # positive = pressing) and the sideways force ||Fx, Fy|| (TOOL frame).
            'peak_F_N': s['peak_F_N'],
            'peak_f_n_N': s['peak_f_n_N'],
            'peak_F_lat_N': s['peak_F_lat_N'],
            # Scale of the GIVEN-frame error this episode was played at (1.0 without curriculum).
            'difficulty': s['difficulty'],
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


# A training callback that writes one TensorBoard point per finished training episode, under
# episode/*, with the timestep count as the x-axis.
#
# Why it writes straight to the library's own TensorBoard writer instead of using
# logger.record(): logger.record() keeps only the last value of each name until the library
# writes its log, which SAC does only every 4 episodes (log_interval), so most episodes would be
# lost. Calling logger.dump() here instead would also write and clear the library's own
# train/* values at the wrong moments. Writing to the same writer keeps everything in one
# TensorBoard run and drops no episode.
class EpisodeTensorBoard(BaseCallback):
    """Writes episode/* scalars to TensorBoard for every finished training episode."""

    def __init__(self, window=TB_ROLLING_EPISODES):
        super().__init__()
        self.writer = None
        # Outcomes of the last `window` episodes, for the rolling rates.
        self.recent = collections.deque(maxlen=window)
        # Termination reasons that get a rolling-share curve. 'success' is left out: its
        # share is already the rolling success rate.
        self.reasons = [r for r in TERMINATIONS if r != 'success'] + ['time_limit']

    # Finds the library's TensorBoard writer. The library sets up its logger inside learn(),
    # before this is called, so it exists by now.
    def _on_training_start(self):
        for fmt in self.logger.output_formats:
            if isinstance(fmt, TensorBoardOutputFormat):
                self.writer = fmt.writer
                break
        if self.writer is None:
            raise RuntimeError('EpisodeTensorBoard: the model has no TensorBoard log '
                               '(tensorboard_log not set)')

    # Called after every step. Only the step that ends an episode carries 'episode_summary'.
    def _on_step(self):
        for info in self.locals['infos']:
            s = info.get('episode_summary')
            if s is None:
                continue
            totals = s['reward_totals']
            self.recent.append(s['termination'])
            n = len(self.recent)
            values = {
                # Same return as the episodes.csv column: the sum of all reward terms.
                'return': sum(totals.values()),
                'success': float(s['termination'] == 'success'),
                'mean_f_des_N': s['mean_f_des_N'],
                # NaN when the episode never reached contact; TensorBoard leaves a gap.
                'mean_fn_contact_N': s['mean_fn_contact_N'],
                'peak_f_n_N': s['peak_f_n_N'],
                'peak_F_lat_N': s['peak_F_lat_N'],
                'length_s': s['length_s'],
                'difficulty': s['difficulty'],
                'max_phase': s['max_phase'],
                'max_tilt_deg': s['max_tilt_deg'],
                f'rolling{self.recent.maxlen}_success_rate':
                    sum(t == 'success' for t in self.recent) / n,
            }
            # One curve per reward term, e.g. r_progress.
            values.update({f'r_{k}': v for k, v in totals.items()})
            # Share of each termination reason among the last episodes; written on every
            # episode (0 when absent), so each curve has a point at every episode.
            for r in self.reasons:
                values[f'rolling{self.recent.maxlen}_{r}'] = sum(t == r for t in self.recent) / n
            for k, v in values.items():
                self.writer.add_scalar(f'episode/{k}', float(v), self.num_timesteps)
        return True

    # The library does not close its writer at the end of learn(), so it is still open here;
    # flush it so the last episodes are on disk.
    def _on_training_end(self):
        if self.writer is not None:
            self.writer.flush()


# A training callback that saves the per-cycle force trace of training episodes with a large
# force, at most FORCE_TRACE_PER_WINDOW of them in each window of FORCE_TRACE_WINDOW_STEPS
# timesteps, so traces come from every stage of training, not only the start. main() turns the
# env's trace on before training; the env then puts each finished episode's trace in
# info['force_trace'], and this callback keeps only the ones that qualify. Once a window's
# quota is used up it turns the trace off, so the rest of that window stores nothing per
# cycle, and it turns the trace back on when the next window starts.
class ForceTraces(BaseCallback):
    """Writes force_traces/ep<N>.npz for episodes that overload or peak high, per window."""

    def __init__(self, out_dir, dt_s):
        super().__init__()
        self.out_dir = out_dir
        self.dt_s = dt_s                 # control cycle period [s], saved with each trace
        self.episodes = 0                # counted exactly as EpisodeCsv counts them
        self.saved = 0                   # traces saved in the whole run
        self.window = 0                  # current window = timesteps // FORCE_TRACE_WINDOW_STEPS
        self.saved_in_window = 0         # traces saved in the current window
        self.armed = True                # main() turns the trace on before training starts
        # True while the running episode started before the trace was turned back on: its
        # trace misses the episode's first cycles, so it is not saved.
        self.partial = False

    def _set_armed(self, on):
        """Turn the env's trace on or off, and remember which."""
        self.training_env.env_method('set_force_trace', on)
        self.armed = on

    def _on_step(self):
        # A new window: its quota starts from zero. If the trace was off because the last
        # window's quota ran out, turn it back on. The episode running now began while it was
        # off, so its trace is incomplete; it is skipped (see the loop below).
        window = self.num_timesteps // FORCE_TRACE_WINDOW_STEPS
        if window != self.window:
            self.window = window
            self.saved_in_window = 0
            if not self.armed:
                self._set_armed(True)
                self.partial = True
        for info in self.locals['infos']:
            s = info.get('episode_summary')
            if s is None:
                continue
            trace = info.get('force_trace')
            # Episode number as in the episode column of episodes.csv.
            ep = self.episodes
            self.episodes += 1
            # This episode has ended, so the next one starts with the trace already on (if it
            # is on) and is recorded from its first cycle.
            partial = self.partial
            self.partial = False
            if trace is None or partial or self.saved_in_window >= FORCE_TRACE_PER_WINDOW:
                continue
            if not (s['termination'] in FORCE_TRACE_TERMINATIONS
                    or s['peak_F_N'] > FORCE_TRACE_PEAK_N):
                continue
            os.makedirs(self.out_dir, exist_ok=True)
            # The per-cycle arrays, plus the summary values needed to read them on their own.
            np.savez_compressed(
                os.path.join(self.out_dir, f'ep{ep}.npz'), **trace,
                episode=ep, timesteps=self.num_timesteps, termination=s['termination'],
                plug_type=s['plug_type'], peak_F_N=s['peak_F_N'], peak_f_n_N=s['peak_f_n_N'],
                peak_F_lat_N=s['peak_F_lat_N'], difficulty=s['difficulty'], dt_s=self.dt_s,
                window=self.window)
            self.saved += 1
            self.saved_in_window += 1
            print(f"[force_trace] episode {ep}: {s['termination']}, peak |F| "
                  f"{s['peak_F_N']:.1f} N, peak ||Fx,Fy|| {s['peak_F_lat_N']:.1f} N "
                  f"(window {self.window}: {self.saved_in_window}/{FORCE_TRACE_PER_WINDOW})",
                  flush=True)
            # Quota for this window used up: stop recording until the next window.
            if self.saved_in_window >= FORCE_TRACE_PER_WINDOW and self.armed:
                self._set_armed(False)
        return True


# A training callback for the curriculum: it sets the env's difficulty at the start, counts
# each finished episode's outcome, and raises the difficulty one level when the rule in
# CurriculumLevels says so.
class Curriculum(BaseCallback):
    """Moves the GIVEN-frame error difficulty up through the curriculum levels."""

    def __init__(self, levels):
        super().__init__()
        self.levels = levels
        self.episodes = 0

    # The library resets the env for the first episode BEFORE this is called, so main() sets
    # the starting difficulty on the env before training; this only reports it.
    def _on_training_start(self):
        print(f'[curriculum] start at difficulty {self.levels.difficulty}', flush=True)

    # Called after every step. Only steps that end an episode carry 'episode_summary'.
    # Note: the library resets the env right after the step that ends an episode, before this
    # callback runs, so the episode after a level change still uses the old difficulty; the
    # CSV's difficulty column records what each episode really used.
    def _on_step(self):
        for info in self.locals['infos']:
            s = info.get('episode_summary')
            if s is None:
                continue
            self.episodes += 1
            old = self.levels.difficulty
            if self.levels.record(s['termination'] == 'success'):
                self.training_env.env_method('set_difficulty', self.levels.difficulty)
                print(f'[curriculum] difficulty {old} -> {self.levels.difficulty} after '
                      f'episode {self.episodes}, step {self.num_timesteps}', flush=True)
        return True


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


# The demonstration buckets in the fixed order of the rotation: every plug type at
# difficulty 0 first, then every plug type at difficulty 1.
def demo_buckets():
    return [(p, d) for d in DEMO_DIFFICULTIES for p in PLUG_TYPES]


# Short name of a bucket for printouts and demo_episodes.csv, e.g. 'nema3@d0'.
def bucket_name(plug_type, difficulty):
    return f'{plug_type}@d{difficulty:g}'


# Plays the scripted teacher in `env` and adds every transition to the SAC replay buffer.
#
# The episodes are spread over the buckets of demo_buckets(). Each new episode goes to the
# next bucket after the one the last episode used, skipping buckets that already have
# `successes_per_bucket` successes. The plug type is set through the reset options and the
# difficulty with env.set_difficulty; the seed is DEMO_SEED_START + the episode's index in
# play order. Before each new episode it stops if every bucket is full, or if `max_steps`
# transitions are already in (cap). An episode, once started, is always played to its end.
#
# Every episode goes into the buffer, success or not. The env's difficulty is put back as it
# was afterwards, even if something fails partway. With `csv_path`, one row per episode is
# written there (DEMO_CSV_FIELDS). Returns the statistics written to config.json.
def add_demonstrations(model, env, teacher, successes_per_bucket, max_steps, csv_path=None):
    buckets = demo_buckets()
    # Running totals for each bucket, in the same order as `buckets`.
    per_bucket = [dict(plug_type=p, difficulty=d, episodes=0, successes=0, transitions=0,
                       terminations=collections.Counter(), seeds=[]) for p, d in buckets]
    old_difficulty = env.difficulty
    steps = 0
    seeds = []
    terminations = collections.Counter()
    # Index of the bucket the last episode used; -1 so the first episode takes bucket 0.
    last = -1
    cap_hit = False
    csv_file = writer = None
    try:
        if csv_path is not None:
            csv_file = open(csv_path, 'w', newline='')
            writer = csv.DictWriter(csv_file, fieldnames=DEMO_CSV_FIELDS)
            writer.writeheader()
        while True:
            # Stop when every bucket has its quota ...
            if all(b['successes'] >= successes_per_bucket for b in per_bucket):
                break
            # ... or when the cap is reached with some buckets still short.
            if steps >= max_steps:
                cap_hit = True
                break
            # The next bucket after the last one used that is not yet full, wrapping round.
            n = len(buckets)
            i = next(j % n for j in range(last + 1, last + 1 + n)
                     if per_bucket[j % n]['successes'] < successes_per_bucket)
            last = i
            plug_type, difficulty = buckets[i]
            b = per_bucket[i]

            # Set up the episode exactly as baseline_centering.run_episode does: reset the env
            # (difficulty first, since reset draws the frame error with it), then the teacher.
            seed = DEMO_SEED_START + len(seeds)
            seeds.append(seed)
            env.set_difficulty(difficulty)
            obs, _ = env.reset(seed=seed, options={'plug_type': plug_type})
            teacher.reset()
            length = 0
            while True:
                action = teacher.act(obs)
                next_obs, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated
                # The buffer takes one row per parallel env, so each value gets a leading
                # axis of length 1. The action needs no rescaling: the action space is
                # already [-1, 1], which is what SAC stores. TimeLimit.truncated marks a
                # time-out, so SAC still bootstraps from next_obs there instead of treating
                # it as a true end. next_obs is the real last observation of the episode,
                # because this loop resets the env itself.
                model.replay_buffer.add(
                    obs[None], next_obs[None], np.asarray(action)[None],
                    np.array([reward], dtype=np.float32), np.array([done]),
                    [{'TimeLimit.truncated': bool(truncated and not terminated)}])
                steps += 1
                length += 1
                obs = next_obs
                if done:
                    break

            # Book the finished episode in its bucket and in the totals.
            s = info['episode_summary']
            success = s['termination'] == 'success'
            b['episodes'] += 1
            b['successes'] += int(success)
            b['transitions'] += length
            b['terminations'][s['termination']] += 1
            b['seeds'].append(seed)
            terminations[s['termination']] += 1
            if writer is not None:
                # Return computed as in baseline_centering: the sum of all reward terms.
                writer.writerow(dict(
                    episode=len(seeds) - 1, bucket=bucket_name(plug_type, difficulty), seed=seed,
                    plug_type=plug_type, difficulty=difficulty, termination=s['termination'],
                    success=int(success), length_steps=length,
                    **{'return': sum(s['reward_totals'].values())}))
                csv_file.flush()
            if success and b['successes'] == successes_per_bucket:
                print(f'[demo] bucket {bucket_name(plug_type, difficulty)} full after '
                      f"{b['episodes']} episodes ({steps} transitions in total)", flush=True)
    finally:
        env.set_difficulty(old_difficulty)
        if csv_file is not None:
            csv_file.close()

    # Buckets that did not reach the quota (only possible when the cap stopped it).
    short = [dict(bucket=bucket_name(b['plug_type'], b['difficulty']), successes=b['successes'])
             for b in per_bucket if b['successes'] < successes_per_bucket]
    successes = terminations.get('success', 0)
    stats = dict(
        teacher=type(teacher).__name__,
        teacher_constants=teacher.constants(),
        successes_per_bucket=successes_per_bucket,
        max_steps=max_steps,
        cap_hit=cap_hit,
        short_buckets=short,
        buckets=[dict(b, terminations=dict(sorted(b['terminations'].items())))
                 for b in per_bucket],
        episodes=len(seeds),
        successes=successes,
        success_rate=successes / len(seeds) if seeds else 0.0,
        transitions=steps,
        terminations=dict(sorted(terminations.items())),
        seeds=seeds,
    )

    # Summary table: one line per bucket, then the totals.
    print(f'[demo] {stats["teacher"]}: {steps} transitions from {len(seeds)} episodes, '
          f'{successes} successes', flush=True)
    for b in stats['buckets']:
        print(f"[demo]   {bucket_name(b['plug_type'], b['difficulty']):12s} "
              f"episodes {b['episodes']:4d}  successes {b['successes']:3d}  "
              f"transitions {b['transitions']:7d}  {b['terminations']}", flush=True)
    if cap_hit:
        print(f'[demo] cap of {max_steps} transitions reached; short buckets: '
              + ', '.join(f"{x['bucket']} {x['successes']}/{successes_per_bucket}"
                          for x in short), flush=True)
    return stats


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
    # With the curriculum, the env starts at the first level before the first reset. Without
    # it, the env keeps its default difficulty of 1.0 (the full GIVEN-frame error ranges).
    levels = CurriculumLevels() if args.curriculum else None
    if levels is not None:
        env.set_difficulty(levels.difficulty)
    model = SAC('MlpPolicy', env, gamma=SAC_GAMMA, seed=args.seed,
                tensorboard_log=os.path.join(out_dir, 'tb'), verbose=0)

    # Demonstrations go into the replay buffer before training. learn() later resets the env
    # with the seed SAC stored when it was built, so the training episodes are the same
    # whether or not demonstrations ran first.
    demo = (add_demonstrations(model, env, AlignTeacher(), args.demo_successes,
                               args.demo_max_steps,
                               csv_path=os.path.join(out_dir, 'demo_episodes.csv'))
            if args.demos else None)

    # Everything needed to understand or repeat this run later: the arguments, the SAC
    # settings actually in use, the observation and action sizes, library versions, and the
    # git state of both this repository and the body's repository.
    config = dict(
        started=stamp,
        args=vars(args),
        out_dir=out_dir,
        algorithm='SAC',
        policy='MlpPolicy',
        # Which version of the environment's reward this run was trained with.
        reward_version=REWARD_VERSION,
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
        # The curriculum rule in use, or only enabled=False when it is off.
        curriculum=(dict(enabled=True, levels=list(levels.levels), window=levels.window,
                         promote_at=levels.promote_at, start_level=levels.difficulty)
                    if levels is not None else dict(enabled=False)),
        # The demonstration episodes (None without --demos).
        demo=demo,
        # When a training episode's per-cycle force trace is saved.
        force_traces=dict(per_window=FORCE_TRACE_PER_WINDOW,
                          window_steps=FORCE_TRACE_WINDOW_STEPS,
                          terminations=list(FORCE_TRACE_TERMINATIONS),
                          peak_F_above_N=FORCE_TRACE_PEAK_N),
    )
    # Written before training starts (after the demonstrations), so it exists even if
    # training crashes.
    with open(os.path.join(out_dir, 'config.json'), 'w') as f:
        json.dump(config, f, indent=2)

    # Turn the env's per-cycle force trace on for training (after the demonstrations, so
    # none of their episodes is traced); ForceTraces turns it off while a window's quota is
    # used up and back on at the next window.
    env.set_force_trace(True)

    # The callbacks that run during training: periodic model checkpoints, the per-episode CSV,
    # the per-episode TensorBoard points, the force traces, the speed printout, and the
    # curriculum when it is on.
    callback_list = [
        CheckpointCallback(save_freq=args.checkpoint_every,
                           save_path=os.path.join(out_dir, 'checkpoints'), name_prefix='sac'),
        EpisodeCsv(os.path.join(out_dir, 'episodes.csv')),
        EpisodeTensorBoard(),
        ForceTraces(os.path.join(out_dir, 'force_traces'), env.body.dt_s),
        WallClock(),
    ]
    if levels is not None:
        callback_list.append(Curriculum(levels))
    callbacks = CallbackList(callback_list)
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
