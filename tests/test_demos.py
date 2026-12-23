"""add_demonstrations in scripts/train_sac.py: the bucket rotation, the stop rules, that every
transition reaches the replay buffer, and that the env's difficulty is put back. Needs no body:
a fake env plays scripted episode outcomes, a fake teacher returns zero actions, and a fake
model records what goes into its replay buffer.

See test_demos.md for what each test proves and what it does not.
"""

import collections
import csv
import os
import sys

import numpy as np
import pytest

# train_sac imports torch and stable-baselines3, which are only in the training venv (not in
# CI). Without them this whole file is skipped.
pytest.importorskip('stable_baselines3')

from portable_force_skill import contract as C  # noqa: E402
from portable_force_skill.tasks.plug_socket import PLUG_TYPES  # noqa: E402

# train_sac is a script, not part of the package, so put scripts/ on the import path.
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                'scripts'))
import train_sac as T  # noqa: E402

# Short episode lengths for the scripted outcomes [policy steps].
LEN_OK = 3        # a success
LEN_FAIL = 5      # a failure that is not a time-out
LEN_TIMEOUT = 7   # a time-out (truncated, not terminated)


class FakeEnv:
    """Plays scripted episodes. `outcome(bucket, k)` gives the termination of the k-th episode
    (k = 0, 1, ...) played in `bucket` = (plug_type, difficulty): 'success', 'time_limit' or any
    other abort name. Records every reset as (seed, plug_type, difficulty)."""

    def __init__(self, outcome, difficulty=1.0, raise_on_reset=None):
        self.outcome = outcome
        self.difficulty = difficulty
        self.raise_on_reset = raise_on_reset   # raise on this reset number (0 = first)
        self.resets = []
        self.played = collections.Counter()    # episodes started per bucket

    def set_difficulty(self, d):
        self.difficulty = float(d)

    def reset(self, *, seed=None, options=None):
        if self.raise_on_reset == len(self.resets):
            raise RuntimeError('fake failure')
        bucket = (options['plug_type'], self.difficulty)
        self.resets.append((seed, options['plug_type'], self.difficulty))
        self.termination = self.outcome(bucket, self.played[bucket])
        self.played[bucket] += 1
        self.length = {'success': LEN_OK, 'time_limit': LEN_TIMEOUT}.get(self.termination,
                                                                        LEN_FAIL)
        self.k = 0
        return self._obs(), {}

    def _obs(self):
        # The step count in every entry, so each transition is recognisable in the buffer.
        return np.full(C.OBS_DIM, float(self.k), dtype=np.float32)

    def step(self, action):
        self.k += 1
        last = self.k == self.length
        terminated = last and self.termination != 'time_limit'
        truncated = last and self.termination == 'time_limit'
        info = {}
        if last:
            info['episode_summary'] = dict(termination=self.termination,
                                           reward_totals=dict(progress=1.0, time=-0.5))
        return self._obs(), 1.0, terminated, truncated, info


class FakeTeacher:
    """Zero actions; counts reset() calls and the acts since the last reset."""

    def __init__(self):
        self.resets = 0
        self.acts_since_reset = 0
        self.acts_before_first_reset = 0

    def reset(self):
        self.resets += 1
        self.acts_since_reset = 0

    def act(self, obs):
        if self.resets == 0:
            self.acts_before_first_reset += 1
        self.acts_since_reset += 1
        return np.zeros(C.ACTION_DIM, dtype=np.float32)

    @staticmethod
    def constants():
        return dict(GAIN=1.0)


class FakeBuffer:
    def __init__(self):
        self.rows = []

    def add(self, obs, next_obs, action, reward, done, infos):
        self.rows.append(dict(obs=obs, next_obs=next_obs, action=action, reward=reward,
                              done=done, infos=infos))


class FakeModel:
    def __init__(self):
        self.replay_buffer = FakeBuffer()


def run(outcome, quota, cap, difficulty=1.0, csv_path=None):
    env, teacher, model = FakeEnv(outcome, difficulty), FakeTeacher(), FakeModel()
    stats = T.add_demonstrations(model, env, teacher, quota, cap, csv_path=csv_path)
    return env, teacher, model, stats


def test_rotation_skips_full_buckets_and_stops():
    # Every bucket succeeds every time, except (nema3, 1.0), which succeeds only on every
    # third episode. Quota 2.
    hard = ('nema3', 1.0)

    def outcome(bucket, k):
        if bucket == hard:
            return 'success' if k % 3 == 2 else 'time_limit'
        return 'success'

    env, _, _, stats = run(outcome, quota=2, cap=10**9)
    buckets = T.demo_buckets()
    assert buckets == [(p, d) for d in (0.0, 1.0) for p in PLUG_TYPES]
    visited = [(p, d) for _, p, d in env.resets]
    # Two full rotations over all 8 buckets fill every bucket but the hard one (1 failure,
    # then 1 failure in the second rotation). After that only the hard bucket is open, so
    # every further episode goes there until its 2nd success (its 6th episode, k = 5).
    expected = buckets + buckets + [hard] * 4
    assert visited == expected
    assert stats['cap_hit'] is False
    assert stats['short_buckets'] == []
    assert all(b['successes'] == 2 for b in stats['buckets'])
    hard_stats = stats['buckets'][buckets.index(hard)]
    assert hard_stats['episodes'] == 6
    assert hard_stats['terminations'] == {'success': 2, 'time_limit': 4}
    assert stats['episodes'] == len(expected)


def test_cap_stops_and_reports_short_buckets(capsys):
    # (rect1, 1.0) never succeeds; every other bucket always succeeds. Quota 3, cap 60.
    never = ('rect1', 1.0)

    def outcome(bucket, k):
        return 'lateral' if bucket == never else 'success'

    env, _, _, stats = run(outcome, quota=3, cap=60)
    # Each full rotation adds 7 * LEN_OK + LEN_FAIL = 26 transitions: 52 after two. The cap
    # is checked before every episode, so the third rotation starts: nema3@d0 (55),
    # nema2@d0 (58), rect1@d0 (61). That episode crosses 60 and is still played to its end;
    # then the run stops before round1@d0.
    buckets = T.demo_buckets()
    assert [(p, d) for _, p, d in env.resets] == buckets + buckets + buckets[:3]
    assert stats['transitions'] == 61
    assert stats['cap_hit'] is True
    # Short: round1@d0 (2 successes), every d=1 bucket (2 each), and rect1@d1 (0).
    short = [x['bucket'] for x in stats['short_buckets']]
    assert short == ['round1@d0', 'nema3@d1', 'nema2@d1', 'rect1@d1', 'round1@d1']
    assert stats['short_buckets'][3] == dict(bucket='rect1@d1', successes=0)
    out = capsys.readouterr().out
    assert 'cap of 60 transitions reached' in out
    assert f'{T.bucket_name(*never)} 0/3' in out


def test_every_transition_reaches_buffer(tmp_path):
    # Mixed outcomes, failures and time-outs included: by episode index within the bucket,
    # success / abort / time-out / success.
    seq = ('success', 'overload', 'time_limit', 'success')

    def outcome(bucket, k):
        return seq[k % len(seq)]

    csv_path = tmp_path / 'demo_episodes.csv'
    env, teacher, model, stats = run(outcome, quota=2, cap=10**9, csv_path=csv_path)
    rows = model.replay_buffer.rows
    lengths = [{'success': LEN_OK, 'time_limit': LEN_TIMEOUT}.get(t, LEN_FAIL)
               for t in (outcome((p, d), k) for (p, d), k in _replayed(env))]
    # Every step of every episode, failures included, is one buffer row.
    assert len(rows) == sum(lengths) == stats['transitions']
    assert sum(b['transitions'] for b in stats['buckets']) == len(rows)
    # done only on each episode's last row; TimeLimit.truncated only on time-outs.
    i = 0
    for (p, d), k in _replayed(env):
        term = outcome((p, d), k)
        length = {'success': LEN_OK, 'time_limit': LEN_TIMEOUT}.get(term, LEN_FAIL)
        ep = rows[i:i + length]
        i += length
        assert [bool(r['done'][0]) for r in ep] == [False] * (length - 1) + [True]
        trunc = [r['infos'][0]['TimeLimit.truncated'] for r in ep]
        assert trunc == [False] * (length - 1) + [term == 'time_limit']
        # The rows of an episode follow each other: next_obs of one is obs of the next.
        for a, b in zip(ep, ep[1:]):
            assert np.array_equal(a['next_obs'], b['obs'])
        assert ep[0]['obs'][0, 0] == 0.0
    # Seeds are DEMO_SEED_START + play index, and the plug type went in through the options.
    seeds = [s for s, _, _ in env.resets]
    assert seeds == [T.DEMO_SEED_START + j for j in range(len(seeds))] == stats['seeds']
    # The teacher was reset once per episode, before its first act.
    assert teacher.resets == len(seeds)
    assert teacher.acts_before_first_reset == 0
    # demo_episodes.csv: one row per episode, in play order, matching the resets.
    with open(csv_path, newline='') as f:
        csv_rows = list(csv.DictReader(f))
    assert tuple(csv_rows[0]) == T.DEMO_CSV_FIELDS
    assert len(csv_rows) == len(seeds)
    for j, (r, (seed, p, d)) in enumerate(zip(csv_rows, env.resets)):
        assert int(r['episode']) == j and int(r['seed']) == seed
        assert r['plug_type'] == p and float(r['difficulty']) == d
        assert r['bucket'] == T.bucket_name(p, d)
        assert int(r['success']) == (r['termination'] == 'success')
        assert float(r['return']) == 0.5
    assert sum(int(r['length_steps']) for r in csv_rows) == len(rows)


def _replayed(env):
    """(bucket, k) of every episode the fake env played, in play order."""
    seen = collections.Counter()
    out = []
    for _, p, d in env.resets:
        out.append(((p, d), seen[(p, d)]))
        seen[(p, d)] += 1
    return out


def test_difficulty_restored():
    def outcome(bucket, k):
        return 'success'

    # After a normal run, the difficulty is what it was before, not the last bucket's.
    env, _, _, _ = run(outcome, quota=1, cap=10**9, difficulty=0.6)
    assert env.difficulty == 0.6
    assert {d for _, _, d in env.resets} == {0.0, 1.0}

    # Also when something fails partway: here the 4th reset raises.
    env = FakeEnv(outcome, difficulty=0.6, raise_on_reset=3)
    with pytest.raises(RuntimeError):
        T.add_demonstrations(FakeModel(), env, FakeTeacher(), 1, 10**9)
    assert env.difficulty == 0.6
