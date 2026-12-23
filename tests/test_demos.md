# test_demos

Tests for `add_demonstrations` in `scripts/train_sac.py`, which fills the SAC replay buffer
with scripted-teacher episodes before training, balanced over buckets: every plug type at
difficulty 0 and at difficulty 1. None of the tests needs a body. A fake env plays scripted
episode outcomes (a success lasts 3 steps, an abort 5, a time-out 7), a fake teacher returns
zero actions, and a fake model records every row added to its replay buffer.

`train_sac` imports torch and stable-baselines3, which only the training venv has, so the
whole file is skipped where they are missing (CI).

The bucket order is fixed: nema3, nema2, rect1, round1 at difficulty 0, then the same four at
difficulty 1, written `nema3@d0` … `round1@d1`.

## 1. `test_rotation_skips_full_buckets_and_stops`

**Goal.** Each new episode goes to the next bucket in the fixed order, full buckets are
skipped, and the demonstrations stop as soon as every bucket has its quota.

**Case.** Quota 2. Every bucket always succeeds, except `nema3@d1`, which succeeds only on its
third, sixth, … episode (time-outs otherwise). No cap in reach.

**Expected.** Two full rotations over all 8 buckets, then four more episodes, all in
`nema3@d1`, the only bucket still open. That bucket ends with 6 episodes (2 successes,
4 time-outs). Every bucket has exactly 2 successes, `cap_hit` is False and no bucket is short.

**Not proven.** That the real teacher reaches the quotas; that is what the smoke run shows.

## 2. `test_cap_stops_and_reports_short_buckets`

**Goal.** The cap stops the demonstrations at an episode boundary, the episode that crosses
it is still played to its end, and the short buckets are reported.

**Case.** Quota 3, cap 60 transitions. `rect1@d1` always aborts ('lateral'); every other
bucket always succeeds.

**Expected.** Two full rotations (52 transitions), then `nema3@d0`, `nema2@d0` and `rect1@d0`
(61 transitions: the last one crosses 60 and still ends). Then it stops. `cap_hit` is True;
the short buckets are `round1@d0`, `nema3@d1`, `nema2@d1`, `rect1@d1` (0 successes) and
`round1@d1`, in bucket order; the printout says the cap was reached and shows `rect1@d1 0/3`.

## 3. `test_every_transition_reaches_buffer`

**Goal.** Every step of every demonstration episode goes into the replay buffer, failures
included, with the right end-of-episode flags, and demo_episodes.csv matches what was played.

**Case.** Quota 2. In every bucket the episodes go success, overload, time-out, success, ….

**Expected.**
- One buffer row per step of every episode played; the total equals the reported transitions
  and the sum over the buckets.
- `done` is set only on each episode's last row; `TimeLimit.truncated` is set only on the last
  row of a time-out, so SAC still bootstraps there.
- Within an episode, each row's next observation is the following row's observation.
- Seeds are 10000, 10001, … in play order; the plug type reached the env through the reset
  options; the teacher was reset once per episode and never acted before its first reset.
- demo_episodes.csv has the expected columns and one row per episode, in play order, with the
  episode's seed, bucket, plug type, difficulty, outcome, length and return (the sum of the
  reward terms).

## 4. `test_difficulty_restored`

**Goal.** After the demonstrations the env is back at the difficulty it had before, so
training (or the curriculum) starts where it was set.

**Case.** The env starts at difficulty 0.6. Once a normal run with quota 1, and once a run in
which the env's fourth reset raises an error.

**Expected.** The episodes were played at difficulties 0 and 1 only, and afterwards the env's
difficulty is 0.6 in both cases.
