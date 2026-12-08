# test_curriculum

Tests for `portable_force_skill.curriculum.CurriculumLevels`, the rule that decides when the
curriculum raises the GIVEN-frame error difficulty. The tests feed it hand-made success/failure
outcomes; they need no body or training library, so they also run in CI.

The rule: levels 0, 0.25, 0.5, 0.75, 1.0, starting at 0. After each finished episode, if the
last 100 episodes played at the current level have a success rate of at least 50 %, move up one
level. The count starts again at each level. Never move down; stay at 1.0 once there.

## 1. `test_defaults`

**Goal.** The module's constants are the approved rule: five levels from 0 to 1, a window of
100 episodes, a threshold of 0.5, starting at difficulty 0.

## 2. `test_moves_up_only_after_a_full_window`

**Goal.** A high success rate alone is not enough; the level needs 100 episodes first.

**Case.** 99 successes leave the level at 0. The 100th success moves it to 0.25.

## 3. `test_threshold_is_over_the_last_100_episodes`

**Goal.** The threshold is ≥ 50 % (not > 50 %), measured over the most recent 100 episodes.

**Case.** 100 episodes with 49 successes (the first one a failure): no move. One more success
pushes that first failure out of the window, leaving 50 successes in the last 100: moves up.

## 4. `test_count_starts_again_at_each_level`

**Goal.** Each level is judged on its own episodes; outcomes from a lower level do not carry
over.

**Case.** After moving to 0.25 on 100 successes, 99 more successes do not move it; the 100th
at 0.25 moves it to 0.5.

## 5. `test_never_moves_down_and_stops_at_the_top`

**Goal.** Failures never lower the level, and the top level is final.

**Case.** 300 failures at 0.25 leave it at 0.25. After climbing to 1.0, 300 more successes
leave it at 1.0.

## Does not prove

- That the training script calls the rule correctly. The script's `Curriculum` callback was
  checked by a 300-step training run starting at difficulty 0, not by a test here.
- That the env uses the difficulty: see test_insertion_env.md §5–§8.
