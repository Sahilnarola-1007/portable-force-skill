"""The curriculum level rule, CurriculumLevels, fed hand-made episode outcomes. Needs no body.

See test_curriculum.md for what each test proves and what it does not.
"""

from portable_force_skill.curriculum import LEVELS, PROMOTE_AT, WINDOW, CurriculumLevels


def feed(cur, outcomes):
    """Record each outcome in turn; return the list of record() results."""
    return [cur.record(o) for o in outcomes]


def test_defaults():
    # The rule as approved: five levels from 0 to 1, 100 episodes, 50 %.
    assert LEVELS == (0.0, 0.25, 0.5, 0.75, 1.0)
    assert WINDOW == 100 and PROMOTE_AT == 0.5
    assert CurriculumLevels().difficulty == 0.0


def test_moves_up_only_after_a_full_window():
    cur = CurriculumLevels()
    # 99 successes: a perfect rate, but not yet 100 episodes at this level.
    assert not any(feed(cur, [True] * 99))
    assert cur.difficulty == 0.0
    # The 100th episode completes the window.
    assert cur.record(True)
    assert cur.difficulty == 0.25


def test_threshold_is_over_the_last_100_episodes():
    cur = CurriculumLevels()
    # 100 episodes with 49 successes: 49 %, no move.
    assert not any(feed(cur, [False] + [True] * 49 + [False] * 50))
    assert cur.difficulty == 0.0
    # One more success pushes the oldest outcome (a failure) out of the window:
    # the last 100 now hold 50 successes = 50 %, which moves up.
    assert cur.record(True)
    assert cur.difficulty == 0.25


def test_count_starts_again_at_each_level():
    cur = CurriculumLevels()
    feed(cur, [True] * 100)
    assert cur.difficulty == 0.25
    # The 100 successes at level 0 do not count at level 0.25.
    assert not any(feed(cur, [True] * 99))
    assert cur.difficulty == 0.25
    assert cur.record(True)
    assert cur.difficulty == 0.5


def test_never_moves_down_and_stops_at_the_top():
    cur = CurriculumLevels()
    feed(cur, [True] * 100)
    # 300 failures at 0.25: stays at 0.25.
    assert not any(feed(cur, [False] * 300))
    assert cur.difficulty == 0.25
    # Climb to the top level, then keep succeeding: stays at 1.0.
    for _ in range(3):
        feed(cur, [True] * 100)
    assert cur.difficulty == 1.0
    assert not any(feed(cur, [True] * 300))
    assert cur.difficulty == 1.0
