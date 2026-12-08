"""Curriculum levels for the GIVEN-frame error: when to make the task harder.

The difficulty d scales only the GIVEN-frame error of the insertion env (see
InsertionEnv.set_difficulty). Training starts at the first level and moves up one level once
the last WINDOW episodes played at the current level reach a success rate of PROMOTE_AT. It
never moves down, and stays at the last level once there.

This module only keeps the count; it knows nothing about the env or the training library, so
the rule can be tested on its own.
"""

from collections import deque

# Difficulty levels, in order. 0 = GIVEN frame equals the TRUE socket pose; 1 = full ranges.
LEVELS = (0.0, 0.25, 0.5, 0.75, 1.0)
# Episodes at the current level that the success rate is measured over.
WINDOW = 100
# Success rate over that window needed to move up one level.
PROMOTE_AT = 0.5


class CurriculumLevels:
    """Tracks the current level from a stream of episode outcomes."""

    def __init__(self, levels=LEVELS, window=WINDOW, promote_at=PROMOTE_AT):
        if len(levels) == 0 or list(levels) != sorted(levels):
            raise ValueError('curriculum: levels must be a non-empty increasing sequence')
        if window < 1 or not 0.0 <= promote_at <= 1.0:
            raise ValueError('curriculum: window must be >= 1 and promote_at in [0, 1]')
        self.levels = tuple(float(x) for x in levels)
        self.window = int(window)
        self.promote_at = float(promote_at)
        self.level_index = 0
        # Outcomes of the most recent episodes at the current level only; the oldest drops
        # out once `window` are stored.
        self._recent = deque(maxlen=self.window)

    @property
    def difficulty(self):
        return self.levels[self.level_index]

    @property
    def at_top(self):
        return self.level_index == len(self.levels) - 1

    def success_rate(self):
        """Success rate over the stored episodes at the current level (0 when none yet)."""
        return sum(self._recent) / len(self._recent) if self._recent else 0.0

    def record(self, success):
        """Add one finished episode's outcome. Returns True when this moved the level up."""
        if self.at_top:
            return False
        self._recent.append(bool(success))
        # Move up only with a full window at this level and a high enough success rate.
        if len(self._recent) == self.window and self.success_rate() >= self.promote_at:
            self.level_index += 1
            # Each level is judged on its own episodes, so the count starts again.
            self._recent.clear()
            return True
        return False
