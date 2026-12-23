"""Limits for visitors who use the key of the app's owner."""
import os
import threading
from datetime import datetime, timezone

DEFAULTS = {
    "QUESTIONS_PER_VISIT": 15,
    "QUESTIONS_PER_DAY": 50,
    "BRIEFS_PER_VISIT": 1,
    "BRIEFS_PER_DAY": 3,
}


def get_limit(name):
    try:
        return max(0, int(os.environ.get(name, DEFAULTS[name])))
    except ValueError:
        return DEFAULTS[name]


class DailyLimit:
    """Counts what all visitors use together. Starts again each day (UTC) and when the app restarts."""

    def __init__(self):
        self.lock = threading.Lock()
        self.day, self.used = None, {}

    def take(self, name):
        with self.lock:
            today = datetime.now(timezone.utc).date()
            if self.day != today:
                self.day, self.used = today, {}
            if self.used.get(name, 0) >= get_limit(name):
                return False
            self.used[name] = self.used.get(name, 0) + 1
            return True
