"""Decision lifecycle for the local V10.1 simulation. Times are monotonic seconds."""
from dataclasses import dataclass

@dataclass
class DecisionWindow:
    human_window_s: float = 5.0
    episode_id: int = 0
    pending: bool = False
    seen_alert: bool = False
    alert_at: float | None = None
    human_deadline: float | None = None
    initial_evidence: dict | None = None

    def observe(self, eligible, now, evidence):
        """Latch a rising edge; clearing the raw alert does not close the event."""
        opened = bool(eligible and not self.seen_alert and not self.pending)
        self.seen_alert = bool(eligible)
        if opened:
            self.episode_id += 1
            self.pending = True
            self.alert_at = now
            self.human_deadline = None
            self.initial_evidence = dict(evidence)
        return opened

    def assign_human(self, now):
        if self.pending:
            self.human_deadline = now + self.human_window_s

    def human_expired(self, now):
        return self.pending and self.human_deadline is not None and now >= self.human_deadline

    def accepts_human(self, clicked, owner_since, episode_token):
        return (self.pending and episode_token == self.episode_id and
                self.human_deadline is not None and owner_since <= clicked <= self.human_deadline)

    def close(self):
        self.pending = False
        self.human_deadline = None
        # Keep the edge state: a sustained alert cannot open a new event until it clears.


def human_enabled(mode, owner, pending, running):
    return bool(running and ((owner == 'HUMAN' and pending) or
                             (mode == 'human-only' and owner == 'MONITORING' and not pending)))
