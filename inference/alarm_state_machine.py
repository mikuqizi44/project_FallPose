"""Stateful alarm logic shared by offline video and the future PyQt app."""

from __future__ import annotations

from dataclasses import dataclass


NORMAL = "NORMAL"
SUSPECTED = "SUSPECTED"
CONFIRMED = "CONFIRMED"
RECOVERY = "RECOVERY"


@dataclass(frozen=True)
class AlarmDecision:
    state: str
    changed: bool
    alarm_triggered: bool
    event_id: int | None
    consecutive_high: int


class AlarmStateMachine:
    """Convert noisy window probabilities into one alarm per fall event."""

    def __init__(
        self,
        probability_threshold: float,
        consecutive_windows: int,
        recovery_threshold: float | None = None,
        recovery_windows: int = 2,
    ) -> None:
        self.probability_threshold = probability_threshold
        self.consecutive_windows = consecutive_windows
        self.recovery_threshold = (
            probability_threshold * 0.6
            if recovery_threshold is None
            else recovery_threshold
        )
        self.recovery_windows = recovery_windows
        self.state = NORMAL
        self.consecutive_high = 0
        self.consecutive_low = 0
        self.event_counter = 0
        self.event_id: int | None = None

    def reset(self) -> None:
        self.state = NORMAL
        self.consecutive_high = 0
        self.consecutive_low = 0
        self.event_id = None

    def update(self, probability: float, posture_ok: bool) -> AlarmDecision:
        previous = self.state
        alarm_triggered = False
        high = probability >= self.probability_threshold

        if self.state == NORMAL:
            if high:
                self.consecutive_high = 1
                if self.consecutive_high >= self.consecutive_windows and posture_ok:
                    self.state = CONFIRMED
                    self.event_counter += 1
                    self.event_id = self.event_counter
                    self.consecutive_low = 0
                    alarm_triggered = True
                else:
                    self.state = SUSPECTED
        elif self.state == SUSPECTED:
            if high:
                self.consecutive_high += 1
                if self.consecutive_high >= self.consecutive_windows and posture_ok:
                    self.state = CONFIRMED
                    self.event_counter += 1
                    self.event_id = self.event_counter
                    self.consecutive_low = 0
                    alarm_triggered = True
            else:
                self.reset()
        elif self.state == CONFIRMED:
            if probability < self.recovery_threshold:
                self.consecutive_low += 1
                if self.consecutive_low >= self.recovery_windows:
                    self.state = RECOVERY
            else:
                self.consecutive_low = 0
        elif self.state == RECOVERY:
            if high:
                self.state = SUSPECTED
                self.consecutive_high = 1
                self.consecutive_low = 0
                self.event_id = None
            else:
                self.state = NORMAL
                self.consecutive_high = 0
                self.consecutive_low = 0
                self.event_id = None

        return AlarmDecision(
            state=self.state,
            changed=self.state != previous,
            alarm_triggered=alarm_triggered,
            event_id=self.event_id,
            consecutive_high=self.consecutive_high,
        )
