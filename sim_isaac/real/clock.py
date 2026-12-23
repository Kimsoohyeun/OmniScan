"""두 팔이 함께 사용하는 60Hz 제어 시계."""

import time


class TickClock:
    period = 1 / 60
    late_s = 0.002  # sleep은 늘 조금 늦게 깨므로 이보다 늦은 틱만 센다

    def __init__(self, now=time.monotonic, sleep=time.sleep):
        self.now, self.sleep = now, sleep
        self.ticks = self.late_ticks = 0
        self.max_delay_s = 0.0
        self._last = now()

    def reset_deadline(self):
        self._last = self.now()

    def wait(self) -> float:
        """다음 틱 시각을 반환한다. 지연되면 실제 틱 시각부터 다시 센다."""
        deadline = self._last + self.period
        current = self.now()
        while current < deadline:
            self.sleep(deadline - current)
            current = self.now()
        delay = current - deadline
        self.max_delay_s = max(self.max_delay_s, delay)
        if delay > self.late_s:
            self.late_ticks += 1
        self._last = current
        self.ticks += 1
        return current
