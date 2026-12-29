"""
Dynamic resampling controller for RePaint (version 3).

dynamic_schedule() yields the same kind of time sequence as
scheduler.get_schedule_jump(), but at every jump point it asks the controller
how many resampling rounds to do there, so the decision can use what happened
earlier in the same sampling run.
"""


def dynamic_schedule(controller, t_T=250, jump_length=10):
    """Yield the diffusion times one by one: down by 1, and at every jump point
    (0, 10, ..., t_T - 2 * jump_length) controller.n_rounds(t) times up by
    jump_length and back down. With a controller that always answers r - 1
    this is exactly get_schedule_jump(t_T, 1, jump_length, r)."""
    t = t_T
    while t >= 1:
        t -= 1
        yield t
        if t < t_T - jump_length and t % jump_length == 0:
            for _ in range(controller.n_rounds(t)):
                for _ in range(jump_length):
                    t += 1
                    yield t
                for _ in range(jump_length):
                    t -= 1
                    yield t
    yield -1


class FixedController:
    """The same number of rounds at every jump point (r - 1). Used to check
    that the dynamic schedule reproduces fixed-r RePaint exactly."""

    def __init__(self, r):
        self.r = r

    def observe(self, t, d):
        pass

    def n_rounds(self, t):
        return self.r - 1


class SignalController:
    """Version 3. Late jump points (t < split) always get `base` rounds.
    Early jump points (t >= split) get min_rounds..max_rounds rounds, chosen from
    the in-hole change of the predicted x0 since the previous jump point,
    compared with its running mean in this image. The early points together
    always get exactly base rounds each on average, so the cost equals fixed r."""

    def __init__(self, t_T=250, jump_length=10, split=120, base=2,
                 min_rounds=1, max_rounds=3, threshold=0.2, favor='high', reference=None):
        if favor not in ('high', 'low'):
            raise ValueError(f"favor must be 'high' or 'low', got {favor}")
        self.split, self.base, self.threshold, self.favor = split, base, threshold, favor
        # typical signal at each early t (median over calibration images); the
        # signal shrinks as t goes down, so it is compared with the value
        # typical for the same t, not with this image's earlier points
        self.reference = {int(t): float(v) for t, v in (reference or {}).items()}
        self.lo, self.hi = min_rounds, max_rounds
        self.early = [t for t in range(0, t_T - jump_length, jump_length) if t >= split]
        self.budget = base * len(self.early)    # rounds left for the early points
        self.left = len(self.early)             # early points not decided yet
        self.signal = {}                         # t -> change on first arrival at t
        self.decisions = {}                      # t -> rounds chosen

    def observe(self, t, d):
        """Called by the sampling loop every time it arrives at a multiple of
        jump_length. Only the first arrival at t (before any round) is kept."""
        self.signal.setdefault(t, d)

    def n_rounds(self, t):
        if t < self.split:
            n = self.base
        else:
            if t in self.reference:
                ratio = self.signal.get(t, self.reference[t]) / self.reference[t]
            else:
                seen = [self.signal[s] for s in self.early if s in self.signal and s >= t]
                ratio = self.signal.get(t, 0) / (sum(seen) / len(seen)) if seen else 1.0
            if self.favor == 'low':
                ratio = 2 - ratio
            n = self.hi if ratio > 1 + self.threshold else self.lo if ratio < 1 - self.threshold else self.base
            # keep the total of the early points exactly equal to base * count
            self.left -= 1
            n = max(n, self.budget - self.left * self.hi)
            n = min(n, self.budget - self.left * self.lo)
            self.budget -= n
        self.decisions[t] = n
        return n
