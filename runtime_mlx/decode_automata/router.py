"""Jensen–Shannon drift of the expert IDs actually selected by each router."""

import math
from collections import Counter, deque
from operator import index


class RouterDriftTap:
    """Keep eight sparse assignment distributions per row. Divergence is in nats."""

    def __init__(self, stride):
        if stride <= 0:
            raise ValueError("A router tap requires a positive stride")
        self.stride = stride
        self.ring = deque(maxlen=8)
        self.last_step = None

    def reset(self):
        self.ring.clear()
        self.last_step = None

    def due(self, step):
        return step > 0 and step % self.stride == 0 and self.last_step != step

    def observe(self, step, assignments):
        """Receive {layer: top-k expert IDs for this token}, in dispatch order."""
        if not self.due(step) or not assignments:
            return None
        distribution = {}
        for layer, ids in assignments.items():
            if hasattr(ids, "tolist"):
                ids = ids.tolist()
            counts = Counter(index(i) for i in ids if i >= 0)
            total = sum(counts.values())
            for expert, count in counts.items():
                distribution[layer, expert] = count / total
        if not distribution:
            return None
        layers = len({layer for layer, _ in distribution})
        distribution = {key: p / layers for key, p in distribution.items()}
        if self.last_step is not None and step - self.last_step != self.stride:
            self.reset()
        drift = (math.nan, math.nan)  # A real tap with too little history for a two-stride lag.
        if len(self.ring) >= 2:
            values = [self._jsd(distribution, past) for past in list(self.ring)[:-1]]
            drift = values[-1], min(values)
        self.ring.append(distribution)
        self.last_step = step
        return drift

    @staticmethod
    def _jsd(a, b):
        def half_kl(p, q):
            return sum(x * math.log(2 * x / (x + q.get(key, 0))) for key, x in p.items())

        return max(0.0, 0.5 * (half_kl(a, b) + half_kl(b, a)))
