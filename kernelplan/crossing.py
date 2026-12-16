"""Refine the first threshold on a known monotone function using its existing observations."""

from math import isfinite, ulp


class Crossing:
    """Search the boundaries between rounded results. A tie goes to the lower tick."""

    def __init__(self, start, step, count, scale, threshold, *, increasing):
        # Integer coordinates in units of 1/scale keep decimal rounding independent of grid drift.
        if (any(type(x) is not int for x in (start, step, count, scale))
                or step <= 0 or count < 2 or scale <= 0 or not isfinite(threshold)):
            raise ValueError("Expected an increasing integer lattice and a finite threshold")
        end = start + step * (count - 1)
        if max(ulp(start / scale), ulp(end / scale)) >= 0.5 / scale:
            raise ValueError("Requested resolution exceeds floating point precision")
        self.start, self.step, self.count, self.scale = start, step, count, scale
        self.threshold, self.increasing = threshold, increasing
        self.limit = step.bit_length()
        self.seen = 0
        self.first = self.previous = None

    def _hit(self, y):
        return y >= self.threshold if self.increasing else y <= self.threshold

    def observe(self, y):
        if self.seen >= self.count or not isfinite(y):
            raise ValueError("Expected one finite observation per grid point")
        if self._hit(y):
            if self.first is None:
                self.first = (self.seen, y)
        elif self.first is not None:
            raise ValueError("Threshold reversed on the declared monotone grid")
        else:
            self.previous = y
        self.seen += 1

    def observe_ordered(self, values, start, stop):
        """Consume the verified contiguous passing interval of a fully evaluated grid."""
        if self.seen or len(values) != self.count or not 0 <= start <= stop <= self.count:
            raise ValueError("Invalid threshold interval")
        if start < stop:
            if stop != self.count:
                raise ValueError("Threshold reversed on the declared monotone grid")
            self.first = (start, values[start])
            self.previous = values[start - 1] if start else None
        self.seen = self.count

    def refine(self, evaluate):
        if self.seen != self.count:
            raise ValueError("Incomplete observation grid")
        if self.first is None:
            return dict(status="unreached", probes=0)
        index, upper = self.first
        if index == 0:
            return dict(status="met_at_start", probes=0, estimate=self.start / self.scale)
        high = self.start + index * self.step
        low = high - self.step
        left = [low / self.scale, self.previous]
        right = [high / self.scale, upper]
        probes = 0
        while low < high:
            mid = (low + high) // 2
            x = (2 * mid + 1) / (2 * self.scale)
            y = evaluate(x)
            probes += 1
            if not isfinite(y):
                raise ValueError("Non-finite threshold evaluation")
            if self._hit(y):
                high, right = mid, [x, y]
            else:
                low, left = mid + 1, [x, y]
        return dict(status="refined", probes=probes, estimate=low / self.scale,
                    bracket=[left, right], grid_indices=[index - 1, index])
