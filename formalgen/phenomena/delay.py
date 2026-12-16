"""Delay and transit time."""

from math import atan, cos, hypot, tau
from statistics import mean, median

from . import compare, finite_inputs
from .evidence import holds, shows, table, usual, versus


SPEC = {
    "basis": "law",
    "title": "Delay and transit time",
    "native": "A sinusoidal input appears at a downstream sensor after a transport delay, sharp or smoothed on the way by one "
              "well-mixed store.",
    "relation": "y(t) = K A cos(2πf(t − τ) − φ) with φ = atan(2πf × smoothing) and K = cos φ. Phase lag in cycles = fτ + φ/2π. "
                "Without smoothing K = 1 and φ = 0.",
    "inputs": {"amplitude": "signal units", "frequency": "Hz", "delay": "s", "time": "s relative to reference",
               "smoothing": "s, mean stay in the store"},
    "outputs": {"value": "signal units", "lag_cycles": "cycles, unwrapped", "kept": "share of the amplitude that arrives"},
    "domain": "Nonnegative amplitude, frequency, delay and smoothing. Steady periodic input at all times. At "
              "most one million cycles of phase.",
    "example": {"amplitude": 2, "frequency": 0.5, "delay": 0.5, "time": 0.5, "smoothing": 0},
    "transfers": [{
        "target": "Echo",
        "mapping": "Time delay is path length divided by propagation speed.",
        "limit": "One undistorted path. No attenuation, reflection phase shift or room reverberation.",
    }, {
        "target": "Recover the lag between river crests",
        "mapping": "Subtract consecutive 24-hour totals downstream. Each difference is the new hourly flow minus the "
                   "one delayed by 24 hours. Reconstruct the crest and compare its time to the upstream crest.",
        "limit": "Needs rolling means from both sides of the event. A repeating daily pattern can disappear in the means. "
                 "This cannot forecast a flood.",
    }],
    "sources": [
        "https://ocw.mit.edu/courses/res-6-007-signals-and-systems-spring-2011/pages/lecture-notes/",
    ],
}


@finite_inputs(SPEC)
def predict(amplitude, frequency, delay, time, smoothing=0):
    cycles = frequency * (time - delay)
    lag = frequency * delay
    if min(amplitude, frequency, delay, smoothing) < 0 or max(abs(cycles), lag, frequency * smoothing) > 1e6:
        raise ValueError(SPEC["domain"])
    behind, kept = atan(tau * frequency * smoothing), 1 / hypot(1, tau * frequency * smoothing)
    return dict(value=amplitude * kept * cos(tau * (cycles % 1) - behind), lag_cycles=lag + behind / tau, kept=kept)


def sample(r):
    return dict(amplitude=r.uniform(0, 10), frequency=r.uniform(.01, 5), delay=r.uniform(0, 10), time=r.uniform(-10, 10),
                smoothing=r.choice([0, r.uniform(0, 3)]))


def own_test():
    slow, fast = (predict(1, f, .5, 0) for f in (1, 2))
    slow_mixed, fast_mixed = (predict(1, f, .5, 0, smoothing=.2) for f in (1, 2))
    return [
        shows("A pure delay keeps the size of both", slow["kept"], "=", fast["kept"]),
        shows("And lags twice as many cycles at twice the frequency", fast["lag_cycles"], "=", 2 * slow["lag_cycles"]),
        shows("Mixing on the way takes more from the fast one", fast_mixed["kept"], "<", slow_mixed["kept"]),
    ]


def invariants():
    def size(x):
        x = x | dict(smoothing=0)
        quarter = predict(**x | dict(time=x["time"] + 1 / (4 * x["frequency"])))["value"]
        return hypot(predict(**x)["value"], quarter), x["amplitude"]

    def later(x):
        return (predict(**x | dict(time=x["time"] + x["delay"]))["value"], predict(**x | dict(delay=0))["value"])

    def series(x):
        lags = [predict(**x | dict(delay=d, smoothing=0))["lag_cycles"] for d in (x["delay"], 1.7, x["delay"] + 1.7)]
        return lags[0] + lags[1], lags[2]

    return [holds("Amplitude preserved by a pure delay", sample, size),
            holds("The signal comes back unchanged one delay later", sample, later),
            holds("Delays in series add", sample, series)]


def _relative_days(daily_means):
    """Differences of moving totals give each hour's change from one day earlier."""
    import numpy as np

    y = np.asarray(daily_means, dtype=float)
    if y.shape != (337,) or not np.isfinite(y).all():
        raise ValueError("Supply the 337 hourly updates of the 24-hour mean over 15 days.")
    # An additive constant cannot affect the peak. Work in units of flow divided by 24.
    return np.cumsum(np.r_[np.zeros(24), np.diff(y)].reshape(15, 24), axis=0)


def _cycle(days, average=median):
    """Remove the typical step at each clock hour, including the step across midnight."""
    import numpy as np

    steps = np.diff(days.ravel())
    typical = np.array([average(steps[i::24]) for i in range(24)])
    # The unknown daily pattern repeats. Its 24 steps must add up to zero.
    return np.cumsum(np.r_[0, (typical - typical.mean())[:-1]])


def _peak(days, hour, radius, smooth=True):
    """First highest five-hour mean strictly inside the search window."""
    import numpy as np

    if not (type(hour) is int and type(radius) is int and 1 <= radius <= min(hour - 1, days.size - hour - 2)):
        raise ValueError("The search window needs an integer radius and one extra hour at each end.")
    values = days.ravel()[hour - radius - 1:hour + radius + 2]
    levels = np.convolve(values, np.ones(5), "valid") if smooth else values[2:-2]
    return int(np.argmax(levels)) + 1 - radius


def crest_lag(daily_means, upstream_hour, radius):
    """Estimate signed hours between crests from downstream 24-hour means updated hourly.

    Give 15 days, indexed from hour 0. The first mean covers hours 0 through 23.
    Search strictly within radius hours of the upstream crest. A negative lag is possible.
    """
    days = _relative_days(daily_means)
    return _peak(days - _cycle(days), upstream_hour, radius)


def _estimates(record, radius):
    import numpy as np

    hour, daily = record
    days = _relative_days(daily)

    def peak(values):
        return _peak(values, hour, radius)

    times = np.arange(len(daily)) + 11.5 - hour
    central = np.where(abs(times) < radius)[0]
    centered = times[central[np.argmax(np.asarray(daily)[central])]]
    steps = np.diff(days, axis=1)
    open_cycle = np.cumsum(np.r_[0, np.median(steps, axis=0)])
    return [crest_lag(daily, hour, radius), centered, peak(days), peak(days - days.mean(0)),
            peak(days - np.median(days, axis=0)), peak(days - days.min(0)), peak(days - open_cycle),
            peak(days - _cycle(days, np.mean)), _peak(days - _cycle(days), hour, radius, smooth=False),
            peak(days - np.median(days[:7], axis=0))]


def evidence():
    """Estimate the lag after observing rolling means, keeping the earlier forecast as a rival and fallback."""
    errors, data, extra = {}, table("delay"), table("delay_windows")
    windows = {row["river"]: row["windows"] for row in extra["rows"]}
    controls = ["the center of the highest rolling mean", "a flat first day",
                "equal average flow at each clock hour", "equal median flow at each clock hour",
                "equal low flow at each clock hour", "median steps without closing the daily cycle",
                "average steps around the daily cycle", "the reconstructed peak without smoothing",
                "equal median flows by hour in the first week"]
    lags = {row["river"]: median(row["hours"][:len(row["hours"]) // 2]) for row in data["rows"]}
    pace = {row["river"]: lags[row["river"]] / row["km"] for row in data["rows"]}
    for row in data["rows"]:
        river, hours = row["river"], row["hours"]
        half = len(hours) // 2
        typical = usual(pace, river) * row["km"]
        delay_h = max(0, (mean(hours[:half]) + typical) / 2)
        forecast = predict(1, 1 / 3600, delay_h * 3600, 0)["lag_cycles"]
        radius = int(max(24, 1.6 * row["km"] / (3.6 * .6)))
        records = windows[river] or [None] * (len(hours) - half)
        errors[river] = []
        for h, record in zip(hours[half:], records, strict=True):
            guesses = _estimates(record, radius) if record is not None else [forecast] * (1 + len(controls))
            errors[river].append([abs(h - guess) for guess in (*guesses, forecast, 0, typical, lags[river])])
    return [versus(errors, rivals=[*controls, "the earlier forecast from local and typical travel times",
                                   "a crest that passes both gauges at once", "the usual speed of other rivers",
                                   "the river's median lag in the first half"], unit="rivers",
                   error="hours off", source=data["source"], locator=data["locator"] + ". " + extra["locator"],
                   scope="Recover the time of the downstream crest from 24-hour means updated hourly, including after the event. "
                         "Use the earlier forecast if those means cannot be matched. This tests reconstruction on the same "
                         "period, not advance warnings or the damping of a sinusoid.")]


def checks():
    return [
        compare("Half-period reversal", predict(2, 1, 0.5, 0)["value"], -2,
                method="cosine minimum"),
        compare("Frequency doubled", predict(2, 2, 0.5, 0)["lag_cycles"], 1,
                method="one full period of delay"),
        compare("Echo at the source maximum", predict(3, 20, 0.025, 0.025)["value"], 3,
                method="arrival of the crest emitted at zero"),
        compare("Mixed signal", predict(2, 1 / tau, 0, 0, smoothing=1)["value"], 1,
                method="y′ + y = 2 cos t has the steady solution cos t + sin t"),
        compare("Swing left after mixing", predict(2, 1 / tau, 0, 0, smoothing=1)["kept"], 2 ** -.5,
                method="cos t + sin t swings √2 where the source swings 2"),
    ]
