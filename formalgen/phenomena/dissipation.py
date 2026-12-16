"""Friction and dissipation."""

from math import copysign
from statistics import mean

from . import compare, finite_inputs
from .evidence import held_back, holds, shows, table, usual, versus


SPEC = {
    "basis": "law",
    "title": "Friction and dissipation",
    "native": "Friction opposes steady motion. It may be dry, viscous or turbulent, and external work maintains the "
              "prescribed velocity.",
    "relation": "F opposes v with size dry + b|v| + cv². Dissipated power = |F||v|, heat = power × t. Viscous drag alone "
                "gives F = −bv and power bv².",
    "inputs": {"drag": "N s/m", "velocity": "m/s signed", "time": "s", "dry": "N at any speed", "quadratic": "N s²/m²"},
    "outputs": {"force": "N signed", "power": "W dissipated", "heat": "J"},
    "domain": "Nonnegative coefficients and duration. Fixed signed speed and no energy recovery.",
    "example": {"drag": 2, "velocity": -3, "time": 4, "dry": 0, "quadratic": 0},
    "transfers": [{
        "target": "Joule heating",
        "mapping": "Use electrical resistance for drag, current for velocity and the opposing voltage "
                   "for force.",
        "limit": "Constant current and resistance, no reactive components.",
    }],
    "sources": [
        "https://ocw.mit.edu/courses/12-006j-nonlinear-dynamics-chaos-fall-2022/pages/lecture-notes/",
        "https://ocw.mit.edu/courses/8-012-physics-i-classical-mechanics-fall-2008/pages/readings/",
    ],
}


@finite_inputs(SPEC)
def predict(drag, velocity, time, dry=0, quadratic=0):
    if min(drag, time, dry, quadratic) < 0:
        raise ValueError(SPEC["domain"])
    force = -drag * velocity
    if velocity and (dry or quadratic):
        force -= copysign(dry + quadratic * velocity * velocity, velocity)
    power = -force * velocity
    return dict(force=force, power=power, heat=power * time)


def sample(r):
    return dict(drag=r.uniform(0, 5), velocity=r.uniform(-10, 10), time=r.uniform(0, 20),
                dry=r.choice([0, r.uniform(0, 30)]), quadratic=r.choice([0, r.uniform(0, 2)]))


def own_test():
    ways = [predict(2, v, 4, dry=5, quadratic=.5) for v in (3, -3)]
    viscous, turbulent = (predict(b, 6, 1, quadratic=c)["force"] for b, c in ((2, 0), (0, .5)))
    return [
        shows("Turning around turns the force around", ways[0]["force"], "=", -ways[1]["force"]),
        shows("Energy is lost either way", min(way["power"] for way in ways), ">", 0),
        shows("Twice the speed doubles a viscous force", viscous, "=", 2 * predict(2, 3, 1)["force"]),
        shows("Twice the speed makes a turbulent force four times as large", turbulent, "=",
              4 * predict(0, 3, 1, quadratic=.5)["force"]),
    ]


def invariants():
    def turned(x):
        return predict(**x)["power"], predict(**x | dict(velocity=-x["velocity"]))["power"]

    def work(x):
        y = predict(**x)
        return y["heat"], abs(y["force"]) * abs(x["velocity"] * x["time"])

    return [holds("Dissipation unchanged by velocity reversal", sample, turned),
            holds("Heat equals force times distance", sample, work)]


def _operating_points(runs):
    """Keep repeated measurements at the same nominal speed together, rounded to 100 rpm."""
    import numpy as np

    runs = np.asarray(runs, dtype=float)
    nominal = np.rint(runs[:, 0] / 100)
    levels = np.unique(nominal)
    slow = nominal < levels[len(levels) // 2]
    return runs[slow], runs[~slow, :3], runs[~slow, 3]


def _load_curve(slow, points, degree=2):
    """Match the lower-speed run to each advance ratio. Coefficients use n in revolutions per second.

    T = CT ρ n² D⁴, V = J n D. In units of ρ n³ D⁵ the useful power is J CT.
    At fixed J the lost power from a quadratic resisting force scales as n³.
    """
    import numpy as np

    rpm, j, ct, cp = slow[slow[:, 0] >= .95 * slow[:, 0].max()].T
    speed, advance, thrust = points.T
    # Select the width separately for local quadratics and lines on development designs.
    width = (.15 if degree == 2 else .08) * np.ptp(j)
    distance = (advance[:, None] - j) / width
    local = np.stack([distance ** d for d in range(degree + 1)], axis=2)
    weighted = local.transpose(0, 2, 1) / (1 + distance[:, None, :] ** 2) ** 2
    observed = np.column_stack((cp, j * ct, ct, ct ** 2))
    fit = np.linalg.solve(weighted @ local + 1e-6 * np.eye(degree + 1), weighted @ observed)
    base, useful, load, squared = fit[:, 0, :].T
    scale = np.maximum(.25 * cp.mean(), base)
    loss = base - useful
    # Calibrate the change in loading and the speed dependence of the loss coefficient.
    change = np.column_stack(((advance * thrust - useful) / scale,
                              (thrust - load) / ct.mean(),
                              (thrust ** 2 - squared) / (scale * np.sqrt(ct.mean())),
                              loss * np.log(speed / rpm.mean()) / scale))
    return base, scale, change


def _fit_load(samples, mask, *, robust=False):
    """Equal weight per design. Fit relative errors in power, with a small ridge penalty."""
    import numpy as np

    x = np.concatenate([case[2][:, mask] for case in samples])
    y = np.concatenate([(found - base) / scale for base, scale, _, found in samples])
    weights = np.concatenate([np.full(len(found), 1 / len(found)) for *_, found in samples])

    def fit(w):
        return np.linalg.solve((x.T * w) @ x + .001 * np.eye(x.shape[1]), x.T @ (w * y))

    b = fit(weights)
    if robust:
        for _ in range(10):
            b = fit(weights / np.maximum(.005, abs(x @ b - y)))
    return b


def _curves(rows, degree):
    samples = {}
    for row in rows:
        slow, points, found = _operating_points(row["runs"])
        samples[row["design"]] = (*_load_curve(slow, points, degree), found)
    return samples


def shaft_power_coefficient(readings, rpm, advance, thrust):
    """Estimate CP at higher rpm, given advance ratio J and measured thrust coefficient CT.

    Supply rows of [rpm, J, CT, CP] from slower wind tunnel runs on the same design.
    """
    import numpy as np

    slow = np.asarray(readings, dtype=float)
    points = np.array([[rpm, advance, thrust]], dtype=float)
    if (slow.ndim != 2 or slow.shape[1] != 4 or len(slow) < 3 or points.shape != (1, 3)
            or not np.isfinite(slow).all() or not np.isfinite(points).all()
            or slow.min() <= 0 or points.min() <= 0 or slow[:, 0].max() >= points[0, 0]):
        raise ValueError("Supply positive readings at slower speeds and positive rpm, J and CT.")
    if np.any(slow[:, 3] < slow[:, 1] * slow[:, 2]):
        raise ValueError("Shaft power must cover useful work. Each CP must be at least J times CT.")
    last = slow[slow[:, 0] >= .95 * slow[:, 0].max()]
    if len(np.unique(last[:, 1])) < 3:
        raise ValueError("Need three distinct advance ratios near the fastest known speed.")
    rows = [r for r in table("rotors")["rows"] if not held_back(r["design"])]
    beta = _fit_load(list(_curves(rows, 2).values()), slice(None))
    base, scale, change = _load_curve(slow, points)
    estimate = (base + scale * (change @ beta))[0]
    estimate = max(estimate, points[0, 1] * points[0, 2])
    if not np.isfinite(estimate):
        raise ValueError("The estimated power coefficient is not finite.")
    return float(estimate)


def _shaft_errors(rows):
    """Predict all faster runs without using power or efficiency from those runs."""
    from hashlib import sha256
    import numpy as np

    curves = _curves(rows, 2)
    linear = _curves(rows, 1)
    folds = {k: 5 if held_back(k) else sha256(("fit" + k).encode()).digest()[0] % 5 for k in curves}
    estimates, useful = {}, {}
    for row in rows:
        slow, points, _ = _operating_points(row["runs"])
        name = row["design"]
        base, _, _, _ = curves[name]
        ref = slow[slow[:, 0] >= .95 * slow[:, 0].max()]
        i = ref[:, 2].argsort()
        # At fixed diameter torque scales as CP times rpm squared.
        proportional = base * ref[:, 0].mean() / points[:, 0]
        matched = np.interp(points[:, 2], ref[i, 2], ref[i, 3])
        useful[name] = points[:, 1:2] * points[:, 2:3]
        estimates[name] = [proportional, matched, base]

    def fitted(cases, mask, robust=False):
        for fold in range(6):
            train = [v for k, v in cases.items() if folds[k] < 5 and folds[k] != fold]
            beta = _fit_load(train, mask, robust=robust)
            for k, (base, scale, change, _) in cases.items():
                if folds[k] == fold:
                    estimates[k].append(base + scale * (change[:, mask] @ beta))

    fitted(linear, slice(None), robust=True)
    fitted(linear, slice(None))
    for omitted in range(4):
        fitted(curves, np.arange(4) != omitted)
    fitted(curves, slice(None))
    errors = {}
    for name, guesses in estimates.items():
        found = curves[name][-1]
        forecast = guesses.pop()
        # Shaft power must cover useful work. Give each estimate the same lower bound.
        power = np.maximum(useful[name], np.column_stack([forecast, *guesses]))
        errors[name] = (100 * abs(power / found[:, None] - 1)).tolist()
    return errors


def evidence():
    """Compare energy per distance on the road and torque in wind tunnel runs."""
    makers, data = {}, table("dissipation")
    for row in data["rows"]:
        makers.setdefault(row["maker"], []).append((row["Wh_per_km_90"], row["Wh_per_km_120"]))
    more, errors, v = {maker: mean(fast / slow for slow, fast in cars) for maker, cars in makers.items()}, {}, 120 / 90
    for maker, cars in makers.items():
        errors[maker] = []
        for slow, fast in cars:
            # Energy per distance is a force. At 90 km/h half of it is rolling and half is air.
            lens = -predict(0, v, 1, dry=slow / 2, quadratic=slow / 2)["force"]
            errors[maker].append([100 * abs(guess / fast - 1) for guess in (lens, slow * v, slow * usual(more, maker))])
    # Alternatives to the loading correction leave the original car forecast alone.
    for cases in errors.values():
        for case in cases:
            case.extend([case[0]] * 7)
    rotors = table("rotors")
    errors.update(_shaft_errors(rotors["rows"]))
    direct = "unchanged resistance coefficients"
    return [versus(errors, rivals=["drag in proportion to speed", "the usual ratio or a match on thrust", direct,
                                   "a robust local line", "a local line", "omitting the change in useful power",
                                   "omitting the linear loading term", "omitting the squared loading term",
                                   "omitting the change in loss with speed"],
                   unit="car makers or rotor designs", error="% off", variants={direct: {}}, gives="force",
                   source=data["source"] + " and " + rotors["source"],
                   locator=data["locator"] + ". " + rotors["locator"],
                   scope="Car energy per distance at 120 km/h from use at 90 km/h with equal rolling and air resistance. "
                         "The gain needs shaft torque at higher rotation speeds given measured thrust, advance ratio "
                         "and slower tests on the same design. The direct range keeps the resistance coefficients fixed.")]


def checks():
    return [
        compare("Opposing drag", predict(2, -3, 4)["force"], 6,
                method="backward velocity requires a forward drag force"),
        compare("Work over twelve meters", predict(2, 3, 4)["heat"], 72,
                method="six newtons times the distance traveled"),
        compare("Resistor loss", predict(4, -2, 1)["power"], 16,
                method="eight volts times two amperes"),
        compare("Three kinds of friction together", predict(2, 3, 1, dry=5, quadratic=1)["force"], -20,
                method="five dry, six viscous and nine turbulent newtons"),
    ]
