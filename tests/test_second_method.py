"""Recompute every lens by a second method at random settings.

Solve the differential equation, count the states, add up the pulls or search the optimum, and compare.
"""

from importlib.util import find_spec
import itertools
import math
from fractions import Fraction
from random import Random
from unittest import SkipTest, TestCase

import networkx as nx
import numpy as np

from formalgen.phenomena import MODELS, predict

if not find_spec("scipy"):
    raise SkipTest("needs the solvers extra")

from scipy import stats
from scipy.integrate import quad, solve_ivp
from scipy.optimize import brentq, linprog, minimize_scalar

R = Random(20261215)
U = R.uniform
I = R.randint
SECOND = {}


def lens(name, n=100, tol=1e-6):
    """Register how to draw settings for a lens and how to work out its outputs another way."""
    def wrap(pair):
        SECOND[name] = (n, tol, *pair())
    return wrap


def ode(f, y0, t):
    if t == 0:
        return np.array(y0, float)
    s = solve_ivp(f, (0, t), y0, method="DOP853", rtol=1e-11, atol=1e-13)
    assert s.success, s.message
    return s.y[:, -1]


@lens("balance")
def _():
    def draw():
        while True:
            x = dict(capacity=U(5, 100), initial=U(0, 60), inflow=U(0, 10), outflow=U(0, 10), duration=U(0, 5))
            v = x["initial"] + (x["inflow"] - x["outflow"]) * x["duration"]
            if x["initial"] <= x["capacity"] and 0 <= v <= x["capacity"]:
                return x

    def second(capacity, initial, inflow, outflow, duration):
        v = ode(lambda t, y: [inflow - outflow], [initial], duration)[0]
        return dict(volume=v, change=v - initial)
    return draw, second


@lens("heat")
def _():
    def draw():
        return dict(initial_K=U(250, 400), bath_K=U(250, 350), G=U(.1, 10), C=U(1, 50), power_W=U(0, 100), time_s=U(0, 30))

    def second(initial_K, bath_K, G, C, power_W, time_s):
        T = ode(lambda t, y: [(power_W - G * (y[0] - bath_K)) / C], [initial_K], time_s)[0]
        return dict(temperature_K=T, outflow_W=G * (T - bath_K))
    return draw, second


@lens("diffusion", tol=1e-5)
def _():
    def draw():
        return dict(mass=U(.1, 5), sigma=U(.3, 3), D=U(.05, 2), time=U(1, 5), x=U(-4, 4))

    def second(mass, sigma, D, time, x):
        # Spread an initial bump with the heat kernel on a grid, then read off mass moments.
        L = 11 * math.sqrt(sigma**2 + 2 * D * time)
        g = np.linspace(-L, L, 8001)
        h = g[1] - g[0]
        k = 2 * D * time
        u0 = mass * np.exp(-g**2 / (2 * sigma**2)) / math.sqrt(2 * math.pi * sigma**2)
        at = np.sum(u0 * np.exp(-(x - g)**2 / (2 * k)) / math.sqrt(2 * math.pi * k)) * h
        kern = np.exp(-g**2 / (2 * k)) / math.sqrt(2 * math.pi * k)
        u = np.convolve(u0, kern, "same") * h
        return dict(density=at, variance=np.sum(g**2 * u) / np.sum(u))
    return draw, second


@lens("advection")
def _():
    def draw():
        return dict(center=U(-5, 5), velocity=U(-3, 3), time=U(0, 5), sigma=U(.5, 3), peak=U(.1, 5), x=U(-10, 10))

    def second(center, velocity, time, sigma, peak, x):
        # Shift the Fourier modes of the initial profile.
        n, L = 1024, 120.0
        g = -L / 2 + L * np.arange(n) / n
        k = 2 * np.pi * np.fft.fftfreq(n, L / n)
        c = np.fft.fft(peak * np.exp(-.5 * ((g - center) / sigma)**2)) * np.exp(-1j * k * velocity * time)
        u = np.fft.ifft(c).real
        at = float(np.sum(c * np.exp(1j * k * (x + L / 2))).real / n)
        return dict(concentration=at, position=float(np.sum(g * u) / np.sum(u)))
    return draw, second


@lens("conversion")
def _():
    def draw():
        return dict(initial_a=U(0, 10), initial_b=U(0, 10), rate=U(0, 2), time=U(0, 10))

    def second(initial_a, initial_b, rate, time):
        a, b = ode(lambda t, y: [-rate * y[0], rate * y[0]], [initial_a, initial_b], time)
        return dict(a=a, b=b, converted=b - initial_b)
    return draw, second


@lens("radiation")
def _():
    def draw():
        return dict(incident=U(0, 10), source=U(0, 10), absorption=U(0, 3), length=U(0, 5))

    def second(incident, source, absorption, length):
        rad = ode(lambda s, y: [absorption * (source - y[0])], [incident], length)[0]
        dark = ode(lambda s, y: [-absorption * y[0]], [1.0], length)[0]
        return dict(radiance=rad, transmission=dark)
    return draw, second


@lens("inertia")
def _():
    def draw():
        return dict(mass=U(.1, 10), velocity=U(-10, 10), force=U(-10, 10), time=U(0, 10))

    def second(mass, velocity, force, time):
        x, v = ode(lambda t, y: [y[1], force / mass], [0, velocity], time)
        return dict(velocity=v, displacement=x, impulse=mass * (v - velocity))
    return draw, second


@lens("field")
def _():
    def draw():
        return dict(mu=U(.1, 50), radius=U(.5, 20))

    def second(mu, radius):
        # Add the pulls of a hollow sphere inside the radius. It must act like one point.
        a = .6 * radius
        d = lambda c: radius**2 + a**2 - 2 * radius * a * c
        g = quad(lambda c: .5 * mu * (radius - a * c) / d(c)**1.5, -1, 1, epsabs=1e-13, epsrel=1e-12)[0]
        p = quad(lambda c: .5 * mu / math.sqrt(d(c)), -1, 1, epsabs=1e-13, epsrel=1e-12)[0]
        return dict(potential=-p, acceleration=-g)
    return draw, second


@lens("elasticity")
def _():
    def draw():
        return dict(modulus_a=U(1e8, 1e11), area_a=U(1e-4, 1e-2), modulus_b=U(1e8, 1e11), area_b=U(1e-4, 1e-2),
                    length=U(.1, 5), load=U(-1e4, 1e4))

    def second(modulus_a, area_a, modulus_b, area_b, length, load):
        ka, kb = modulus_a * area_a / length, modulus_b * area_b / length
        s = np.linalg.solve([[ka, -1, 0], [kb, 0, -1], [0, 1, 1]], [0, 0, load])
        return dict(extension=s[0], force_a=s[1], force_b=s[2])
    return draw, second


@lens("dissipation")
def _():
    def draw():
        return dict(drag=U(0, 10), velocity=U(-10, 10), time=U(0, 10))

    def second(drag, velocity, time):
        # External work needed to hold the speed against drag.
        work = quad(lambda t: drag * velocity * velocity, 0, time)[0]
        return dict(force=-drag * velocity, power=work / time if time else drag * velocity**2, heat=work)
    return draw, second


@lens("contact")
def _():
    def draw():
        a, b = sorted((U(-10, 10), U(-10, 10)))
        return dict(left_mass=U(.1, 10), right_mass=U(.1, 10), left_speed=b, right_speed=a, restitution=U(0, 1))

    def second(left_mass, right_mass, left_speed, right_speed, restitution):
        v = np.linalg.solve([[left_mass, right_mass], [-1, 1]],
                            [left_mass * left_speed + right_mass * right_speed, restitution * (left_speed - right_speed)])
        return dict(left_after=v[0], right_after=v[1], impulse=right_mass * (v[1] - right_speed))
    return draw, second


@lens("fatigue")
def _():
    def draw():
        return dict(cycles_a=I(0, 200), life_a=I(1, 400), cycles_b=I(0, 200), life_b=I(1, 400))

    def second(cycles_a, life_a, cycles_b, life_b):
        d = Fraction(cycles_a, life_a) + Fraction(cycles_b, life_b)
        return dict(damage=float(d), threshold_reached=int(d >= 1))
    return draw, second


@lens("phase")
def _():
    def draw():
        m, L, f, g = U(.1, 10), U(1e5, 3e6), U(0, 1), U(0, 1)
        return dict(mass=m, latent_heat=L, initial_fraction=f, energy=(g - f) * m * L,
                    reference_K=U(250, 500), gas=U(100, 500), pressure=U(.1, 1), latent_slope=R.choice([0, -U(100, 2000)]))

    def second(mass, latent_heat, initial_fraction, energy, reference_K, gas, pressure, latent_slope):
        def latent(t):
            return latent_heat + latent_slope * (t - reference_K)

        # Integrate dT/d(−ln p) instead of inverting the integrated pressure law.
        t = ode(lambda _, y: -gas * y ** 2 / latent(y), [reference_K], -math.log(pressure))[0]
        converted = energy / latent(t)
        return dict(fraction=initial_fraction + converted / mass, converted_mass=converted, transition_K=t)
    return draw, second


@lens("aggregation")
def _():
    def draw():
        return dict(singles=I(0, 25), pairs=I(0, 25), join=U(0, 3), split=U(0, 3))

    def second(singles, pairs, join, split):
        n = sum(1 for _ in itertools.combinations(range(singles), 2))
        net = join * n - sum(split for _ in range(pairs))
        return dict(singles_rate=-2 * net, pairs_rate=net, units=singles + 2 * pairs)
    return draw, second


@lens("feedback")
def _():
    def draw():
        return dict(target_K=U(280, 330), measured_K=U(280, 330), gain_W_per_K=U(0, 5), max_power_W=U(0, 50))

    def second(target_K, measured_K, gain_W_per_K, max_power_W):
        return dict(power_W=float(np.clip(gain_W_per_K * (target_K - measured_K), 0, max_power_W)))
    return draw, second


@lens("delay")
def _():
    def draw():
        return dict(amplitude=U(0, 5), frequency=U(0, 5), delay=U(0, 5), time=U(-5, 5))

    def second(amplitude, frequency, delay, time):
        w = 2 * math.pi * frequency
        z = amplitude * np.exp(1j * w * time) * np.exp(-1j * w * delay)
        return dict(value=z.real, lag_cycles=w * delay / (2 * math.pi))
    return draw, second


@lens("memory")
def _():
    def draw():
        a, b = sorted((U(.2, 10), U(.2, 10)))
        return dict(fast_weight=U(0, 1), fast_s=a, slow_s=b, time_s=U(0, 20), power=R.choice([0, U(.05, 2)]))

    def second(fast_weight, fast_s, slow_s, time_s, power):
        def change(t, y):
            return [-v * power / (scale + t) if power else -v / scale for v, scale in zip(y, (fast_s, slow_s))]

        values = ode(change, [fast_weight, 1 - fast_weight], time_s)
        return dict(residual=sum(values), stress_rate=sum(change(time_s, values)))
    return draw, second


@lens("hysteresis")
def _():
    def draw():
        a, b = sorted((U(0, 10), U(0, 10)))
        return dict(signal=R.choice([a, b, U(-2, 12)]), lower=a, upper=b, previous=I(0, 1))

    def second(signal, lower, upper, previous):
        state = int(not signal < lower) if previous else int(signal > upper)
        return dict(state=state, switched=int(state != previous))
    return draw, second


@lens("oscillation", n=25, tol=1e-5)
def _():
    def draw():
        return dict(mass_kg=U(.5, 2), damping=U(.8, 3), stiffness=U(1, 8), force_N=U(.5, 5), drive=U(.4, 3))

    def second(mass_kg, damping, stiffness, force_N, drive):
        # Start from rest, wait for the transient to die, then project one period on cosine and sine.
        period = 2 * math.pi / drive
        wait = math.ceil(40 * 2 * mass_kg / damping / period) * period
        t = np.linspace(wait, wait + period, 2049)
        s = solve_ivp(lambda t, y: [y[1], (force_N * math.cos(drive * t) - damping * y[1] - stiffness * y[0]) / mass_kg],
                      (0, wait + period), [0, 0], method="DOP853", rtol=1e-10, atol=1e-12, t_eval=t)
        x = s.y[0][:-1]
        c, d = 2 * np.mean(x * np.cos(drive * t[:-1])), 2 * np.mean(x * np.sin(drive * t[:-1]))
        speed = lambda w: -abs(1j * w * force_N / (stiffness - mass_kg * w * w + 1j * w * damping))
        top = minimize_scalar(speed, bounds=(1e-3, 10), method="bounded", options=dict(xatol=1e-10)).x
        return dict(amplitude_m=math.hypot(c, d), lag_rad=math.atan2(d, c), speed_m_s=2 * math.pi / period * math.hypot(c, d),
                    speed_peak_rad_s=top)
    return draw, second


@lens("wave")
def _():
    def draw():
        return dict(wavelength=U(.1, 5), difference=U(-10, 10))

    def second(wavelength, difference):
        z = 1 + np.exp(2j * math.pi * difference / wavelength)
        return dict(relative_intensity=abs(z)**2, fringe_order=difference / wavelength)
    return draw, second


@lens("bifurcation")
def _():
    def draw():
        return dict(mu=U(-5, 5), state=U(-3, 3))

    def second(mu, state):
        roots = [z.real for z in np.roots([-1, 0, mu, 0]) if abs(z.imag) < 1e-9]
        stable = [z for z in roots if mu - 3 * z * z < 0]
        return dict(drift=np.polyval([-1, 0, mu, 0], state), stable_amplitude=max(stable), equilibria=len(roots))
    return draw, second


@lens("synchronization")
def _():
    def draw():
        return dict(detuning=U(-5, 5), coupling=U(0, 5))

    def second(detuning, coupling):
        if abs(detuning) < coupling:
            return dict(locked=1, mean_slip=0)
        turn = quad(lambda d: 1 / (detuning - coupling * math.sin(d)), 0, 2 * math.pi, limit=400)[0]
        return dict(locked=0, mean_slip=2 * math.pi / turn)
    return draw, second


@lens("pattern")
def _():
    def draw():
        return dict(a=U(-3, 3), b=U(-3, 3), c=U(-3, 3), d=U(-3, 3), diff_a=U(0, 5), diff_b=U(0, 5), wave_number=U(0, 3))

    def second(a, b, c, d, diff_a, diff_b, wave_number):
        J = np.array([[a, b], [c, d]])
        u = max(np.linalg.eigvals(J).real)
        m = max(np.linalg.eigvals(J - wave_number**2 * np.diag([diff_a, diff_b])).real)
        return dict(uniform_rate=u, mode_rate=m, unstable_mode=int(u < 0 < m))
    return draw, second


@lens("chaos")
def _():
    def draw():
        return dict(initial=U(0, 1), other=U(0, 1), rate=U(0, 4), steps=I(0, 8))

    def second(initial, other, rate, steps):
        a, b, r = map(Fraction, (initial, other, rate))
        for _ in range(steps):
            a, b = r * a * (1 - a), r * b * (1 - b)
        return dict(first=float(a), second=float(b), distance=float(abs(a - b)))
    return draw, second


@lens("criticality")
def _():
    def draw():
        return dict(coupling=U(.05, 4), separation=I(0, 30))

    def second(coupling, separation):
        lo, hi = np.linalg.eigvalsh([[math.exp(coupling), math.exp(-coupling)], [math.exp(-coupling), math.exp(coupling)]])
        return dict(correlation=(lo / hi)**separation, length=-1 / math.log(lo / hi))
    return draw, second


@lens("quantum")
def _():
    def draw():
        return dict(phase=U(-20, 20), visibility=U(0, 1))

    def second(phase, visibility):
        H = np.array([[1, 1], [1, -1]]) / math.sqrt(2)
        rho = H @ np.diag([1, 0]).astype(complex) @ H
        P = np.diag([1, np.exp(1j * phase)])
        rho = P @ rho @ P.conj().T
        rho[0, 1] *= visibility
        rho[1, 0] *= visibility
        rho = H @ rho @ H
        return dict(zero=rho[0, 0].real, one=rho[1, 1].real)
    return draw, second


@lens("entanglement")
def _():
    X, Z = np.array([[0, 1], [1, 0]]), np.array([[1, 0], [0, -1]])
    psi = np.array([0, 1, -1, 0]) / math.sqrt(2)

    def corr(a, b):
        A, B = (math.cos(t) * Z + math.sin(t) * X for t in (a, b))
        return float(psi @ np.kron(A, B) @ psi)

    def draw():
        return dict(angle=U(0, math.pi), visibility=U(0, 1))

    def second(angle, visibility):
        s = visibility * abs(corr(0, angle) + corr(0, -angle) + corr(2 * angle, angle) - corr(2 * angle, -angle))
        return dict(chsh=s, margin=s - 2)
    return draw, second


@lens("fluctuations")
def _():
    def draw():
        n = I(2, 40)
        return dict(start=I(0, n), upper=n, p_up=R.choice([.5, U(.2, .8)]))

    def second(start, upper, p_up):
        n = upper + 1
        A = np.eye(n)
        for i in range(1, upper):
            A[i, i + 1] -= p_up
            A[i, i - 1] -= 1 - p_up
        hit = np.linalg.solve(A, np.r_[np.zeros(upper), 1])
        steps = np.linalg.solve(A, np.r_[0, np.ones(upper - 1), 0])
        return dict(upper_probability=hit[start], mean_steps=steps[start])
    return draw, second


@lens("switching")
def _():
    def draw():
        return dict(initial=U(0, 1), enter=U(0, 1), leave=U(0, 1), steps=I(0, 50))

    def second(initial, enter, leave, steps):
        M = np.linalg.matrix_power(np.array([[1 - enter, enter], [leave, 1 - leave]]), steps)
        return dict(active=(np.array([1 - initial, initial]) @ M)[1])
    return draw, second


@lens("renewal")
def _():
    def draw():
        return dict(age=U(0, 10), horizon=U(0, 10), scale=U(1, 10), shape=U(1, 5))

    def second(age, horizon, scale, shape):
        hz = quad(lambda t: shape / scale * (t / scale)**(shape - 1), age, age + horizon, epsabs=1e-13, epsrel=1e-12)[0]
        return dict(event=1 - math.exp(-hz))
    return draw, second


@lens("branching")
def _():
    def draw():
        return dict(p=R.choice([U(0, .47), U(.53, 1)]), founders=I(1, 5))

    def second(p, founders):
        q = 0.0
        for _ in range(4000):
            q = 1 - p + p * q * q
        return dict(mean=2 * p, extinction=q**founders)
    return draw, second


@lens("extremes")
def _():
    def draw():
        return dict(tail=U(0, 1)**4, draws=I(1, 500))

    def second(tail, draws):
        return dict(exceedance=stats.binom.sf(0, draws, tail))
    return draw, second


@lens("attachment")
def _():
    def draw():
        while True:
            n = I(2, 40)
            g = nx.gnm_random_graph(n, I(0, n * (n - 1) // 2), seed=I(0, 10**6))
            v = I(0, n - 1)
            x = dict(degree=g.degree[v], edges=g.number_of_edges(), nodes=n, offset=U(.01, 5))
            x["_graph"], x["_node"] = g, v
            return x

    def second(degree, edges, nodes, offset, _graph, _node):
        w = [d + offset for _, d in sorted(_graph.degree)]
        p = w[_node] / sum(w)
        return dict(probability=p, expected_degree=degree + p)
    return draw, second


@lens("percolation", n=40)
def _():
    def draw():
        while True:
            a, b = I(1, 5), I(1, 5)
            if a * b <= 10:
                return dict(p=U(0, 1), length=a, paths=b)

    def second(p, length, paths):
        edges = [((j, i) if i else "s", (j, i + 1) if i + 1 < length else "t", j) for j in range(paths) for i in range(length)]
        total = 0.0
        for up in itertools.product((0, 1), repeat=len(edges)):
            g = nx.Graph()
            g.add_nodes_from("st")
            g.add_edges_from((u, v) for (u, v, _), on in zip(edges, up) if on)
            if nx.has_path(g, "s", "t"):
                total += p**sum(up) * (1 - p)**(len(edges) - sum(up))
        return dict(connected=total)
    return draw, second


@lens("cascade")
def _():
    def draw():
        while True:
            n = I(5, 60)
            x = dict(nodes=n, radius=I(1, max(1, (n - 1) // 2 - 0) if n < 8 else 3), seeds=I(0, 6), spacing=I(1, 6), threshold=U(.05, 1))
            if x["radius"] < n / 2 and (x["seeds"] - 1) * x["spacing"] < n:
                return x

    def second(nodes, radius, seeds, spacing, threshold):
        g = nx.circulant_graph(nodes, range(1, radius + 1))
        on = {i * spacing for i in range(seeds)}
        rounds = 0
        while True:
            new = {v for v in g if v not in on and sum(w in on for w in g[v]) / g.degree[v] >= threshold}
            if not new:
                return dict(active=len(on), rounds=rounds)
            on |= new
            rounds += 1
    return draw, second


@lens("consensus")
def _():
    def draw():
        return dict(left=U(-10, 10), right=U(-10, 10), a=U(0, 1), b=U(0, 1), rounds=I(0, 40))

    def second(left, right, a, b, rounds):
        v = np.linalg.matrix_power(np.array([[1 - a, a], [b, 1 - b]]), rounds) @ [left, right]
        return dict(left=v[0], right=v[1], gap=abs(v[0] - v[1]))
    return draw, second


@lens("sorting")
def _():
    def draw():
        n, m = I(1, 8), I(1, 8)
        return dict(current_like=I(0, n), current_total=n, new_like=I(0, m), new_total=m, threshold=I(0, 8) / 8)

    def second(current_like, current_total, new_like, new_total, threshold):
        here, there, t = Fraction(current_like, current_total), Fraction(new_like, new_total), Fraction(threshold)
        go = here < t and there >= t
        return dict(move=int(go), final_share=float(there if go else here))
    return draw, second


@lens("congestion")
def _():
    def draw():
        m = U(1, 50)
        return dict(arrival_rate=U(0, .93) * m, service_rate=m)

    def second(arrival_rate, service_rate):
        # Solve the balance of a long finite queue and read the averages from its states.
        n = np.arange(1200)
        logp = n * (math.log(arrival_rate) - math.log(service_rate)) if arrival_rate else np.where(n == 0, 0, -np.inf)
        p = np.exp(logp)
        p /= p.sum()
        inside, waiting = (p * n).sum(), (p * np.maximum(n - 1, 0)).sum()
        return dict(utilization=1 - p[0], mean_waiting=waiting, mean_wait_s=waiting / arrival_rate, mean_total_s=inside / arrival_rate)
    return draw, second


@lens("routing")
def _():
    def draw():
        return {k: R.choice([0, U(0, 10)]) if R.random() < .2 else U(0, 10)
                for k in ("top_in", "top_out", "bottom_in", "bottom_out", "bridge")}

    def second(top_in, top_out, bottom_in, bottom_out, bridge):
        g = nx.DiGraph()
        for u, v, c in (("s", "a", top_in), ("a", "t", top_out), ("s", "b", bottom_in), ("b", "t", bottom_out), ("a", "b", bridge)):
            g.add_edge(u, v, capacity=c)
        T = nx.maximum_flow_value(g, "s", "t")
        # Least crossing among plans that reach the largest throughput.
        s = linprog([0, 1, 0], A_ub=[[1, 1, 0], [0, 1, 1], [-1, -1, -1]], b_ub=[top_in, bottom_out, -T + 1e-9],
                    bounds=[(0, top_out), (0, bridge), (0, bottom_in)])
        return dict(throughput=T, crossing=s.x[1])
    return draw, second


@lens("growth")
def _():
    def draw():
        K = U(1, 200)
        return dict(initial=U(0, 1) * K, capacity=K, rate_per_year=U(0, 2), years=U(0, 10), shape=R.choice([1, .05, U(.05, 1)]))

    def second(initial, capacity, rate_per_year, years, shape):
        n = ode(lambda t, y: [rate_per_year * y[0] * (1 - (y[0] / capacity) ** shape)], [initial], years)[0]
        return dict(population=n, saturation=n / capacity)
    return draw, second


@lens("inheritance")
def _():
    def draw():
        return dict(initial=U(0, 1), loss=U(0, 1), gain=U(0, 1), generations=I(0, 50))

    def second(initial, loss, gain, generations):
        M = np.array([[1 - loss, loss], [gain, 1 - gain]])
        v = np.array([initial, 1 - initial]) @ np.linalg.matrix_power(M, generations)
        return dict(fraction=v[0], changed=v[0] * loss + v[1] * gain)
    return draw, second


@lens("selection")
def _():
    def draw():
        return dict(initial_A=U(0, 1), gap_vs_A=U(-2, 2), gap_vs_B=U(-2, 2), generations=U(0, 5))

    def second(initial_A, gap_vs_A, gap_vs_B, generations):
        return dict(frequency_A=ode(lambda t, y: [y[0] * (1 - y[0]) * (y[0] * gap_vs_A + (1 - y[0]) * gap_vs_B)],
                                    [initial_A], generations)[0])
    return draw, second


@lens("interaction")
def _():
    def draw():
        return dict(resource=U(0, 50), consumers=U(0, 50), growth=U(0, 2), contact=U(0, 2), yield_factor=U(0, 1), loss=U(0, 2))

    def second(resource, consumers, growth, contact, yield_factor, loss):
        # Reactions: birth, encounter, death. Net change = stoichiometry times event rates.
        v = np.array([[1, -1, 0], [0, yield_factor, -1]]) @ [growth * resource, contact * resource * consumers, loss * consumers]
        return dict(resource_rate=v[0], consumer_rate=v[1])
    return draw, second


@lens("sampling")
def _():
    def draw():
        return dict(frequency=U(0, 100), sample_rate=U(1, 50), index=I(0, 500))

    def second(frequency, sample_rate, index):
        alias = min(abs(frequency - k * sample_rate) for k in range(0, 110))
        turns = Fraction(frequency) * index / Fraction(sample_rate)
        return dict(alias=alias, sample=math.cos(2 * math.pi * float(turns % 1)))
    return draw, second


def h2(p):
    return 0.0 if p <= 0 or p >= 1 else -p * math.log2(p) - (1 - p) * math.log2(1 - p)


@lens("channel")
def _():
    def draw():
        return dict(input_one=U(0, 1), flip=U(0, 1), repeats=2 * I(1, 499) + 1, correlation=U(.001, .999))

    def second(input_one, flip, repeats, correlation):
        out = lambda q: q * (1 - flip) + (1 - q) * flip
        best = -minimize_scalar(lambda q: -(h2(out(q)) - h2(flip)), bounds=(0, 1), method="bounded", options=dict(xatol=1e-9)).fun
        concentration = (1 - correlation) / correlation
        wrong = stats.betabinom.sf(repeats // 2, repeats, flip * concentration, (1 - flip) * concentration)
        return dict(output_one=out(input_one), capacity=best, vote_wrong=wrong, vote_rate=1 / repeats)
    return draw, second


@lens("compression")
def _():
    def draw():
        return dict(distortion=U(0.001, 1), symbol_rate=U(0, 200))

    def second(distortion, symbol_rate):
        # Search all binary test channels that meet the error budget for a fair source.
        D = distortion
        if D >= .5:
            return dict(rate=0, bit_rate=0)

        def info(a):
            b = 2 * D - a
            one = (a + 1 - b) / 2
            return h2(one) - (h2(a) + h2(b)) / 2
        r = minimize_scalar(info, bounds=(0, 2 * D), method="bounded", options=dict(xatol=1e-10)).fun
        return dict(rate=r, bit_rate=r * symbol_rate)
    return draw, second


@lens("computation")
def _():
    def draw():
        w, m = I(0, 52), I(2, 65536)
        return dict(word=I(0, 2**w - 1), width=w, modulus=m, initial=I(0, m - 1))

    def second(word, width, modulus, initial):
        s = (initial * 2**width + word) % modulus
        return dict(state=s, accepted=int(s == 0))
    return draw, second


@lens("inference")
def _():
    def draw():
        return dict(prior=U(0, 1), likelihood=U(0.01, 1), alternative=U(0.01, 1))

    def second(prior, likelihood, alternative):
        odds = prior / (1 - prior) * likelihood / alternative
        e = likelihood - (1 - prior) * (likelihood - alternative)
        return dict(posterior=odds / (1 + odds), evidence=e)
    return draw, second


@lens("learning")
def _():
    def draw():
        return dict(prior=U(0, 1), rate=U(0, 1), outcome=I(0, 1))

    def second(prior, rate, outcome):
        return dict(prediction_error=outcome - prior, next_expectation=float(np.average([prior, outcome], weights=[1 - rate, rate])))
    return draw, second


@lens("decision")
def _():
    def draw():
        return dict(sure=U(0, 1), alpha=U(1, 6), beta=U(1, 6), plays=I(1, 2))

    def second(sure, alpha, beta, plays):
        # Average over the unknown success chance directly, then pick the best rule in each branch.
        B = stats.beta(alpha, beta)
        E = lambda f: quad(lambda t: f(t) * B.pdf(t), 0, 1, epsabs=1e-12, epsrel=1e-11)[0]
        mean = E(lambda t: t)
        if plays == 1:
            known, trial = sure, mean
        else:
            known = sure + max(sure, mean)
            win = max(E(lambda t: t * t), sure * mean)
            lose = max(E(lambda t: (1 - t) * t), sure * (1 - mean))
            trial = mean + win + lose
        return dict(try_unknown=int(trial > known), value=max(known, trial), advantage=trial - known)
    return draw, second


@lens("strategy")
def _():
    def draw():
        s, p, r, t = sorted(U(0, 10) for _ in range(4))
        return dict(temptation=t, reward=r, punishment=p, sucker=s, discount=U(0, .95))

    def second(temptation, reward, punishment, sucker, discount):
        def gain(d):
            w = d ** np.arange(6000)
            return (1 - d) * (np.sum(w * reward) - (temptation + np.sum(w[1:] * punishment)))
        edge = brentq(gain, 0, .9975) if gain(.9975) > 0 else float("nan")
        return dict(threshold=edge, margin=gain(discount))
    return draw, second


@lens("signaling")
def _():
    def draw():
        return dict(premium=U(0, 10), high_cost=U(0, 10), low_cost=U(0, 10))

    def second(premium, high_cost, low_cost):
        sends = [premium - c > 0 for c in (high_cost, low_cost)]
        return dict(high_gain=premium - high_cost, low_gain=premium - low_cost, separates=int(sends == [True, False]))
    return draw, second


@lens("market")
def _():
    def draw():
        a, c = sorted((U(0, 20), U(0, 20)))
        return dict(supply_base=a, supply_slope=U(.1, 5), demand_base=c, demand_slope=U(.1, 5))

    def second(supply_base, supply_slope, demand_base, demand_slope):
        p = brentq(lambda p: demand_base - demand_slope * p - supply_base - supply_slope * p, -1, 1000, xtol=1e-13)
        return dict(price=p, quantity=demand_base - demand_slope * p)
    return draw, second


@lens("matching", n=16)
def _():
    cases = itertools.cycle(itertools.product((0, 1), repeat=4))

    def draw():
        return dict(zip(("first", "second", "program0", "program1"), next(cases)))

    def second(first, second, program0, program1):
        want, pick = (first, second), (program0, program1)
        stable = []
        for a in ((0, 1), (1, 0)):
            # A pair blocks when both strictly prefer each other to what they hold.
            if not any(a[i] != want[i] and pick[want[i]] == i for i in (0, 1)):
                stable.append(a)
        best = max(stable, key=lambda a: sum(a[i] == want[i] for i in (0, 1)))
        free, asked, held, calls = [0, 1], [0, 0], {}, 0
        while free:
            i = free.pop(0)
            j = want[i] if not asked[i] else 1 - want[i]
            asked[i] += 1
            calls += 1
            if j not in held:
                held[j] = i
            elif pick[j] == i:
                free.append(held[j])
                held[j] = i
            else:
                free.append(i)
        return dict(assignment0=best[0], assignment1=best[1], proposals=calls)
    return draw, second


@lens("voting")
def _():
    names = ("abc", "acb", "bac", "bca", "cab", "cba")

    def draw():
        return {k: I(0, 9) for k in names} | dict(abc=I(1, 9))

    def second(**n):
        ballots = [k for k in names for _ in range(n[k])]
        out = {f"plurality_{c}": sum(b[0] == c for b in ballots) for c in "abc"}
        return out | {f"borda_{c}": sum(2 - b.index(c) for b in ballots) for c in "abc"}
    return draw, second


@lens("allocation", tol=1e-5)
def _():
    def draw():
        return dict(budget=U(1, 50), weight_a=U(.1, 5), weight_b=U(.1, 5), cap_a=U(.5, 60),
                    curvature_a=R.choice([0, U(1.1, 4)]))

    def second(budget, weight_a, weight_b, cap_a, curvature_a):
        def utility(a):
            return a ** (1 - curvature_a) / (1 - curvature_a) if curvature_a else math.log(a)

        top = min(cap_a, budget * (1 - 1e-12))
        x = minimize_scalar(lambda x: -weight_a * utility(x) - weight_b * math.log(budget - x), bounds=(1e-12, top),
                            method="bounded", options=dict(xatol=1e-11)).x
        return dict(amount_a=x, amount_b=budget - x, binding=int(x > cap_a * (1 - 1e-6)))
    return draw, second


@lens("behavior")
def _():
    def draw():
        return dict(opportunity=U(0, 1), state=U(0, 1), if_present=U(0, 1), if_absent=U(0, 1))

    def second(opportunity, state, if_present, if_absent):
        out = dict(action=0.0, with_state=0.0, without_state=0.0, state_only=0.0)
        for s, a in itertools.product((0, 1), repeat=2):
            q = if_present if s else if_absent
            w = opportunity * (state if s else 1 - state) * (q if a else 1 - q)
            out["action"] += w * a
            out["with_state"] += w * s * a
            out["without_state"] += w * (1 - s) * a
            out["state_only"] += w * s * (1 - a)
        return out
    return draw, second


@lens("causation")
def _():
    def draw():
        return dict(share_a=U(0, 1), treated_a=U(.01, .99), treated_b=U(.01, .99), with_a=U(-5, 5), without_a=U(-5, 5),
                    with_b=U(-5, 5), without_b=U(-5, 5))

    def second(share_a, treated_a, treated_b, **y):
        # List every kind of person, then condition on treatment or weight by the inverse of its probability.
        people = [(s * (p if t else 1 - p), p if t else 1 - p, t, y[f"{'with' if t else 'without'}_{k}"], y[f"with_{k}"] - y[f"without_{k}"])
                  for k, s, p in (("a", share_a, treated_a), ("b", 1 - share_a, treated_b)) for t in (0, 1)]
        found, weighted = ([np.average([v[3] for v in people if v[2] == t], weights=[w(v) for v in people if v[2] == t]) for t in (0, 1)]
                           for w in (lambda v: v[0], lambda v: v[0] / v[1]))
        taken = [v for v in people if v[2]]
        return dict(association=found[1] - found[0], effect=weighted[1] - weighted[0], bias=found[1] - found[0] - weighted[1] + weighted[0],
                    effect_on_treated=np.average([v[4] for v in taken], weights=[v[0] for v in taken]))
    return draw, second


@lens("scaling")
def _():
    def draw():
        return dict(amount=U(.1, 10), size=U(.1, 10), new_size=U(.1, 10), exponent=U(-1, 2))

    def second(amount, size, new_size, exponent):
        # Grow in small relative steps, each adding its share times the exponent.
        def grow(a, b):
            return ode(lambda t, y: [exponent * math.log(b / a) * y[0]], [amount], 1)[0]
        y = grow(size, new_size)
        return dict(new_amount=y, per_unit=(y / new_size) / (amount / size), per_doubling=grow(1, 2) / amount)
    return draw, second


@lens("work", tol=1e-5)
def _():
    def draw():
        cold = U(200, 400)
        return dict(hot_K=cold * U(1.05, 4), cold_K=cold, heat_J=U(0, 1000), share=U(0, 1))

    def second(hot_K, cold_K, heat_J, share):
        # The most work is what is left once the cold side has received as much entropy as the hot side lost.
        most = linprog([-1, 0], A_ub=[[0, -1 / cold_K]], b_ub=[-1 / hot_K], A_eq=[[1, 1]], b_eq=[1]).x[0]

        # The engine touches each side through a conductor. Choose its hot end for the most power.
        def power(x):
            flow = hot_K - x
            # Entropy balance inside: flow / x = (y - cold) / y.
            y = cold_K / (1 - flow / x)
            return -(flow - (y - cold_K)), y / x
        x = minimize_scalar(lambda x: power(x)[0], bounds=(hot_K / 2 * (1 + cold_K / hot_K), hot_K), method="bounded",
                            options=dict(xatol=1e-9)).x
        work = share * most * heat_J
        return dict(work_J=work, limit=most, at_full_power=1 - power(x)[1], heat_per_work=share / most,
                    entropy_J_K=(heat_J - work) / cold_K - heat_J / hot_K)
    return draw, second


@lens("pooling")
def _():
    def draw():
        return dict(risks=I(1, 40), spread=U(0, 10), correlation=U(0, 1))

    def second(risks, spread, correlation):
        table = spread**2 * (correlation * np.ones((risks, risks)) + (1 - correlation) * np.eye(risks))
        share = np.full(risks, 1 / risks)
        left = share @ table @ share
        # However many join, what they share is the covariance of two of them.
        return dict(average_spread=math.sqrt(left), total_spread=math.sqrt(table.sum()), worth_of=spread**2 / left,
                    floor=spread * math.sqrt(correlation))
    return draw, second


@lens("delegation")
def _():
    def draw():
        idle = U(0, .8)
        return dict(success_tried=U(idle + .05, 1), success_idle=idle, cost=U(0, 20), value=U(0, 200), bonus=U(0, 100))

    def second(success_tried, success_idle, cost, value, bonus):
        def pay(b, tries):
            p = success_tried if tries else success_idle
            return sum(q * w for q, w in ((p, b), (1 - p, 0))) - tries * cost
        least = brentq(lambda b: pay(b, 1) - pay(b, 0), -1, 1e4, xtol=1e-12)
        tries = int(pay(bonus, 1) >= pay(bonus, 0))
        p = success_tried if tries else success_idle
        return dict(tries=tries, least_bonus=least, rent=pay(least, 1), owner=p * (value - bonus),
                    surplus=success_tried * value - cost - success_idle * value)
    return draw, second


@lens("complementarity", tol=1e-5)
def _():
    def draw():
        return dict(amount_a=U(.2, 10), amount_b=U(.2, 10), weight_a=U(.05, .95), substitution=R.choice([1, U(.05, 1), U(-4, -.05)]))

    def second(amount_a, amount_b, weight_a, substitution):
        r = substitution

        def output(a, b):
            # Solve for the output that makes the weighted powers balance.
            return brentq(lambda y: weight_a * (a / y)**r + (1 - weight_a) * (b / y)**r - 1, min(a, b) * .999, max(a, b) * 1.001, xtol=1e-14)
        h, k = 1e-4 * amount_a, 1e-4 * amount_b
        corners = [[output(amount_a + i * h, amount_b + j * k) for j in (-1, 1)] for i in (-1, 1)]
        return dict(output=output(amount_a, amount_b), worth_a=(output(amount_a + h, amount_b) - output(amount_a - h, amount_b)) / (2 * h),
                    worth_b=(output(amount_a, amount_b + k) - output(amount_a, amount_b - k)) / (2 * k),
                    boost=(corners[1][1] - corners[1][0] - corners[0][1] + corners[0][0]) / (4 * h * k))
    return draw, second


@lens("landscape")
def _():
    def draw():
        return dict(traits=I(1, 8), slope=U(0, 2.5))

    def second(traits, slope):
        # Visit every design and integrate over its own random part.
        def chance(away):
            def below(x):
                return stats.gumbel_r.pdf(x) * stats.gumbel_r.cdf(x - slope)**away * stats.gumbel_r.cdf(x + slope)**(traits - away)
            return quad(below, -5, 45, points=[0, 5], limit=200)[0]
        chances = [chance(d) for d in range(traits + 1)]
        peaks = sum(chances[sum(design)] for design in itertools.product((0, 1), repeat=traits))
        return dict(peaks=peaks, favored_peak=chances[0], of_chance=peaks / (2**traits / (traits + 1)))
    return draw, second


class SecondMethodTests(TestCase):
    def test_every_lens_agrees_with_a_second_method(self):
        self.assertEqual(set(SECOND), set(MODELS))
        for name, (n, tol, draw, second) in SECOND.items():
            compared = set()
            for _ in range(n):
                drawn = draw()
                inputs = {k: v for k, v in drawn.items() if not k.startswith("_")}
                got, want = predict(name, inputs), second(**drawn)
                for key in got.keys() & want.keys():
                    here, there = float(got[key]), float(want[key])
                    if math.isnan(there):
                        continue
                    gap = abs(here - there) / max(1.0, abs(here), abs(there))
                    if key == "lag_rad":
                        gap = abs((here - there + math.pi) % math.tau - math.pi)
                    compared.add(key)
                    self.assertLessEqual(gap, tol, (name, key, here, there, inputs))
            self.assertTrue(compared, name)
