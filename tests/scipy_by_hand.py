"""The worked questions for SciPy, answered a second way: by trying every plan, by a formula, or by the rule that each
last hour must pay the same, in plain Python without SciPy. tests/test_solver_scipy_questions.py holds SciPy's answers
against these."""

import math


def _halve(ok, inside, outside, steps=60):
    """The edge between a value where ok holds and one where it does not."""
    for _ in range(steps):
        middle = (inside + outside) / 2
        inside, outside = (middle, outside) if ok(middle) else (inside, middle)
    return inside


# ------------------------------------------------------------------ everyday life: the way to work

def commute_trip(way, leave_early, bus_delay, rain_chance):
    trip = 30 + bus_delay if way == "bus" else 38 + 15 * rain_chance if way == "bike" else 25 + 2 * bus_delay
    return max(0, trip - 35 - leave_early)


def commute():
    """Every way and every minute of leaving early, a hundredth of a minute apart. Lateness only grows with the bus
    delay and the rain, so the worst lies at the top of both ranges. Among plans with no lateness if things go as
    expected, the best is the one whose worst is least."""
    plans = [(way, step / 100) for way in ("bus", "bike", "car") for step in range(1501)]
    expected = {plan: commute_trip(*plan, 5, 0.2) for plan in plans}
    worst = {plan: commute_trip(*plan, 25, 0.8) for plan in plans}
    best = min(plans, key=lambda plan: (expected[plan], worst[plan], -plan[1]))
    bike = [step / 100 for step in range(1501) if commute_trip("bike", step / 100, 5, 0.2) <= 0]
    return dict(best=best, value=expected[best], worst=worst[best], anyway=expected[("bus", 0.0)],
                anyway_worst=commute_trip("bus", 0, 25, 0), leave_early_from=min(bike))


# ------------------------------------------------------------------ rules or law: the months of parental allowance

def allowance(net):
    return min(1800, max(300, 0.65 * net))


def household(mine, theirs, partner_pay):
    return mine * allowance(1900) + (14 - mine) * 1900 + theirs * allowance(partner_pay) + (14 - theirs) * partner_pay


def allowed(mine, theirs, home=True):
    both = mine >= 2 and theirs >= 2
    return mine <= 12 and theirs <= 12 and mine + theirs <= (14 if both else 12) and (not home or mine + theirs >= 14)


def parental_months():
    """Every split of the months the rules allow. Income grows with the partner's pay, so the worst is at its lowest."""
    plans = [(a, b) for a in range(15) for b in range(15) if allowed(a, b)]
    best = max(plans, key=lambda plan: household(*plan, 3000))
    free = max(((a, b) for a in range(15) for b in range(15) if allowed(a, b, home=False)), key=lambda plan: household(*plan, 3000))
    edge = _halve(lambda pay: household(*best, pay) >= 55000, 3400, 2600)
    return dict(best=best, value=household(*best, 3000), worst=household(*best, 2600), anyway=household(7, 7, 3000),
                anyway_worst=household(7, 7, 2600), pay_edge=edge, home_costs=household(*free, 3000) - household(*best, 3000))


# ------------------------------------------------------------------ health: the latest coffee

def caffeine_at_bedtime(coffee_hour, half_life):
    return 95 * 0.5 ** ((23 - coffee_hour) / half_life) + 40 * 0.5 ** (9 / half_life)


def caffeine():
    """The slowest half-life leaves the most caffeine, and solving the formula for the hour gives the edge."""
    tea = 40 * 0.5 ** (9 / 7)
    return dict(latest=23 - 7 * math.log2(95 / (50 - tea)), leaning_worst=caffeine_at_bedtime(15, 7))


# ------------------------------------------------------------------ money or business: the workshop

def workshop_profit(tables, chairs, shelves, board_price):
    return 150 * tables + 45 * chairs + 60 * shelves - board_price * (4 * tables + chairs + 2 * shelves)


def workshop(board_price=10):
    """Every number of tables and chairs, with as many shelves as the boards, hours and finishing still allow: each
    shelf adds profit at any board price in the range."""
    best, value = None, -math.inf
    for tables in range(301):
        for chairs in range(1201):
            boards, hours, finishing = 1600 - 4 * tables - chairs, 1200 - 3 * tables - chairs, 400 - tables - 0.5 * chairs
            shelves = min(600, math.floor(boards / 2 + 1e-9), hours, math.floor(4 * finishing + 1e-9))
            if shelves < 0:
                continue
            profit = workshop_profit(tables, chairs, shelves, board_price)
            if profit > value + 1e-9:
                best, value = (tables, chairs, shelves), profit
    boards = 4 * best[0] + best[1] + 2 * best[2]
    return dict(best=best, value=value, worst=workshop_profit(*best, 12), anyway=workshop_profit(100, 300, 200, 10),
                anyway_worst=workshop_profit(100, 300, 200, 12), price_edge=10 + (value - 40000) / boards)


# ------------------------------------------------------------------ engineering or science: the insulation

def yearly_cost(thickness, conductivity, energy_price):
    return 100 * 4 * thickness / 25 + 100 * 80000 * energy_price / (1000 * (0.5 + thickness / (100 * conductivity)))


def insulation():
    """Where the cost of one more centimetre equals the heat it saves: a * d + B / (R0 + d / (100 k)) is least at
    d = 100 k (sqrt(B / (100 k a)) - R0)."""
    a, k, b = 16, 0.04, 100 * 80000 * 0.15 / 1000
    best = 100 * k * (math.sqrt(b / (100 * k * a)) - 0.5)
    under = lambda d: yearly_cost(d, 0.04, 0.15) <= 600
    return dict(best=best, value=yearly_cost(best, 0.04, 0.15), worst=yearly_cost(best, 0.045, 0.2), anyway=yearly_cost(10, 0.04, 0.15),
                anyway_worst=yearly_cost(10, 0.045, 0.2), from_=_halve(under, best, 0), to=_halve(under, best, 30))


# ------------------------------------------------------------------ relationships: whose family at Christmas

MINE, HERS = ["mine", "split", "home", "hers"], ["hers", "split", "home", "mine"]


def holidays(drive_hours=4):
    """The worse of the two ranks for each visit the drive allows, the lowest first."""
    open_ = [visit for visit in MINE if visit not in ("mine", "split") or drive_hours <= 4]
    return min(open_, key=lambda visit: max(MINE.index(visit), HERS.index(visit)))


def holidays_answer():
    rank = lambda visit: max(MINE.index(visit), HERS.index(visit)) + 1
    flip = _halve(lambda hours: holidays(hours) == "split", 3, 6)
    return dict(best=holidays(), value=rank(holidays()), anyway=rank("home"), flip=flip, after=holidays(6))


# ------------------------------------------------------------------ taste or culture: the film night

RANKINGS = dict(anna=["Dune", "Arrival", "Parasite", "Amelie", "Paddington 2"], ben=["Amelie", "Dune", "Paddington 2", "Arrival", "Parasite"],
                cleo=["Arrival", "Dune", "Amelie", "Paddington 2", "Parasite"], dev=["Dune", "Parasite", "Arrival", "Paddington 2", "Amelie"])
MINUTES = {"Dune": 166, "Arrival": 116, "Parasite": 132, "Amelie": 122, "Paddington 2": 103}


def top_two(film):
    return sum(film in ranking[:2] for ranking in RANKINGS.values())


def film_night(start_hour=20.5):
    """The film in most top twos that still ends by midnight."""
    return max((film for film in MINUTES if start_hour + MINUTES[film] / 60 <= 24), key=top_two)


def film_answer():
    return dict(best=film_night(), value=top_two(film_night()), anyway=top_two("Paddington 2"), flip=24 - MINUTES["Dune"] / 60,
                after=film_night(21.5))


# ------------------------------------------------------------------ learning: the hours before the exams

FULL, PACE = dict(maths=30, history=20, chemistry=25), dict(maths=3, history=1.5, chemistry=2.5)


def points(hours, pace=PACE):
    return sum(FULL[name] * (1 - math.exp(-hours[name] / pace[name])) for name in FULL)


def study_hours():
    """The best split pays the same for the last hour in every subject: FULL / PACE * exp(-hours / PACE) is one number,
    found by halving until the hours add up to 10."""
    def split(level):
        return {name: min(6, max(0, PACE[name] * math.log(FULL[name] / (PACE[name] * level)))) for name in FULL}
    level = _halve(lambda level: sum(split(level).values()) >= 10, 1e-6, 100)
    best, slow = split(level), dict(maths=4, history=2, chemistry=3)
    planned = dict(maths=4, history=3, chemistry=3)
    return dict(best=best, value=points(best), worst=points(best, slow), anyway=points(planned), anyway_worst=points(planned, slow))
