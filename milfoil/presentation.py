"""Present engine values in the asker's terms. Receipts, models and their units never change."""

from math import floor, log10
import re

# Exact conversions only. Anything else is shown in the lens's own unit.
_PREFIXED = ("W", "J", "Pa", "N", "Hz", "m")
_TIME = (("d", 86400), ("h", 3600), ("min", 60))


def preference(text):
    """The temperature scale an inquiry is written in, if it names one."""
    text = text.lower()
    if re.search(r"°\s*f\b|fahrenheit", text):
        return "F"
    if re.search(r"°\s*c\b|celsius|centigrade", text):
        return "C"
    return "K" if "kelvin" in text else None


def axis(unit, values, prefer=None, term=None):
    """How to show values recorded in unit: dict(unit, scale, offset, digits, duration).

    term is what the quantity stands for in a topic. Its own unit counts the same number, so nothing is converted."""
    values = [v for v in values if isinstance(v, (int, float))] or [0]
    lo, hi = min(values), max(values)
    size = max(abs(lo), abs(hi))
    if term and term["unit"] != unit:
        # A scale made for the topic is a rough one, so two figures say all it can.
        return _axis(term["unit"], 1, 0, lo, hi, figures=2)
    if unit == "K" and prefer != "K":
        if prefer == "F":
            return _axis("°F", 1.8, -459.67, lo, hi)
        # Everyday questions think in Celsius. Keep kelvin for stars and cryogenics.
        if prefer == "C" or 173.15 <= lo and hi <= 673.15:
            return _axis("°C", 1, -273.15, lo, hi)
    if unit == "s":
        for name, seconds in _TIME:
            if size >= 2 * seconds:
                return _axis(name, 1 / seconds, 0, lo, hi, duration=name != "d")
    if unit in _PREFIXED:
        for prefix, power in (("G", 9), ("M", 6), ("k", 3)):
            if size >= 10 ** (power + 1):
                return _axis(prefix + unit, 10 ** -power, 0, lo, hi)
    return _axis(unit, 1, 0, lo, hi)


def _axis(unit, scale, offset, lo, hi, *, duration=False, figures=3):
    span = abs(hi - lo) * scale
    reference = span or abs(lo * scale + offset)
    # Three significant figures across the range shown.
    digits = 0 if not reference else max(0, min(6, figures - 1 - floor(log10(reference))))
    # Never more than four significant figures: 20.39 °C, not 20.390 °C.
    size = max(abs(lo * scale + offset), abs(hi * scale + offset))
    if size >= 1:
        digits = min(digits, max(0, 3 - floor(log10(size))))
    return dict(unit=unit, scale=scale, offset=offset, digits=digits, duration=duration)


def value(v, shown):
    return v * shown["scale"] + shown["offset"]


def text(v, shown, *, unit=True, compact=False):
    """A value as people read it: 16.7 °C, 2 h 16 min, −5 °C. Compact drops trailing zeros: 20 W/K."""
    v = value(v, shown)
    if shown["duration"] and unit:
        whole, small = ("h", "min") if shown["unit"] == "h" else ("min", "s")
        sign, v = ("−" if v < 0 else ""), abs(v)
        major, minor = divmod(round(v * 60), 60)
        return sign + (f"{major} {whole} {minor} {small}" if major and minor else
                       f"{minor} {small}" if minor else f"{major} {whole}")
    # Equal decimals across a range keep compared values aligned: 21.0 and 16.7.
    number = (f"{v:,.0f}" if abs(v) >= 1e4 else f"{v:.4g}") if compact else f"{v:.{shown['digits']}f}"
    if not number.strip("-0."):
        number = number.lstrip("-")
    number = number.replace("-", "−")
    return f"{number} {shown['unit']}" if unit and shown["unit"] else number


def count(n):
    return ("no", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine")[n] if n < 10 else f"{n:,}"


def label(key, term=None):
    return term["means"] if term else re.sub(r"_(m_s|s|kg|m|K|N|W|rad|Hz)$", "", key).replace("_", " ")


def case_names(hypotheses, inputs, prefer=None, terms={}):
    """Readable names for cases, from their own words or the values that set them apart."""
    names = {}
    for case, values in hypotheses.items():
        # A code with a number in it says less than its values. Words written for a reading are kept.
        if values and re.search(r"\d", case) and not (terms and " " in case.strip()):
            parts = [label(k, terms.get(k)) + " " + text(v, axis(inputs.get(k, ""), [v], prefer, terms.get(k)), compact=True)
                     for k, v in values.items()]
            names[case] = " · ".join(parts)
        else:
            words = case.replace("_", " ").strip()
            names[case] = words[:1].upper() + words[1:] if words else case
    if len(set(names.values())) < len(names):
        return {case: case for case in hypotheses}
    return names
