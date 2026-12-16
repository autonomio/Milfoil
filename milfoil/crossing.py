"""Only allow continuous monotone axes justified by the model, never by a sample trend."""

from kernelplan.crossing import Crossing


def compile_crossing(m, model, grid):
    if (m.steps or m.projections or m.hypotheses or m.sweep.mode != "exact"
            or len(m.controls) != 1 or len(m.targets) != 1):
        raise ValueError("Crossing requires one exact unprojected axis, model, case and target")
    control, = m.controls
    bound, = m.targets.values()
    # The age derivative of the cumulative hazard increment has the sign of shape - 1.
    if (model, control) == ("renewal", "age"):
        increasing = m.fixed["shape"] >= 1
    elif (model, control) in {("renewal", "horizon"), ("extremes", "tail"), ("percolation", "p")}:
        increasing = True
    else:
        raise ValueError("Crossing needs a known monotone model and continuous control")
    threshold = bound.min if increasing else bound.max
    if (bound.min is not None and bound.max is not None) or threshold is None or not 0 < threshold < 1:
        raise ValueError("Use a single interior probability target in the model's direction")
    start, step, count = grid.lattice(control)
    scale = 10 ** m.crossing.places
    if step is None or (start * scale).denominator != 1 or (step * scale).denominator != 1:
        raise ValueError("Use a regular grid aligned to the requested decimal places")
    return Crossing(int(start * scale), int(step * scale), count, scale, threshold, increasing=increasing)
