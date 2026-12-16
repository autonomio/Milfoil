"""Build the numerical operations independently of phenomenon names and input validation."""

from kernelplan import kernel


def event(change):
    return -(-change).expm1()


@kernel
def memoryless(horizon, scale):
    return event(horizon / scale)


@kernel
def wide_window(age, horizon, scale, shape):
    return event((age / scale + horizon / scale)**shape - (age / scale)**shape)


@kernel
def short_window(age, horizon, scale, shape):
    # Avoid subtracting two nearly equal cumulative hazards.
    return event((age / scale)**shape * (shape * (horizon / age).log1p()).expm1())


@kernel
def any_success(probability, trials):
    return event(-(trials * (-probability).log1p()))


@kernel
def connected(p, length, paths):
    return any_success(p**length, paths)


KERNELS = (memoryless, wide_window, short_window, any_success, connected)
