# Kernel plan

This directory is a standalone Python library with no third-party dependencies. Copy it into another project to define finite binary64 computations and refine known monotone thresholds. Model domains, dimensions, applicability, and reference equations belong to the caller.

```python
from kernelplan import kernel

def event(integrated_rate):
    return -(-integrated_rate).expm1()

@kernel
def probability(rate, duration):
    return event(rate * duration)

print(probability(0.1, 5))
```

The decorator traces register dependencies once. It shares identical operations, cancels double negation and removes unused work. It preserves operand order. The portable evaluator and the Rust generator use the same operations. A kernel returns one scalar and accepts positional inputs. Put branching and domain checks outside it. Use validated finite inputs for which intermediate operations are defined. Overflow and invalid arithmetic can behave differently in Python and Rust.

```python
import ctypes
from pathlib import Path
from kernelplan import build

output = Path("rates.so").resolve()
build([probability], Path("build"), output)
native = probability.bind(ctypes.CDLL(str(output)))
print(native(0.1, 5))
```

Compile trusted kernels during packaging. The build uses Rust's optimized scalar math with the platform math library. Validate each backend against an independent numerical reference, including decision boundaries.

`kernelplan.crossing.Crossing` accepts a regular integer lattice in units of `1 / scale`. Call `observe(value)` once per point in ascending grid order. Then call `refine(function)` to search within the first passing interval. The caller must establish continuity and monotonicity on the full range. The result is a rounded numerical estimate.
