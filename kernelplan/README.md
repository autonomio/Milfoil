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

Compile trusted kernels during packaging. The build emits a scalar function and a batch loop for each graph. Validate each backend against an independent numerical reference, including decision boundaries.

`kernelplan.crossing.Crossing` accepts a regular integer lattice in units of `1 / scale`. Call `observe(value)` once per point in ascending grid order. Then call `refine(function)` to search within the first passing interval. The caller must establish continuity and monotonicity on the full range. The result is a rounded numerical estimate.

## Batched execution

```python
from array import array
from kernelplan.packed import Series

series = Series(ctypes.CDLL(str(output)))
values = array("d", [0.0]) * 100_000
# Vary duration from 0 to 99.999 in millisecond steps, holding rate fixed.
series.fill(values, 0, len(values), probability, 1, (0.1, 0), 0, 1, 1000)
```

The compiler inlines composed kernels, deduplicates operations and specializes each loop for the selected varying register. It computes invariant subgraphs once per span. The input at position `i` is `(start + step * i) / denominator`. Each numerator is exact before division. The destination is a writable array of doubles.

The compiler uses the same scalar operations for individual predictions and batches. It advances the exact integer numerator and divides only when evaluating a point. It preserves operand order and disables loop and straight-line vectorization. `series.ordered_levels(values)` counts distinct levels in a finite monotone column without allocating an index array. Zero signals a reversal or nonfinite value.
