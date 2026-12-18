"""Exact CPU sketches; no historical model, corpus, or accelerator required."""
from fractions import Fraction


def capacity_bytes(slots, bits_per_slot):
    """Minimum whole bytes for all fixed-width patterns, without side information."""
    if type(slots) is not int or slots < 0:
        raise ValueError("slots must be a nonnegative integer")
    if type(bits_per_slot) is not int or bits_per_slot < 1:
        raise ValueError("bits_per_slot must be a positive integer")
    return (slots * bits_per_slot + 7) // 8


def _factor_shape(factors):
    if type(factors) not in (tuple, list) or not 1 <= len(factors) <= 16:
        raise ValueError("expected one to sixteen square factors")
    sides = []
    for factor in factors:
        if type(factor) not in (tuple, list) or not 1 <= len(factor) <= 8:
            raise ValueError("factor side outside [1, 8]")
        size = len(factor)
        for row in factor:
            if type(row) not in (tuple, list) or len(row) != size:
                raise ValueError("factor must be square")
            if any(type(x) is not int or abs(x) > 1024 for x in row):
                raise ValueError("factor entries must be small integers")
        sides.append(size)
    return tuple(sides)


def _entry(factors, sides, r, c):
    z = 1
    for factor, side in zip(reversed(factors), reversed(sides)):
        r, i = divmod(r, side)
        c, j = divmod(c, side)
        z *= factor[i][j]
    return z


def kron_sum_entry(terms, row, column):
    """Query one entry of a sum of Kronecker products, without a dense tensor."""
    if type(terms) not in (tuple, list) or not 1 <= len(terms) <= 8:
        raise ValueError("expected one to eight product terms")
    sides = _factor_shape(terms[0])
    if any(_factor_shape(term) != sides for term in terms[1:]):
        raise ValueError("all terms must have the same factors' shapes")
    side = 1
    for value in sides:
        side *= value
    if any(type(x) is not int or not 0 <= x < side for x in (row, column)):
        raise ValueError("coordinate outside the logical matrix")
    return sum(_entry(term, sides, row, column) for term in terms)


def _hadamard_sign(j, k):
    return -1 if (j & k).bit_count() & 1 else 1


def hadamard_ramp_entry(side, row, column):
    """One exact entry of H L H^T with L[i,j] = max(i-j+1, 0)."""
    if (type(side) is not int or not 1 <= side <= 65536
            or side & (side - 1)):
        raise ValueError("side must be a power of two in [1, 65536]")
    if any(type(x) is not int or not 0 <= x < side for x in (row, column)):
        raise ValueError("coordinate outside the ramp matrix")
    count = moment = result = 0
    for i in range(side):
        sign = _hadamard_sign(column, i)
        count += sign
        moment += i * sign
        result += _hadamard_sign(row, i) * ((i + 1) * count - moment)
    return result


def _linear(weights, inputs):
    return tuple(sum(a * b for a, b in zip(row, inputs)) for row in weights)


def _residuals(reference, approximation, inputs):
    if (type(reference) is not tuple or type(approximation) is not tuple
            or not reference or len(reference) != len(approximation)
            or not all(type(row) is tuple and row for row in reference + approximation)):
        raise ValueError("expected nonempty matrices with equal shapes")
    width = len(reference[0])
    if (not all(len(row) == width and all(type(x) is int for x in row)
                for row in reference + approximation)
            or type(inputs) is not tuple or not inputs
            or not all(type(v) is tuple and len(v) == width
                       and all(type(x) is int for x in v) for v in inputs)):
        raise ValueError("expected matching rectangular integer inputs")
    pairs = [(_linear(reference, x), _linear(approximation, x)) for x in inputs]
    truth = tuple(a for a, _ in pairs)
    residual = tuple(tuple(a - b for a, b in zip(y, z)) for y, z in pairs)
    return truth, residual


def fit_bias(reference, approximation, calibration):
    """Fit one mean residual vector using calibration rows only."""
    _, residual = _residuals(reference, approximation, calibration)
    return tuple(Fraction(sum(column), len(column)) for column in zip(*residual))


def relative_output_sse(reference, approximation, inputs, *, bias=None):
    """Squared output error / squared reference output norm for these inputs."""
    truth, residual = _residuals(reference, approximation, inputs)
    width = len(reference)
    if bias is None:
        bias = (0,) * width
    if (type(bias) is not tuple or len(bias) != width
            or not all(type(x) in (int, Fraction) for x in bias)):
        raise ValueError("bias must be a matching exact numeric vector")
    energy = sum(x * x for row in truth for x in row)
    if not energy:
        raise ValueError("relative error is undefined at zero reference energy")
    loss = sum((x - b) ** 2 for row in residual for x, b in zip(row, bias))
    return Fraction(loss, energy)


def run():
    # Entirely invented integer factors. The API only queries two addresses.
    identity = tuple(tuple(int(i == j) for j in range(8)) for i in range(8))
    terms = tuple((identity,) * 10 for _ in range(4))
    side = 8 ** 10
    print("Kronecker address count:", side ** 2)
    print("Hypothetical stored factor slots (four terms):", 4 * 10 * 8 * 8)
    print("Selected entries:", kron_sum_entry(terms, side - 1, side - 1),
          kron_sum_entry(terms, 0, 1))
    print("Arbitrary 10^18 FP16 bit patterns require bytes:", capacity_bytes(10 ** 18, 16))
    print("Hadamard ramp DC at n=16:", hadamard_ramp_entry(16, 0, 0))

    reference = ((3, 1), (2, -2))
    approximation = ((2, 1), (1, -2))
    bias = fit_bias(reference, approximation, ((3, -2), (3, 0), (3, 2)))
    print("Calibration-only bias:", tuple(map(str, bias)))
    for label, inputs in (("matching", ((3, 3), (3, 5))), ("shifted", ((-3, 3), (-3, 5)))):
        base = relative_output_sse(reference, approximation, inputs)
        corrected = relative_output_sse(reference, approximation, inputs, bias=bias)
        print(f"{label} synthetic regime relative squared error: {base} -> {corrected}")
    print("Scope: exact toy calculations, not a model benchmark.")


if __name__ == "__main__":
    run()
