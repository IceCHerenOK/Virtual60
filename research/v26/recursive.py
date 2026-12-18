"""One unnormalized Sylvester-Hadamard transform entry, via block recursion."""


def _first_moment(power: int, index: int) -> int:
    """Sum i*(-1)**popcount(index&i) over 0 <= i < 2**power."""
    if power == 0:
        return 0
    if index == 0:
        return ((1 << power) - 1) << (power - 1)
    if index & (index - 1):
        return 0
    return -(index << (power - 1))


def _affine_block(m: int, power: int, a: int, b: int) -> int:
    """(a,b) transform entry of T[i,j] = m+1+i-j, m = 2**power."""
    # S(index) is m at zero and zero otherwise. The first moments cancel
    # when both masks are zero; multiplication by a nonzero S is a shift.
    if b == 0:
        if a == 0:
            return (m + 1) << (2 * power)
        return _first_moment(power, a) << power
    if a == 0:
        return -(_first_moment(power, b) << power)
    return 0


def point(n: int, a: int, b: int) -> int:
    """Return Python int (H_n L_n H_n.T)[a,b], 0-based, L[i,j]=max(0,i+1-j)."""
    if type(n) is not int or type(a) is not int or type(b) is not int:
        raise TypeError("n, a and b must be Python int values")
    if n <= 0 or n & (n - 1):
        raise ValueError("n must be a positive power of two")
    if not 0 <= a < n or not 0 <= b < n:
        raise ValueError("a and b must lie in [0,n)")

    result = depth = 0
    while n > 1:
        m = n >> 1
        high_a = a >= m
        high_b = b >= m
        if high_a:
            a -= m
        if high_b:
            b -= m
        term = _affine_block(m, m.bit_length() - 1, a, b) << depth
        result += -term if high_a else term

        # The two diagonal copies of L_m combine with multiplier 0 or 2.
        if high_a != high_b:
            return result
        depth += 1
        n = m
    # H_1 = L_1 = [1].
    return result + (1 << depth)
