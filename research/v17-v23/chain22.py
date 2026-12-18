"""Reference interpreter for ordered tensor-train contraction, NumPy CPU."""
from dataclasses import dataclass
from numbers import Integral
import re
import numpy as np


DEFAULT_RANKS = (1, 8, 8, 8, 8, 8, 8, 10, 10, 12, 1)
_RULE = "logit(a) = ordered_product(i=0..9, core[i][digit_be(a,i)]);"
_TOKEN = re.compile(r"[A-Za-z_]+|[0-9]+|\.\.|[][(),;=]|[ \r\n\t]+")


def _tokens(source):
    if not isinstance(source, str) or not 1 <= len(source) <= 4096:
        raise ValueError("expected 1..4096 characters")
    pos = 0
    tokens = []
    while pos < len(source):
        m = _TOKEN.match(source, pos)
        if m is None:
            raise ValueError(f"invalid character at {pos}")
        if not m[0].isspace():
            tokens.append(m[0])
        pos = m.end()
    return tuple(tokens)


def _integer(x, low, high, label):
    if isinstance(x, bool) or not isinstance(x, Integral) or not low <= int(x) <= high:
        raise ValueError(f"{label} must be an integer in [{low}, {high}]")
    return int(x)


def emit(ranks=DEFAULT_RANKS, alphabet=64):
    p = Plan(tuple(ranks), alphabet)
    dims = ", ".join(map(str, p.ranks))
    return f"alphabet {p.alphabet};\nranks [{dims}];\n{_RULE}\n"


def parse(source):
    tokens = _tokens(source)
    if len(tokens) != 28 + len(_tokens(_RULE)):
        raise ValueError("expected alphabet, eleven ranks and one product")
    nums = (tokens[1], *tokens[5:26:2])
    if not all(re.fullmatch(r"[1-9][0-9]?", n) for n in nums):
        raise ValueError("invalid numeric literal")
    alphabet, *ranks = map(int, nums)
    if tokens != _tokens(emit(ranks, alphabet)):
        raise ValueError("unsupported tensor expression")
    return Plan(tuple(ranks), alphabet)


@dataclass(frozen=True)
class Plan:
    ranks: tuple = DEFAULT_RANKS
    alphabet: int = 64

    def __post_init__(self):
        a = _integer(self.alphabet, 2, 64, "alphabet")
        r = tuple(_integer(v, 1, 65, "rank") for v in self.ranks)
        if len(r) != 11 or r[0] != 1 or r[-1] != 1:
            raise ValueError("expected eleven ranks with unit boundaries")
        object.__setattr__(self, "alphabet", a)
        object.__setattr__(self, "ranks", r)

    @property
    def entries(self):
        return self.alphabet ** 10

    @property
    def parameters(self):
        return self.alphabet * sum(a*b for a, b in zip(self.ranks, self.ranks[1:]))

    def _checked(self, cores):
        if not isinstance(cores, (tuple, list)) or len(cores) != 10:
            raise ValueError("expected ten cores")
        for i, g in enumerate(cores):
            if (not isinstance(g, np.ndarray) or g.dtype not in (np.float32, np.float64)
                    or g.shape != (self.alphabet, self.ranks[i], self.ranks[i+1])):
                raise ValueError(f"invalid core {i}")
        return cores

    def _prefix(self, cores, context):
        if len(context) != 9:
            raise ValueError("expected nine symbols")
        x = np.ones(1, dtype=np.float64)
        for i, digit in enumerate(context):
            d = _integer(digit, 0, self.alphabet-1, "symbol")
            x = x @ cores[i][d]
        return x

    def at(self, cores, address):
        cores = self._checked(cores)
        a = _integer(address, 0, self.entries - 1, "address")
        digits = [0] * 10
        for i in range(9, -1, -1):
            a, digits[i] = divmod(a, self.alphabet)
        return float(self._prefix(cores, digits[:9]) @ cores[9][digits[9], :, 0])

    def logits(self, cores, context):
        cores = self._checked(cores)
        return cores[9][:, :, 0] @ self._prefix(cores, context)

    def mix(self, cores, probs):
        cores = self._checked(cores)
        p = np.asarray(probs)
        if p.shape != (9, self.alphabet) or p.dtype.kind not in "iuf":
            raise ValueError("expected real probability matrix [9, alphabet]")
        p = p.astype(np.float64, copy=False)
        if (not np.isfinite(p).all() or (p < 0).any()
                or not np.allclose(p.sum(axis=1), 1, atol=1e-6, rtol=0)):
            raise ValueError("expected finite nonnegative normalized rows")
        x = np.ones(1, dtype=np.float64)
        for weights, core in zip(p, cores):
            x = x @ np.tensordot(weights, core, axes=1)
        return cores[9][:, :, 0] @ x

    def inner(self, cores, other):
        left = self._checked(cores)
        right = self._checked(other)
        # E' = sum_s A_s.T @ E @ B_s. No Cartesian product of addresses.
        env = np.ones((1, 1), dtype=np.float64)
        for a, b in zip(left, right):
            env = (a.transpose(0, 2, 1) @ env @ b).sum(axis=0)
        return float(env[0, 0])
