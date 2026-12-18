"""Reference NumPy interpreter for the structured affine state variant."""
from dataclasses import dataclass
import re
import numpy as np
from chain22 import _integer

_BODY = """x = digits_be(a);
h = u[x[0]];
h = u[x[1]] + h * g[x[1]];
for i = 2..8 do h = u[x[i]] + (h @ A[i-2]) * g[x[i]];
logit(a) = h @ head[x[9]];
"""
_TOKEN = re.compile(r"[A-Za-z_]+|[0-9]+|\.\.|[][();=@*+-]|[ \r\n\t]+")


def emit(alphabet=64):
    return f"alphabet {Plan(alphabet).alphabet};\n" + _BODY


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
    return tokens


def parse(source):
    tokens = _tokens(source)
    if len(tokens) < 3 or not re.fullmatch(r"[1-9][0-9]?", tokens[1]):
        raise ValueError("invalid alphabet declaration")
    a = int(tokens[1])
    if tokens != _tokens(emit(a)):
        raise ValueError("unsupported state expression")
    return Plan(a)


@dataclass(frozen=True)
class Plan:
    alphabet: int = 64

    def __post_init__(self):
        object.__setattr__(self, "alphabet", _integer(self.alphabet, 2, 64, "alphabet"))

    @property
    def entries(self):
        return self.alphabet ** 10

    @property
    def parameters(self):
        return 10 * self.alphabet ** 2

    def _views(self, flat):
        if (not isinstance(flat, np.ndarray) or flat.dtype not in (np.float32, np.float64)
                or flat.shape != (self.parameters,) or not flat.flags.c_contiguous):
            raise ValueError("expected contiguous floating point state parameters")
        v = flat.astype(np.float64, copy=False).reshape(10, self.alphabet, self.alphabet)
        return v[0], v[1], v[2:9], v[9]

    def _prefix(self, flat, context):
        if len(context) != 9:
            raise ValueError("expected nine symbols")
        x = [_integer(i, 0, self.alphabet-1, "symbol") for i in context]
        u, g, mats, head = self._views(flat)
        h = u[x[1]] + u[x[0]] * g[x[1]]
        for m, i in zip(mats, x[2:]):
            h = u[i] + (h @ m) * g[i]
        return h, head

    def at(self, flat, address):
        a = _integer(address, 0, self.entries - 1, "address")
        digits = [0] * 10
        for i in range(9, -1, -1):
            a, digits[i] = divmod(a, self.alphabet)
        h, head = self._prefix(flat, digits[:9])
        return float(h @ head[digits[9]])

    def logits(self, flat, context):
        h, head = self._prefix(flat, context)
        return head @ h

    def mix(self, flat, probs):
        u, g, mats, head = self._views(flat)
        p = np.asarray(probs)
        if p.shape != (9, self.alphabet) or p.dtype.kind not in "iuf":
            raise ValueError("expected [9, alphabet] probability matrix")
        p = p.astype(np.float64, copy=False)
        masses = p.sum(axis=1)
        if (not np.isfinite(p).all() or (p < 0).any()
                or not np.allclose(masses, 1, atol=1e-6, rtol=0)):
            raise ValueError("expected normalized rows")
        means, gates = p @ u, p @ g
        h = means[0]
        mass = masses[0]
        for i in range(1, 9):
            if i >= 2:
                h = h @ mats[i-2]
            h = mass * means[i] + h * gates[i]
            mass *= masses[i]
        return head @ h

    def inner(self, flat, other):
        u, g, mats, head = self._views(flat)
        v, f, other_mats, other_head = self._views(other)
        # Exact prefix sums of states and cross-products over shared digits.
        uu, uf, gv, gf = u.T @ v, u.T @ f, g.T @ v, g.T @ f
        su, sg, sv, sf = (t.sum(axis=0) for t in (u, g, v, f))
        left, right, cross = su, sv, uu
        count = self.alphabet
        for i in range(1, 9):
            if i >= 2:
                a, b = mats[i-2], other_mats[i-2]
                left, right, cross = left @ a, right @ b, a.T @ cross @ b
            cross = count * uu + uf * right[None, :] + gv * left[:, None] + gf * cross
            left, right = count * su + left * sg, count * sv + right * sf
            count *= self.alphabet
        return float(np.sum(cross * (head.T @ other_head)))
