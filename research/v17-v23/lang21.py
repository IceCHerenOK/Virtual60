"""Virtual60: restricted index expressions and a single FFN pair operation."""
from dataclasses import dataclass
import math
import re
import numpy as np


_TERMS = {
    "direct": "direct[m,r,b]",
    "rows": "rows[m,r]",
    "cols": "cols[m,b]",
    "hi": "hi[m,r//16]",
    "lo": "lo[m,r%16]",
}
_LAYOUTS = {"direct": ("direct",), "factor": ("rows", "cols"),
            "tree": ("hi", "lo", "cols")}
_OP = "pair(x,l) = gelu(x @ transpose(W[2*l])) @ W[2*l+1];"
_TOKEN = re.compile(r"[a-zA-Z]+|[0-9]+|//|[][(),;=@*+%^]|[ \r\n\t]+")
_ERF = np.frompyfunc(math.erf, 1, 1)


def _tokens(source):
    if not isinstance(source, str) or not 1 <= len(source) <= 4096:
        raise ValueError("expected 1..4096 characters")
    words = []
    pos = 0
    while pos < len(source):
        match = _TOKEN.match(source, pos)
        if not match:
            raise ValueError(f"invalid character at {pos}")
        if not match[0].isspace():
            words.append(match[0])
        pos = match.end()
    return tuple(words)


def _check(layout, group, hidden):
    if not isinstance(layout, str) or layout not in _LAYOUTS:
        raise ValueError("expected direct, factor or tree")
    if type(group) is not int or group not in (4, 8, 16, 32, 64):
        raise ValueError("invalid group")
    if type(hidden) is not int or not 16 <= hidden <= 1048576 or hidden % 16:
        raise ValueError("hidden must be a multiple of 16 in [16,1048576]")


def emit(layout, group, hidden):
    _check(layout, group, hidden)
    expr = " ^ ".join(_TERMS[name] for name in _LAYOUTS[layout])
    return (f"hidden {hidden}; group {group};\n"
            f"id(m,r,b) = {expr};\n"
            f"W[m,r,k] = book[id(m,r,k//{group}),k%{group}];\n"
            f"{_OP}\n")


def parse(source):
    words = _tokens(source)
    pos = 0

    def accept(expr):
        nonlocal pos
        pattern = _tokens(expr)
        if words[pos:pos+len(pattern)] != pattern:
            return False
        pos += len(pattern)
        return True

    def expect(expr):
        if not accept(expr):
            raise ValueError(f"expected {expr} at token {pos}")

    def number():
        nonlocal pos
        if pos >= len(words) or not re.fullmatch(r"[1-9][0-9]{0,6}", words[pos]):
            raise ValueError(f"expected positive integer at token {pos}")
        pos += 1
        return int(words[pos-1])

    expect("hidden")
    h = number()
    expect("; group")
    g = number()
    expect("; id(m,r,b) =")
    terms = []
    while True:
        name = next((name for name, expr in _TERMS.items() if accept(expr)), None)
        if name is None or name in terms:
            raise ValueError(f"invalid or repeated index term at token {pos}")
        terms.append(name)
        if not accept("^"):
            break
    layout = next((key for key, names in _LAYOUTS.items() if set(names) == set(terms)), None)
    if layout is None:
        raise ValueError("unsupported combination of address terms")
    expect(f"; W[m,r,k] = book[id(m,r,k//{g}),k%{g}];")
    expect(_OP)
    if pos != len(words):
        raise ValueError("unexpected tokens after pair")
    return Plan(layout, g, h)


def _index(i, size):
    if isinstance(i, (bool, np.bool_)) or not isinstance(i, (int, np.integer)) or not 0 <= int(i) < size:
        raise IndexError("index outside tensor")
    return int(i)


def _array(a, dtype, shape):
    if not isinstance(a, np.ndarray) or a.dtype != dtype or a.shape != shape or not a.flags.c_contiguous:
        raise ValueError(f"expected contiguous {dtype} {shape}")


@dataclass(frozen=True)
class Plan:
    layout: str
    group: int
    hidden: int

    def __post_init__(self):
        _check(self.layout, self.group, self.hidden)

    @property
    def logical_weights(self):
        return 6 * self.hidden * 64

    @property
    def book_bytes(self):
        return 256 * self.group * 2

    @property
    def _shapes(self):
        h, c = self.hidden, 64 // self.group
        return {"direct": (6, h, c), "rows": (6, h), "cols": (6, c),
                "hi": (6, h // 16), "lo": (6, 16)}

    @property
    def code_bytes(self):
        return sum(math.prod(self._shapes[n]) for n in _LAYOUTS[self.layout])

    def _views(self, book, codes):
        _array(book, np.float16, (256, self.group))
        _array(codes, np.uint8, (self.code_bytes,))
        arrays = {}
        start = 0
        for name in _LAYOUTS[self.layout]:
            shape = self._shapes[name]
            end = start + math.prod(shape)
            arrays[name] = codes[start:end].reshape(shape)
            start = end
        return arrays

    def _id(self, arrays, m, r, b):
        if self.layout == "direct":
            return arrays["direct"][m, r, b]
        row = (arrays["rows"][m, r] if self.layout == "factor" else
               arrays["hi"][m, r // 16] ^ arrays["lo"][m, r % 16])
        return row ^ arrays["cols"][m, b]

    def at(self, book, codes, m, r, k):
        m, r, k = _index(m, 6), _index(r, self.hidden), _index(k, 64)
        idx = self._id(self._views(book, codes), m, r, k // self.group)
        return float(book[idx, k % self.group])

    def _block(self, book, views, m, start, end):
        r = np.arange(start, end)[:, None]
        b = np.arange(64 // self.group)
        return book[self._id(views, m, r, b)].reshape(end - start, 64).astype(np.float32)

    def expand(self, book, codes):
        views = self._views(book, codes)
        out = np.empty((6, self.hidden, 64), dtype=np.float32)
        for m in range(6):
            out[m] = self._block(book, views, m, 0, self.hidden)
        return out

    def pair(self, x, book, codes, layer):
        m = 2 * _index(layer, 3)
        views = self._views(book, codes)
        x = np.asarray(x, dtype=np.float32)
        if x.ndim != 2 or x.shape[1] != 64:
            raise ValueError("expected x[N,64]")
        out = np.zeros_like(x)
        for start in range(0, self.hidden, 8):
            end = start + 8
            z = x @ self._block(book, views, m, start, end).T
            erf = _ERF(z / np.float32(math.sqrt(2))).astype(np.float32)
            y = (0.5 * z) * (1 + erf)
            out += y @ self._block(book, views, m + 1, start, end)
        return out
