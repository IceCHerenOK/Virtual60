"""V30.5 bounded immutable F3 programs and physical table codecs.

Tree terminals are 0,1,2 and A,B,C. Binary ADD/MUL take two child trees.
Seven nodes maximum, no dynamic dispatch, evaluation of source code or OS I/O.
Signatures are 27 ternary results in fixed Cartesian point order.
"""
from __future__ import annotations

from functools import lru_cache
from itertools import product
from types import MappingProxyType
from typing import TypeAlias

MOD = 3
A, B, C = 3, 4, 5
ADD, MUL = 6, 7
MAX_NODES = 7
POINTS = tuple(product(range(MOD), repeat=3))
AST: TypeAlias = int | tuple[int, "AST", "AST"]
Point: TypeAlias = tuple[int, int, int]
Signature: TypeAlias = tuple[int, ...]
_BASE3_MAX = MOD ** len(POINTS)


def _literal(x):
    return type(x) is int and 0 <= x < MOD


def _point(x):
    if (type(x) is not tuple or len(x) != 3 or not all(_literal(v) for v in x)):
        raise ValueError("expected a ternary point")
    return x


def prefix_opcodes(tree: AST) -> tuple[int, ...]:
    """Strictly validate the AST and return its bounded preorder traversal."""
    out = []

    def walk(node):
        if len(out) >= MAX_NODES:
            raise ValueError("AST exceeds seven nodes")
        if type(node) is int and 0 <= node <= C:
            out.append(node)
            return
        if (type(node) is not tuple or len(node) != 3
                or type(node[0]) is not int or node[0] not in (ADD,MUL)):
            raise ValueError("invalid AST node")
        op, left, right = node
        out.append(op)
        walk(left)
        walk(right)

    walk(tree)
    return tuple(out)


def node_count(tree: AST) -> int:
    return len(prefix_opcodes(tree))


def canonical_key(tree: AST) -> tuple[int, tuple[int, ...]]:
    code = prefix_opcodes(tree)
    return len(code), code


def _unsafe_evaluate(tree, point):
    if type(tree) is int:
        return tree if tree < A else point[tree-A]
    op, left, right = tree
    a, b = _unsafe_evaluate(left,point), _unsafe_evaluate(right,point)
    return (a+b if op == ADD else a*b) % MOD


def evaluate(tree: AST, point: Point) -> int:
    prefix_opcodes(tree)
    return _unsafe_evaluate(tree,_point(point))


def signature(tree: AST) -> Signature:
    prefix_opcodes(tree)
    return tuple(_unsafe_evaluate(tree,p) for p in POINTS)


@lru_cache(maxsize=1)
def catalog():
    """Immutable signature→minimal AST map.

    Shorter (or equal-length lexicographically smaller) equivalent children preserve
    the parent's signature and lower its rank. Thus every canonical parent uses
    canonical children. Commuting children with the smaller prefix on the left also
    preserves the signature and never increases the rank.
    """
    best = {}
    # ASCII-free opcodes for deterministic rank, independent of Python repr/version.
    layers = {1: []}
    for terminal in range(C+1):
        sig = signature(terminal)
        code = (terminal,)
        best[sig] = terminal
        layers[1].append((sig,code,terminal))
    for n in range(3,MAX_NODES+1,2):
        layer = {}
        for ln in range(1,n-1,2):
            rn = n-1-ln
            for ls, lc, lt in layers[ln]:
                for rs, rc, rt in layers[rn]:
                    if lc > rc:
                        continue
                    for op in (ADD,MUL):
                        sig = (tuple((a+b)%MOD for a,b in zip(ls,rs)) if op == ADD
                               else tuple((a*b)%MOD for a,b in zip(ls,rs)))
                        if sig in best:
                            continue
                        code = (op,) + lc + rc
                        if sig not in layer or code < layer[sig][0]:
                            layer[sig] = (code,(op,lt,rt))
        items = [(sig,code,tree) for sig,(code,tree) in layer.items()]
        layers[n] = items
        best.update((sig,tree) for sig,_,tree in items)
    return MappingProxyType(dict(sorted(best.items())))


def canonical_ast(tree: AST) -> AST:
    return catalog()[signature(tree)]


def pack_ast(tree: AST) -> bytes:
    """Preorder 3 bits/node, high bits first, zero final low-bit padding."""
    code = prefix_opcodes(tree)
    size = (3*len(code)+7)//8
    word = 0
    for op in code:
        word = (word<<3) | op
    return (word << (8*size-3*len(code))).to_bytes(size,"big")


def unpack_ast(raw: bytes) -> AST:
    """Parse exactly one prefix tree, rejecting trailing bytes/active padding."""
    max_bytes = (MAX_NODES*3+7)//8
    if type(raw) is not bytes or not 1 <= len(raw) <= max_bytes:
        raise ValueError("invalid AST payload width")
    word, width = int.from_bytes(raw,"big"), len(raw)*8
    used = 0

    def parse():
        nonlocal used
        if used >= MAX_NODES or 3*(used+1) > width:
            raise ValueError("truncated or oversized AST")
        used += 1
        op = (word >> (width-3*used)) & 7
        return op if op <= C else (op,parse(),parse())

    tree = parse()
    if len(raw) != (3*used+7)//8:
        raise ValueError("extra bytes after AST")
    pad = width-3*used
    if word & ((1<<pad)-1):
        raise ValueError("nonzero AST padding")
    return tree


def _table(values) -> Signature:
    if (type(values) not in (tuple,list) or len(values) != len(POINTS)
            or not all(_literal(v) for v in values)):
        raise ValueError("expected exactly 27 ternary outputs")
    return tuple(values)


def _bytes(raw, size):
    if type(raw) is not bytes or len(raw) != size:
        raise ValueError("noncanonical table byte width")
    return raw


def pack_base3(values: Signature) -> bytes:
    """27 base-3 digits, first point least significant, stored in 6 LE bytes."""
    word = 0
    for digit in reversed(_table(values)):
        word = MOD * word + digit
    return word.to_bytes(6,"little")


def unpack_base3(raw: bytes) -> Signature:
    word = int.from_bytes(_bytes(raw,6),"little")
    if word >= _BASE3_MAX:
        raise ValueError("base-3 payload outside table range")
    out = []
    for _ in POINTS:
        word, digit = divmod(word,MOD)
        out.append(digit)
    return tuple(out)


def pack_uint8(values: Signature) -> bytes:
    """Plain byte per point; used for the uncompressed control."""
    return bytes(_table(values))


def unpack_uint8(raw: bytes) -> Signature:
    return _table(tuple(_bytes(raw,len(POINTS))))


def pack_2bit(values: Signature) -> bytes:
    """One unsigned 2-bit digit per point; LE with top two bits zero."""
    word = sum(digit << (2*i) for i,digit in enumerate(_table(values)))
    return word.to_bytes(7,"little")


def unpack_2bit(raw: bytes) -> Signature:
    word = int.from_bytes(_bytes(raw,7),"little")
    if word >> (2*len(POINTS)):
        raise ValueError("nonzero 2-bit table padding")
    return _table(tuple((word >> (2*i)) & 3 for i in range(len(POINTS))))
