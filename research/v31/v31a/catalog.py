"""Exact flat F3 AST baseline through 11 expanded nodes, no opcode extensions.

The alphabet and point order are V305's. A semantic key uses one bit plane for
outputs of 1 and one for outputs of 2. TREE values are ordinary nested V305 AST
shapes, not macros or DAG costs; the V305 validator itself still caps at seven.
"""
from functools import lru_cache

from ..v305.ast import A,B,C,ADD,MUL,MOD,POINTS,AST,Point,Signature

MAX_FLAT_NODES = 11
_FULL = (1 << len(POINTS))-1


class FlatCatalogError(ValueError):
    """Invalid finite baseline budget, tree shape, or point."""


def _check_bound(max_nodes):
    if type(max_nodes) is not int or not 1 <= max_nodes <= MAX_FLAT_NODES:
        raise FlatCatalogError("flat AST node bound must be an integer in [1,11]")


def flat_prefix(tree: AST, *, max_nodes=MAX_FLAT_NODES) -> tuple[int,...]:
    """Validate the same V305 alphabet with a separately bounded traversal."""
    _check_bound(max_nodes)
    result = []
    todo = [tree]
    while todo:
        node = todo.pop()
        if len(result) >= max_nodes:
            raise FlatCatalogError("tree exceeds expanded-node bound")
        if type(node) is int and 0 <= node <= C:
            result.append(node)
        elif (type(node) is tuple and len(node)==3 and type(node[0]) is int
              and node[0] in (ADD,MUL)):
            op,left,right = node
            result.append(op)
            todo.extend((right,left))
        else:
            raise FlatCatalogError("invalid flat AST node")
    return tuple(result)


def flat_size(tree: AST, *, max_nodes=MAX_FLAT_NODES) -> int:
    return len(flat_prefix(tree,max_nodes=max_nodes))


def _value(tree,point):
    if type(tree) is int:
        return tree if tree < A else point[tree-A]
    op,lhs,rhs = tree
    a,b = _value(lhs,point),_value(rhs,point)
    return (a+b if op==ADD else a*b)%MOD


def evaluate_flat(tree: AST, point: Point, *, max_nodes=MAX_FLAT_NODES) -> int:
    flat_prefix(tree,max_nodes=max_nodes)
    if type(point) is not tuple or len(point)!=3 or any(type(v) is not int or not 0<=v<MOD for v in point):
        raise FlatCatalogError("expected a ternary point")
    return _value(tree,point)


def flat_signature(tree: AST, *, max_nodes=MAX_FLAT_NODES) -> Signature:
    flat_prefix(tree,max_nodes=max_nodes)
    return tuple(_value(tree,p) for p in POINTS)


def _encode(signature):
    ones = twos = 0
    for i,v in enumerate(signature):
        if v==1:
            ones |= 1<<i
        elif v==2:
            twos |= 1<<i
    return (ones,twos)


def _decode(key):
    ones,twos = key
    return tuple(((ones>>i)&1) + 2*((twos>>i)&1) for i in range(len(POINTS)))


def _combine(lhs,rhs):
    """Both operations in F3 on every point, simultaneously."""
    a1,a2 = lhs
    b1,b2 = rhs
    a0,b0 = _FULL^(a1|a2),_FULL^(b1|b2)
    same_nonzero = (a1&b1)|(a2&b2)
    return ((ADD,((a0&b1)|(a1&b0)|(a2&b2),(a0&b2)|(a2&b0)|(a1&b1))),
            (MUL,(same_nonzero,(a1&b2)|(a2&b1))))


@lru_cache(maxsize=1)
def _exact_table(max_nodes):
    # Every minimal parent uses minimum-size representatives of each child:
    # replacement by a shorter semantic equivalent would shorten the parent.
    # Among equal-size replacements the lexical preorder winner preserves the
    # semantic key and can only improve the parent's canonical sequence.
    terminals = tuple((_encode(flat_signature(t)),(t,),t) for t in range(C+1))
    layers = {1:terminals}
    seen = {key for key,_,_ in terminals}
    for size in range(3,max_nodes+1,2):
        found = {}
        for n in range(1,(size-1)//2+1,2):
            m = size-1-n
            lefts,rights = layers[n],layers[m]
            for i,(lkey,lcode,ltree) in enumerate(lefts):
                for j in range(i if n==m else 0,len(rights)):
                    rkey,rcode,rtree = rights[j]
                    if lcode <= rcode:
                        prefix = lcode+rcode
                        children = (ltree,rtree)
                    else:
                        prefix = rcode+lcode
                        children = (rtree,ltree)
                    for op,key in _combine(lkey,rkey):
                        if key in seen:
                            continue
                        code = (op,)+prefix
                        old = found.get(key)
                        if old is None or code < old[0]:
                            found[key]=(code,(op,)+children)
        layers[size]=tuple((key,code,tree) for key,(code,tree) in found.items())
        seen.update(found)
    # Return immutable cache; flat_catalog hands a new mapping to each caller.
    return tuple(sorted((_decode(key),(size,tree))
                        for size,layer in layers.items() for key,_,tree in layer))


def flat_catalog(max_nodes: int) -> dict[Signature, tuple[int,AST]]:
    """All semantic signatures with shortest flat AST size at most max_nodes."""
    _check_bound(max_nodes)
    return dict(_exact_table(max_nodes))
