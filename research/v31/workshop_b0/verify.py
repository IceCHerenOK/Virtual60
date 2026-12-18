"""Independent finite geometry checker for Workshop B.0.

Only the dataclasses come from world; the geometry is derived here from basis
vectors, matrix columns, cross products, and eight transformed vertices.
No planner, exact operator implementation, real tool, or file I/O.
"""
from itertools import permutations, product

from .world import Box, Rule

BASIS=((1,0,0),(0,1,0),(0,0,1))
WORK=(-80,80)
CENTER=(-64,64)
HALF=(1,16)
def dot(a,b):
    return sum(x*y for x,y in zip(a,b,strict=True))
def cross(a,b):
    return (a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0])
def determinant(columns):
    return dot(columns[0],cross(columns[1],columns[2]))
def scaled(s,v):
    return tuple(s*x for x in v)
def add(a,b):
    return tuple(x+y for x,y in zip(a,b,strict=True))
def column(code):
    if type(code) is not int or code not in (-3,-2,-1,1,2,3):
        raise ValueError("invalid signed column")
    return scaled(1 if code>0 else -1,BASIS[abs(code)-1])
def code(vec):
    if sum(abs(v) for v in vec)!=1:
        raise ValueError("rotation didn't produce a signed unit vector")
    return next((i+1)*v for i,v in enumerate(vec) if v)
def basis(orientation):
    out=tuple(column(x) for x in orientation)
    if len(out)!=3 or determinant(out)!=1 or any(dot(out[i],out[j]) for i in range(3) for j in range(i)):
        raise ValueError("orientation isn't a proper signed permutation")
    return out
def local_to_world(cols,v):
    """Multiply column matrix by one local vector."""
    return tuple(sum(cols[j][i]*v[j] for j in range(3)) for i in range(3))
def _corners(center,half,cols):
    return tuple(add(center,local_to_world(cols,tuple(s*h for s,h in zip(signs,half))))
                 for signs in product((-1,1),repeat=3))
def vertices(box):
    if type(box) is not Box:raise ValueError("expected Box")
    return _corners(box.center,box.half,basis(box.orientation))
def reference_aabb(box):
    """Closed min/max over all eight vertices, not a direct permutation table."""
    points=vertices(box)
    return (tuple(min(p[i] for p in points) for i in range(3)),
            tuple(max(p[i] for p in points) for i in range(3)))

def _quarter(v,axis,sense):
    # Rodrigues' formula at +/−pi/2: v_parallel + sense(axis × v_perp).
    return add(scaled(dot(v,axis),axis),scaled(sense,cross(axis,v)))

def reference(box,rule,direction):
    """One exact independent state transition, None only for blocked geometry."""
    if type(box) is not Box or type(rule) is not Rule:
        raise ValueError("expected Box and Rule")
    if type(direction) is not int or direction not in (-1,1):
        raise ValueError("direction must be -1 or +1")
    if type(rule.axis) is not int or not 0<=rule.axis<3 or type(rule.sign) is not int or rule.sign not in (-1,1):
        raise ValueError("malformed rule")
    cols=basis(box.orientation)
    axis=rule.axis
    sense=direction*rule.sign
    c,h=box.center,box.half
    if rule.kind=="move" and rule.frame in ("local","world"):
        vector=cols[axis] if rule.frame=="local" else BASIS[axis]
        c=add(c,scaled(sense,vector))
    elif rule.kind=="resize" and rule.frame=="local":
        h=tuple(v+(sense if i==axis else 0) for i,v in enumerate(h))
    elif rule.kind=="turn" and rule.frame=="world":
        cols=tuple(_quarter(v,BASIS[axis],sense) for v in cols)
    else:
        raise ValueError("unknown bounded transform")
    orientation=tuple(code(v) for v in cols)
    basis(orientation)
    if not all(CENTER[0]<=x<=CENTER[1] for x in c) or not all(HALF[0]<=x<=HALF[1] for x in h):
        return None
    if not all(WORK[0]<=v<=WORK[1] for p in _corners(c,h,cols) for v in p):
        return None
    return Box(c,h,orientation)

def validate(box,rule,direction,actual):
    """Check returned pose AND occupancy; equal bounds alone are insufficient."""
    ref=reference(box,rule,direction)
    if ref is None:return actual is None
    if type(actual) is not Box:return False
    return actual==ref and set(vertices(actual))==set(vertices(ref))

ORIENTATIONS_REF=tuple(sorted(
    seq for seq in (
        tuple((perm[i]+1)*signs[i] for i in range(3))
        for perm in permutations(range(3))
        for signs in product((-1,1),repeat=3))
    if determinant(tuple(column(v) for v in seq))==1))
