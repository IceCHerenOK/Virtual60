"""B.0: exact bounded box transformations; not CAD or a real tool.

The three signed 1-based world axes in Box.orientation are the images of the
local x/y/z unit vectors (matrix columns). A positive world quarter-turn follows
the right-hand rule about the box center, not the global origin. A local move
uses the current signed axis image; local resize changes one local half-extent.

Policies receive opaque handles through a separate session, never the evaluator's
world map. Python object privacy alone is not a security sandbox.
"""
from dataclasses import dataclass
from itertools import permutations, product

CENTER_LIMIT = 64
HALF_LIMIT = 16
WORK_LIMIT = 80
IDENTITY = (1,2,3)
HANDLES = tuple(f"u{i:02d}" for i in range(9))
OPS = HANDLES
_KINDS = ("move","resize","turn")
_FRAMES = {"move":("local","world"), "resize":("local",), "turn":("world",)}


def _permutation_sign(p):
    return -1 if sum(p[i]>p[j] for i in range(3) for j in range(i+1,3))%2 else 1


ORIENTATIONS = tuple(sorted(
    tuple(p[i]*s[i] for i in range(3))
    for p in permutations(IDENTITY)
    for s in product((-1,1),repeat=3)
    if _permutation_sign(p)*s[0]*s[1]*s[2]==1
))


def _ints(value, low, high):
    return (type(value) is tuple and len(value)==3
            and all(type(v) is int and low<=v<=high for v in value))


@dataclass(frozen=True, slots=True)
class Box:
    center: tuple[int,int,int]
    half: tuple[int,int,int]
    orientation: tuple[int,int,int]

    def __post_init__(self):
        if not _ints(self.center,-CENTER_LIMIT,CENTER_LIMIT):
            raise ValueError("center must contain three integers in [-64,64]")
        if not _ints(self.half,1,HALF_LIMIT):
            raise ValueError("half must contain three integers in [1,16]")
        if not _ints(self.orientation,-3,3) or self.orientation not in ORIENTATIONS:
            raise ValueError("orientation must be a right-handed signed axis permutation")


@dataclass(frozen=True, slots=True)
class Rule:
    kind: str
    axis: int
    sign: int
    frame: str

    def __post_init__(self):
        if (type(self.kind) is not str or self.kind not in _FRAMES
                or type(self.axis) is not int or self.axis not in (0,1,2)
                or type(self.sign) is not int or self.sign not in (-1,1)
                or type(self.frame) is not str or self.frame not in _FRAMES[self.kind]):
            raise ValueError("invalid bounded operator rule")


RULES = tuple(
    Rule(kind,axis,sign,frame)
    for kind in _KINDS for axis in range(3)
    for sign in (-1,1) for frame in _FRAMES[kind]
)


def aabb(box: Box) -> tuple[tuple[int,int,int],tuple[int,int,int]]:
    """Closed world-space lower and upper AABB corners, always in [-80,80]."""
    if type(box) is not Box:
        raise ValueError("expected Box")
    extent = [0,0,0]
    for h,axis in zip(box.half,box.orientation):
        extent[abs(axis)-1] = h
    return (tuple(x-h for x,h in zip(box.center,extent)),
            tuple(x+h for x,h in zip(box.center,extent)))


# Image of each positively signed basis vector under a positive quarter turn.
_TURN_PLUS = ((1,3,-2),(-3,2,1),(2,-1,3))
_TURN_MINUS = ((1,-3,2),(3,2,-1),(-2,1,3))


def apply_rule(box: Box, rule: Rule, direction: int) -> Box | None:
    """Apply one unit or quarter-turn, or None for a valid but blocked move.

    The input state is immutable. No clipping, no partial action, no host I/O
    and no implicit success on a blocked boundary. A negative direction uses
    the exact inverse operation when applied to a valid reached state.
    """
    if type(box) is not Box or type(rule) is not Rule:
        raise ValueError("expected a Box and a Rule")
    if type(direction) is not int or direction not in (-1,1):
        raise ValueError("direction must be -1 or +1")
    step = rule.sign*direction
    axis = rule.axis
    if rule.kind=="move":
        if rule.frame=="local":
            mapped = box.orientation[axis]
            axis = abs(mapped)-1
            step *= 1 if mapped>0 else -1
        center = list(box.center)
        center[axis] += step
        if not -CENTER_LIMIT<=center[axis]<=CENTER_LIMIT:
            return None
        return Box(tuple(center),box.half,box.orientation)
    if rule.kind=="resize":
        half = list(box.half)
        half[axis] += step
        if not 1<=half[axis]<=HALF_LIMIT:
            return None
        return Box(box.center,tuple(half),box.orientation)
    image = (_TURN_PLUS if step==1 else _TURN_MINUS)[axis]
    orientation = tuple(image[abs(o)-1] if o>0 else -image[abs(o)-1] for o in box.orientation)
    return Box(box.center,box.half,orientation)
