"""V30.6 workspace-contained access to original frozen V30.5 artifacts.

Only a safe basename selects a file, with fixed source and version. The engine
provides values; this adapter neither evaluates external code nor measures a
fixture. The private scratch directory rejects redirects and hard links. Like
the frozen writer, this is local application storage, not a sandbox against
another process concurrently replacing the trusted workspace directories.
"""
from pathlib import Path
import re
import stat

from ..v305 import ast, evidence, policies
from .engine import ArtifactDraft, FIXTURES, REVISION, SOURCE, VerifyResult

_PACKAGE = Path(__file__).absolute().parent
SCRATCH = _PACKAGE/"scratch"
SUFFIX = ".v305"
_LABEL = re.compile(r"[a-z0-9][a-z0-9_-]{0,31}",re.ASCII)
_SHA = re.compile(r"[0-9a-f]{64}",re.ASCII)
_REPARSE_POINT = getattr(stat,"FILE_ATTRIBUTE_REPARSE_POINT",0x400)
_RESERVED = frozenset({"con","prn","aux","nul"}|
                      {f"{prefix}{n}" for prefix in ("com","lpt") for n in range(10)})

EvidenceError = evidence.EvidenceError


class StateError(ValueError):
    def __init__(self,status,reason):
        self.status=status
        super().__init__(f"{status}: {reason}")


def _require(ok,status,reason):
    if not ok:
        raise StateError(status,reason)


def validate_label(label):
    """Return original safe label unchanged; no path normalization or case folding."""
    _require(type(label) is str and _LABEL.fullmatch(label) and label not in _RESERVED,
             "unsafe_label","expected a non-reserved lowercase label (1–32 ASCII chars)")
    return label


def _lstat(path):
    try:
        return path.lstat()
    except FileNotFoundError:
        return None
    except OSError as e:
        raise StateError("unsafe_state_path","cannot safely inspect the selected state path") from e


def _ordinary(path,mode,s):
    if s is None:
        return False
    _require(mode(s.st_mode) and not stat.S_ISLNK(s.st_mode)
             and not (getattr(s,"st_file_attributes",0)&_REPARSE_POINT),
             "unsafe_state_path","state path cannot be a redirect or special file")
    try:
        resolved=path.resolve(strict=True)
    except (OSError,RuntimeError) as e:
        raise StateError("unsafe_state_path","cannot safely resolve state path") from e
    _require(resolved==path,"unsafe_state_path","workspace path was redirected")
    return True


def _directory(create):
    _require(_ordinary(_PACKAGE,stat.S_ISDIR,_lstat(_PACKAGE)),
             "unsafe_state_path","trusted package directory is unavailable")
    before=_lstat(SCRATCH)
    if before is None and create:
        try:
            SCRATCH.mkdir(mode=0o700,parents=False,exist_ok=False)
        except FileExistsError:
            pass  # another local creator; lstat below still checks it
        except OSError as e:
            raise StateError("unavailable","cannot create local state directory") from e
        before=_lstat(SCRATCH)
    _ordinary(SCRATCH,stat.S_ISDIR,before)
    return before is not None


def _file(label,*,create_dir=False):
    label=validate_label(label)
    present=_directory(create_dir)
    path=SCRATCH/(label+SUFFIX)
    s=_lstat(path) if present else None
    _ordinary(path,stat.S_ISREG,s)
    if s is not None:
        _require(s.st_nlink==1,"unsafe_state_path","hard-linked state files are not allowed")
    return path,s is not None


def _point(x):
    _require(type(x) in (tuple,list) and len(x)==3
             and all(type(i) is int and 0<=i<=2 for i in x),
             "invalid_receipt","invalid ternary point")
    return tuple(x)


def _unique(values,observations):
    """Freshly check the exact frozen candidate semantics, not an asserted label."""
    try:
        possible=policies.filter_candidates(tuple(ast.catalog()),observations)
    except (ValueError,TypeError) as e:
        raise StateError("invalid_state","malformed acquisition evidence") from e
    _require(bool(possible),"contradiction","no bounded procedure fits the acquisition evidence")
    _require(len(possible)==1,"insufficient","acquisition evidence does not select a unique DSL procedure")
    _require(values==possible[0],"contradiction","saved procedure disagrees with acquired evidence")


def _verified(proc):
    _require((proc.source,proc.revision)==(SOURCE,REVISION),"stale","source or revision mismatch")
    _require(proc.prior_kind=="conditional_within_DSL","insufficient",
             "standalone provisional data is not a V30.6 learned artifact")
    if proc.status=="refuted":
        # Recheck that this used to be a valid candidate without taking the
        # contradicted predictions as facts. Frozen frame keeps exact rows even
        # after refutation, but no chronology beyond append-through-this-API.
        by_point=dict(zip(ast.POINTS,proc.signature))
        observed_support=tuple((p,y) for p,y in proc.observations if by_point[p]==y)
        _unique(proc.signature,observed_support)
    else:
        _unique(proc.signature,proc.observations)
    return proc


class StateStore:
    """One trusted module-relative scratch folder; no caller-supplied path root."""

    def path(self,label):
        return _file(label)[0]

    def labels(self):
        if not _directory(False):
            return ()
        result=[]
        for path in SCRATCH.iterdir():
            if path.suffix==SUFFIX:
                try:
                    _,is_state=_file(path.stem)
                except StateError:
                    continue
                if is_state:
                    result.append(path.stem)
        return tuple(sorted(result))

    def load(self,label):
        path,exists=_file(label)
        _require(exists,"unknown","no artifact with this label")
        proc=evidence.load(path,source=SOURCE,revision=REVISION)
        _file(label)  # detect path replacement by ordinary concurrent writers
        return _verified(proc)

    def create(self,label,artifact):
        """Create a fresh artifact only from uniquely identified acquisition."""
        path,exists=_file(label)
        _require(not exists,"exists","learn cannot replace an existing state")
        _require(type(artifact) is ArtifactDraft,"insufficient","no identified acquisition artifact")
        _require((artifact.source,artifact.revision)==(SOURCE,REVISION),"stale","draft binding mismatch")
        _require(artifact.prior_kind=="conditional_within_DSL" and artifact.codec=="ast",
                 "insufficient","draft is not a learned V30.5 procedure")
        _require(type(artifact.observations) is tuple and 1<=len(artifact.observations)<=len(ast.POINTS),
                 "insufficient","draft requires bounded acquisition evidence")
        try:
            sig=ast.signature(artifact.payload)
        except (ValueError,TypeError) as e:
            raise StateError("invalid_state","draft is not a bounded AST") from e
        _unique(sig,artifact.observations)
        path,_=_file(label,create_dir=True)
        proc=evidence.write(path,source=SOURCE,revision=REVISION,
                            prior_kind=artifact.prior_kind,codec=artifact.codec,
                            payload=artifact.payload,observations=artifact.observations)
        _file(label)
        return _verified(proc)

    def observe(self,label,receipt,*,expected_sha256=None):
        """Record one new engine measurement through the frozen atomic writer."""
        path,exists=_file(label)
        _require(exists,"unknown","no artifact with this label")
        _require(type(receipt) is VerifyResult and receipt.fixture in FIXTURES,
                 "invalid_receipt","one public engine verify receipt is required")
        _require((receipt.source,receipt.revision)==(SOURCE,REVISION),"stale","receipt binding mismatch")
        _require(type(receipt.expected_sha256) is str and _SHA.fullmatch(receipt.expected_sha256),
                 "invalid_receipt","missing prior state digest")
        _require(expected_sha256 is None or expected_sha256==receipt.expected_sha256,
                 "stale","caller and verification bind different states")
        x=_point(receipt.point)
        _require(type(receipt.value) is int and 0<=receipt.value<=2,
                 "invalid_receipt","invalid observed trit")
        current=self.load(label)
        _require(current.sha256==receipt.expected_sha256,"stale","verification targets a prior state")
        predicted=current.query(x)
        _require(x not in dict(current.observations),"already_observed",
                 "cannot replace or recount an existing measurement")
        comparison=("no_prediction" if predicted.value is None else
                    "match" if predicted.value==receipt.value else "mismatch")
        _require((predicted.value,predicted.status,comparison)==
                 (receipt.predicted,receipt.prediction_status,receipt.comparison),
                 "invalid_receipt","verification receipt does not match the state")
        out=evidence.observe(path,source=SOURCE,revision=REVISION,point=x,value=receipt.value,
                             expected_sha256=receipt.expected_sha256)
        _file(label)
        return _verified(out)
