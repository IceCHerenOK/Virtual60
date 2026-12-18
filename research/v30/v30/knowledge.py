"""V30: parse only the declared grammar, never tool implementation or prose.

No IO. The caller supplies three *independently trusted* pins; a hash included
by a document or derived from that same document does not establish provenance.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import re
from dataclasses import dataclass

SCHEMA = "virtual60.tool-manifest.v1"
SOURCE = "virtual60/author-declared"
FORM = "y[i]=(a[i]*x[perm[i]]+b[i])%17"
SCALES = (1, 2, 3, 4)
_MAX_BYTES = 2048
_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", re.ASCII)


class ManifestError(ValueError):
    """Unsupported, malformed, or unpinned; no facts should be installed."""


@dataclass(frozen=True, slots=True)
class Knowledge:
    name: str
    revision: str
    n: int
    modulus: int
    scales: tuple[int, ...]
    form: str
    sha256: str

    @property
    def source(self) -> str:
        return SOURCE


def _check_id(value: object) -> str:
    if type(value) is not str or _ID.fullmatch(value) is None:
        raise ManifestError("invalid name or revision")
    return value


def _canonical(value: object) -> str:
    return json.dumps(value, ensure_ascii=True, sort_keys=True,
                      separators=(",", ":"), allow_nan=False)


def _template(name: str, revision: str) -> dict:
    return dict(schema=SCHEMA, source=SOURCE, name=_check_id(name),
                revision=_check_id(revision), n=3, modulus=17, scales=list(SCALES),
                form=FORM, perm="bijection:0..2", bias="0..16")


def make_manifest(name: str, revision: str) -> str:
    """Canonical serialized fixture, containing domains but no parameter values."""
    return _canonical(_template(name, revision))


def _no_duplicates(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise ManifestError("duplicate key")
        out[key] = value
    return out


def _reject_constant(_):
    raise ManifestError("nonfinite numeric literal")


def _load(raw: str | bytes) -> dict:
    try:
        if type(raw) not in (str, bytes) or len(raw) > _MAX_BYTES:
            raise ManifestError("unsupported payload type or length")
        if type(raw) is str:
            if len(raw.encode("utf-8", "strict")) > _MAX_BYTES:
                raise ManifestError("oversized manifest")
        else:
            raw = raw.decode("utf-8", "strict")
        obj = json.loads(raw, object_pairs_hook=_no_duplicates,
                         parse_constant=_reject_constant)
        if type(obj) is not dict:
            raise ManifestError("JSON object required")
        template = _template(obj.get("name"), obj.get("revision"))
        # Canonical serialization compares JSON *types*, not just Python equality:
        # e.g. True == 1 and 3.0 == 3, but neither is permitted by this schema.
        if _canonical(obj) != _canonical(template):
            raise ManifestError("unsupported manifest fields, source or grammar")
        return obj
    except ManifestError:
        raise
    except (ValueError, RecursionError, OverflowError) as exc:
        raise ManifestError("malformed UTF-8/JSON manifest") from exc


def _digest(obj: dict) -> str:
    return hashlib.sha256(_canonical(obj).encode("ascii")).hexdigest()


def manifest_sha256(raw: str | bytes) -> str:
    """For trusted fixture authoring; a digest alone is not a signature."""
    return _digest(_load(raw))


def parse_manifest(raw: str | bytes, *, expected_name: str,
                   expected_revision: str, expected_sha256: str) -> Knowledge:
    """Return only public domain facts if identity, revision and canonical pin match."""
    _check_id(expected_name)
    _check_id(expected_revision)
    if type(expected_sha256) is not str or not re.fullmatch(r"[a-f0-9]{64}", expected_sha256):
        raise ManifestError("canonical SHA-256 pin required")
    obj = _load(raw)
    if (obj["name"], obj["revision"]) != (expected_name, expected_revision):
        raise ManifestError("name or revision mismatch")
    digest = _digest(obj)
    if not hmac.compare_digest(digest, expected_sha256):
        raise ManifestError("source digest mismatch")
    return Knowledge(obj["name"], obj["revision"], 3, 17, SCALES, FORM, digest)
