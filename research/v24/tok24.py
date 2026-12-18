"""Lossless compact storage for the canonical Qwen2.5 tokenizer.json.

No external vocabulary, dictionary or tokenizer library is needed by the codec.
"""
import hashlib
import json
import lzma
import struct

_MAGIC = b"VTOK24\x01\x00"
_HEADER = struct.Struct("<8sII32s")  # magic, number of merges, metadata length, JSON SHA
_BASE = 256
_MAX_MERGES = 250_000
_MAX_METADATA = 128 * 1024
_MAX_TOKEN = 1024
_MAX_CHARS = 4_000_000


def _render(obj):
    return json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False).encode("utf-8")


def encode_blob(raw: bytes) -> bytes:
    """Encode only BPE models whose exact bytes are reconstructible by this format."""
    obj = json.loads(raw.decode("utf-8"))
    model = obj["model"]
    vocab, merges = model["vocab"], model["merges"]
    n = len(merges)
    if (model["type"] != "BPE" or len(vocab) != _BASE+n or n > _MAX_MERGES
            or any(type(v) is not int or v != i for i,v in enumerate(vocab.values()))
            or max(map(len, vocab)) > _MAX_TOKEN or sum(map(len, vocab)) > _MAX_CHARS
            or _render(obj) != raw):
        raise ValueError("unsupported vocabulary size, ordering or JSON representation")

    # The rank of a merge is also the ID of its concatenation minus 256.
    # Split the two operands into byte planes. A high byte of 255 escapes
    # to two extra planes for the uncommon large references.
    high, low, ext0, ext1 = bytearray(), bytearray(), bytearray(), bytearray()
    for side in (0, 1):
        for rank, merge in enumerate(merges, _BASE):
            a, b = merge.split(" ")
            idx = vocab[(a,b)[side]]
            if idx >= rank or vocab.get(a+b) != rank:
                raise ValueError("merge is not a backward reference in vocabulary order")
            hi = idx >> 8
            high.append(min(hi,255))
            low.append(idx & 255)
            if hi >= 255:
                ext0.append((hi-255) & 255)
                ext1.append((hi-255) >> 8)

    model["vocab"] = dict(list(vocab.items())[:_BASE])
    model["merges"] = []
    meta = json.dumps(obj, ensure_ascii=False, separators=(",",":")).encode()
    if len(meta) > _MAX_METADATA:
        raise ValueError("metadata too large")
    header = _HEADER.pack(_MAGIC, n, len(meta), hashlib.sha256(raw).digest())
    stream = lzma.compress(meta+high+low+ext0+ext1,
                           filters=[dict(id=lzma.FILTER_LZMA2, preset=6, pb=0, lc=0)])
    body = header+stream
    return body + hashlib.sha256(body).digest()


def decode_blob(blob: bytes) -> bytes:
    """Return original UTF-8 bytes. Reject corrupt, truncated or extended data."""
    if len(blob) < _HEADER.size+32 or hashlib.sha256(blob[:-32]).digest() != blob[-32:]:
        raise ValueError("VTOK checksum mismatch")
    magic, n, size, digest = _HEADER.unpack_from(blob)
    if magic != _MAGIC or n > _MAX_MERGES or size > _MAX_METADATA:
        raise ValueError("bad VTOK header")
    unpacker = lzma.LZMADecompressor(format=lzma.FORMAT_XZ, memlimit=32*1024*1024)
    try:
        data = unpacker.decompress(blob[_HEADER.size:-32], max_length=size+8*n+1)
    except lzma.LZMAError as error:
        raise ValueError("invalid VTOK stream") from error
    if not unpacker.eof or unpacker.unused_data or len(data) < size+4*n:
        raise ValueError("invalid VTOK stream length")
    obj = json.loads(data[:size].decode("utf-8"))
    model = obj["model"]
    vocab, merges = model["vocab"], model["merges"]
    if (model["type"] != "BPE" or list(vocab.values()) != list(range(_BASE))
            or merges != []):
        raise ValueError("invalid VTOK base vocabulary")

    high = data[size:size+2*n]
    low = data[size+2*n:size+4*n]
    extra = size+4*n
    escapes = high.count(255)
    if len(data) != extra+2*escapes:
        raise ValueError("invalid VTOK extension length")
    ids = []
    for hi, lo in zip(high,low):
        if hi == 255:
            hi += data[extra] + (data[extra+escapes] << 8)
            extra += 1
        ids.append((hi << 8) | lo)

    tokens = list(vocab)
    total = sum(map(len,tokens))
    for rank, (i,j) in enumerate(zip(ids,ids[n:]), _BASE):
        if i >= rank or j >= rank:
            raise ValueError("invalid VTOK reference")
        a, b = tokens[i], tokens[j]
        token = a+b
        total += len(token)
        if len(token) > _MAX_TOKEN or total > _MAX_CHARS or token in vocab:
            raise ValueError("invalid VTOK token")
        merges.append(a+" "+b)
        tokens.append(token)
        vocab[token] = rank
    raw = _render(obj)
    if hashlib.sha256(raw).digest() != digest:
        raise ValueError("restored tokenizer checksum mismatch")
    return raw
