"""Historical algorithm excerpt; private artifact loaders and launchers excluded."""
import hashlib, json, math, time
from pathlib import Path
import numpy as np

V=151936


T=128


K=32


BYTE_BUDGET=3_087_428_608


def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def read(path):return json.loads(Path(path).read_bytes())


def write(path,obj):
    path=Path(path)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    tmp.replace(path)
