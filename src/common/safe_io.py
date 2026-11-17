"""Write-local-then-publish for large files on the NFS mounts.

``publish(local, remote)`` copies a finished local file to the NAS, hashes both
(SHA-256), renames into place only if they match (retrying the copy), and writes
``<remote>.sha256``. ``fetch(remote, local)`` is the reverse for another machine.
"""
from __future__ import annotations

import hashlib
import os
import shutil
from pathlib import Path

from .config import load_config


def local_scratch() -> Path:
    """Local disk folder for big arrays; override per machine with $SCC_LOCAL_SCRATCH."""
    p = Path(os.environ.get("SCC_LOCAL_SCRATCH") or load_config()["project"]["compute"]["local_scratch"])
    p.mkdir(parents=True, exist_ok=True)
    return p


def sha256(path, chunk: int = 64 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while b := fh.read(chunk):
            h.update(b)
    return h.hexdigest()


def publish(local, remote, attempts: int = 3) -> str:
    local, remote = Path(local), Path(remote)
    remote.parent.mkdir(parents=True, exist_ok=True)
    ref = sha256(local)
    part = remote.with_name(remote.name + ".part")
    for _ in range(attempts):
        shutil.copyfile(local, part)
        os.sync() if hasattr(os, "sync") else None
        if sha256(part) == ref:
            os.replace(part, remote)
            Path(str(remote) + ".sha256").write_text(ref)
            return ref
        part.unlink(missing_ok=True)
    raise IOError(f"copy of {local} to {remote} failed the checksum {attempts} times")


def fetch(remote, local, attempts: int = 3) -> Path:
    remote, local = Path(remote), Path(local)
    ref_p = Path(str(remote) + ".sha256")
    ref = ref_p.read_text().strip() if ref_p.exists() else None
    if local.exists() and ref and sha256(local) == ref:
        return local
    local.parent.mkdir(parents=True, exist_ok=True)
    for _ in range(attempts):
        shutil.copyfile(remote, local)
        if ref is None or sha256(local) == ref:
            return local
    raise IOError(f"fetch of {remote} failed the checksum")
