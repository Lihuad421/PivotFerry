"""Reconstruct the evaluated EMA checkpoint from inspectable FP32 layers, offline."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import struct
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "models" / "flow"
SHA256 = "3879e05988da934950b3b38bf6f0e1d29d9b38767b7d1ffca7f1ff9d852a173d"


def read(folder: Path, name: str):
    if not re.fullmatch(r"[a-z0-9]+(?:\.[a-z0-9]+)*", name):
        raise ValueError("invalid layer name")
    path = folder / f"{name}.json"
    if path.is_symlink() or path.stat().st_size > 1_000_000:
        raise ValueError(f"unexpected layer file {name}")
    return json.loads(path.read_bytes())


def pack(rows: list, shape: list[int]) -> bytes:
    if len(shape) == 1:
        rows = [rows]
        shape = [1, *shape]
    if len(shape) != 2 or len(rows) != shape[0]:
        raise ValueError("unexpected matrix rank or row count")
    result = bytearray()
    for row in rows:
        if len(row) != shape[1] or any(
            type(v) not in (int, float) or not math.isfinite(v) for v in row
        ):
            raise ValueError("expected a finite, rectangular matrix")
        result.extend(struct.pack(f"<{len(row)}f", *row))
    return bytes(result)


def restore(folder: Path = ROOT / "layers") -> bytes:
    header = read(folder, "header")
    small = read(folder, "small")
    tensors = bytearray()
    for name, spec in header.items():
        if name == "__metadata__":
            continue
        if spec["dtype"] != "F32" or spec["data_offsets"][0] != len(tensors):
            raise ValueError(f"unexpected dtype or offset for {name}")
        if name in small:
            values = small.pop(name)
        elif name.endswith(".modulate.weight"):
            # The two halves follow Residual.forward's shift, gate = ...chunk(2).
            values = read(folder, name + ".shift") + read(folder, name + ".gate")
        else:
            values = read(folder, name)
        tensors.extend(pack(values, spec["shape"]))
        if len(tensors) != spec["data_offsets"][1] or len(tensors) > 4_000_000:
            raise ValueError(f"unexpected size for {name}")
    # Preserve the evaluated artifact's header order and 8-byte alignment.
    meta = json.dumps(header, separators=(",", ":")).encode("ascii")
    meta += b" " * (-len(meta) % 8)
    data = struct.pack("<Q", len(meta)) + meta + tensors
    if small or hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError("policy does not match the evaluated checkpoint")
    return data


def publish(data: bytes, target: Path) -> None:
    """Atomically install, accepting an identical file and protecting local training runs."""
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as handle:
        tmp = Path(handle.name)
    try:
        tmp.write_bytes(data)
        try:
            os.link(tmp, target)
        except FileExistsError:
            if target.stat().st_size != len(data) or target.read_bytes() != data:
                raise FileExistsError(f"refusing to replace a different file at {target}") from None
    finally:
        tmp.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "policy-020000.safetensors")
    parser.add_argument("--check", action="store_true", help="verify in memory without writing")
    args = parser.parse_args()
    data = restore()
    if not args.check:
        publish(data, args.out)
    print(f"{SHA256}  {'verified in memory' if args.check else args.out}")


if __name__ == "__main__":
    main()
