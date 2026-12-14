#!/usr/bin/env python3
"""Apply a published V4.1 fine-tune of a few matrices to a DwarfStar GGUF in place.

Two sources are supported, for attn.wo_b and ffn.shared_experts.w2:
  --edit: a residual-subspace edit W' = W - s * B @ B.T @ W, the form released
          with OpenUncensored/DeepSeek-V4.1-Flash-1214-Uncensored as
          edit.safetensors (basis.layer{L} F32 [5120, k], strength.layer{L}.{site}).
  --weights: replacement checkpoint tensors (FP8 E4M3 with E8M0 scales, as
          fetched by hf_fetch_tensors.py), decoded exactly as
          deepseek41_quantize.py decodes them.
Targets must be Q8_0, as in the q2, q4 and mxfp4 recipes. Every original
tensor is saved to a backup file before the GGUF changes, so --revert restores
the downloaded bytes exactly.
"""
import argparse
import hashlib
import json
import os
import re
import struct
import sys
from pathlib import Path

import numpy as np

from deepseek41_quantize import NativeQuantizer
from glm53_quantize import (QTYPE_Q8_0, align, read_exact, read_gguf_string, read_u32, read_u64,
                            skip_gguf_value)

BACKUP_MAGIC = b"DS4EDIT1"
Q8_0_BLOCK = np.dtype([("d", "<f2"), ("q", "i1", (32,))])
SITES = {
    "attn.wo_b": "blk.{layer}.attn_output_b.weight",
    "ffn.shared_experts.w2": "blk.{layer}.ffn_down_shexp.weight",
}


def fail(message):
    raise ValueError(message)


class SafetensorsFile:
    """The source-DB interface NativeQuantizer.to_f32 reads: info() and read()."""

    def __init__(self, path):
        self.data = Path(path).read_bytes()
        size = struct.unpack("<Q", self.data[:8])[0]
        self.tensors = json.loads(self.data[8:8 + size])
        self.tensors.pop("__metadata__", None)
        self.start = 8 + size

    def info(self, name):
        return self.tensors[name]

    def read(self, name):
        start, end = self.tensors[name]["data_offsets"]
        return self.data[self.start + start:self.start + end]

    def f32(self, name):
        if self.tensors[name]["dtype"] != "F32":
            fail(f"{name}: expected F32, found {self.tensors[name]['dtype']}")
        return np.frombuffer(self.read(name), dtype="<f4").reshape(self.tensors[name]["shape"])


def load_edit(path):
    """Return [(GGUF name, transform(weight) -> new weight, basis or None)]."""
    source = SafetensorsFile(path)
    edits = []
    for name in sorted(source.tensors):
        match = re.fullmatch(r"strength\.layer(\d+)\.(.+)", name)
        if not match:
            if not re.fullmatch(r"basis\.layer\d+", name):
                fail(f"unexpected edit tensor {name}")
            continue
        layer, site = int(match.group(1)), match.group(2)
        if site not in SITES:
            fail(f"{name}: unsupported edit site {site}")
        value = source.f32(name)
        if f"basis.layer{layer}" not in source.tensors or value.size != 1:
            fail(f"{name}: missing basis.layer{layer} or malformed strength")
        basis, strength = source.f32(f"basis.layer{layer}"), np.float32(value.reshape(-1)[0])
        if basis.ndim != 2:
            fail(f"basis.layer{layer}: expected a matrix")
        edits.append((SITES[site].format(layer=layer),
                      lambda w, b=basis, s=strength: w - s * (b @ (b.T @ w)), basis))
    if not edits:
        fail("edit file holds no strengths")
    return edits


def load_weights(path, quantizer):
    source = SafetensorsFile(path)
    edits = []
    for name in sorted(source.tensors):
        if name.endswith(".scale"):
            continue
        match = re.fullmatch(r"layers\.(\d+)\.(attn\.wo_b|ffn\.shared_experts\.w2)\.weight", name)
        if not match:
            fail(f"unsupported replacement tensor {name}")
        values = quantizer.to_f32(source, name)
        edits.append((SITES[match.group(2)].format(layer=int(match.group(1))),
                      lambda w, v=values, n=name: v if v.shape == w.shape else fail(f"{n}: shape {v.shape}, GGUF {w.shape}"),
                      None))
    if not edits:
        fail("weights file holds no supported tensors")
    return edits


def read_directory(path):
    """Return {name: (ggml dims, type, absolute offset)} from a GGUF v3 header."""
    tensors, alignment = {}, 32
    with open(path, "rb") as fp:
        if read_exact(fp, 4, "magic") != b"GGUF" or read_u32(fp, "version") != 3:
            fail(f"{path}: expected GGUF v3")
        count, kv_count = read_u64(fp, "tensor count"), read_u64(fp, "metadata count")
        for _ in range(kv_count):
            key, kind = read_gguf_string(fp, "metadata key"), read_u32(fp, "metadata type")
            if key == "general.alignment" and kind == 4:
                alignment = read_u32(fp, key)
            else:
                skip_gguf_value(fp, kind)
        entries = []
        for _ in range(count):
            name = read_gguf_string(fp, "tensor name")
            dims = tuple(read_u64(fp, "dimension") for _ in range(read_u32(fp, "rank")))
            entries.append((name, dims, read_u32(fp, "type"), read_u64(fp, "offset")))
        start = align(fp.tell(), alignment)
    for name, dims, kind, offset in entries:
        tensors[name] = (dims, kind, start + offset)
    return tensors


def q8_0_decode(raw, rows, cols):
    blocks = np.frombuffer(raw, dtype=Q8_0_BLOCK)
    values = blocks["q"].astype(np.float32) * blocks["d"].astype(np.float32)[:, None]
    return values.reshape(rows, cols)


def plan_edits(gguf, edits, quantizer):
    directory = read_directory(gguf)
    results = []
    with open(gguf, "rb") as fp:
        for name, transform, basis in edits:
            if name not in directory:
                fail(f"{gguf}: missing {name}")
            dims, kind, offset = directory[name]
            if kind != QTYPE_Q8_0 or len(dims) != 2 or dims[0] % 32:
                fail(f"{name}: expected a 2-D Q8_0 tensor, found type {kind} {dims}")
            cols, rows = dims
            if basis is not None and rows != basis.shape[0]:
                fail(f"{name}: {rows} output rows, basis has {basis.shape[0]}")
            nbytes = rows * cols // 32 * Q8_0_BLOCK.itemsize
            fp.seek(offset)
            original = read_exact(fp, nbytes, name)
            weight = q8_0_decode(original, rows, cols)
            edited = transform(weight)
            encoded = quantizer.encode(edited, QTYPE_Q8_0)
            stored = q8_0_decode(encoded, rows, cols)
            result = {"name": name, "offset": offset, "nbytes": nbytes, "original": original,
                      "edited": encoded,
                      "rel_change": float(np.linalg.norm(stored - weight) / np.linalg.norm(weight))}
            if basis is not None:
                before = np.linalg.norm(basis.T @ weight)
                result["proj_ratio"] = float(np.linalg.norm(basis.T @ stored) / before) if before else 0.0
            results.append(result)
    return results


def write_backup(path, gguf, results):
    header = {"gguf": str(Path(gguf).resolve()), "gguf_size": os.path.getsize(gguf), "entries": [
        {k: r[k] for k in ("name", "offset", "nbytes")} |
        {"sha_original": hashlib.sha256(r["original"]).hexdigest(),
         "sha_edited": hashlib.sha256(r["edited"]).hexdigest()} for r in results]}
    blob = json.dumps(header).encode()
    with open(path, "xb") as fp:
        fp.write(BACKUP_MAGIC + struct.pack("<Q", len(blob)) + blob)
        for r in results:
            fp.write(r["original"])
        fp.flush()
        os.fsync(fp.fileno())


def pwrite_all(fd, data, offset):
    view = memoryview(data)
    while view:
        written = os.pwrite(fd, view, offset)
        view, offset = view[written:], offset + written


def apply(args):
    quantizer = NativeQuantizer(args.quants_library)
    edits = load_edit(args.edit) if args.edit else load_weights(args.weights, quantizer)
    results = plan_edits(args.gguf, edits, quantizer)
    for r in results:
        ratio = f" proj_ratio={r['proj_ratio']:.3f}" if "proj_ratio" in r else ""
        print(f"{r['name']}: rel_change={r['rel_change']:.4f}{ratio}", flush=True)
    if args.dry_run:
        print(f"dry run: {len(results)} tensors planned, nothing written")
        return
    if os.path.exists(args.backup):
        fail(f"{args.backup} exists: the GGUF may already be edited; revert it first")
    write_backup(args.backup, args.gguf, results)
    fd = os.open(args.gguf, os.O_WRONLY)
    try:
        for r in results:
            pwrite_all(fd, r["edited"], r["offset"])
        os.fsync(fd)
    finally:
        os.close(fd)
    print(f"edited {len(results)} tensors; originals saved to {args.backup}")


def revert(args):
    with open(args.backup, "rb") as fp:
        if read_exact(fp, 8, "backup magic") != BACKUP_MAGIC:
            fail(f"{args.backup}: not an edit backup")
        header = json.loads(read_exact(fp, read_u64(fp, "header size"), "backup header"))
        originals = [read_exact(fp, e["nbytes"], e["name"]) for e in header["entries"]]
    if os.path.getsize(args.gguf) != header["gguf_size"]:
        fail(f"{args.gguf}: size differs from the backed-up GGUF")
    fd = os.open(args.gguf, os.O_RDWR)
    try:
        for entry, original in zip(header["entries"], originals):
            current = hashlib.sha256(os.pread(fd, entry["nbytes"], entry["offset"])).hexdigest()
            # An interrupted apply leaves some tensors still original.
            if current not in (entry["sha_edited"], entry["sha_original"]):
                fail(f"{entry['name']}: current bytes are not the recorded edit")
        for entry, original in zip(header["entries"], originals):
            pwrite_all(fd, original, entry["offset"])
        os.fsync(fd)
    finally:
        os.close(fd)
    print(f"restored {len(originals)} tensors from {args.backup}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gguf", required=True)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--edit", help="edit.safetensors with basis.layer* and strength.layer*")
    source.add_argument("--weights", help="replacement FP8 tensors from hf_fetch_tensors.py")
    parser.add_argument("--backup", required=True, help="original tensor bytes, written before editing")
    parser.add_argument("--revert", action="store_true", help="restore the GGUF from --backup")
    parser.add_argument("--dry-run", action="store_true")
    suffix = "dylib" if sys.platform == "darwin" else "so"
    parser.add_argument("--quants-library", default=str(Path(__file__).with_name(f"libds4quants.{suffix}")))
    args = parser.parse_args(argv)
    if args.revert == bool(args.edit or args.weights):
        parser.error("give exactly one of --edit, --weights or --revert")
    try:
        revert(args) if args.revert else apply(args)
    except (OSError, ValueError) as error:
        sys.exit(f"deepseek41-apply-edit: {error}")


if __name__ == "__main__":
    main()
