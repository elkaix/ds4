#!/usr/bin/env python3

import json
import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import deepseek41_apply_edit as edit
from glm53_quantize import QTYPE_Q8_0, Quantizer

LIB = Path(edit.__file__).with_name("libds4quants.dylib" if sys.platform == "darwin" else "libds4quants.so")
ROWS, COLS = 64, 96


def gguf_string(text):
    data = text.encode()
    return struct.pack("<Q", len(data)) + data


def write_gguf(path, tensors):
    """tensors: list of (name, raw Q8_0 bytes, cols, rows)."""
    header = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), 1)
    header += gguf_string("general.alignment") + struct.pack("<II", 4, 32)
    offset, payload = 0, b""
    for name, raw, cols, rows in tensors:
        header += gguf_string(name) + struct.pack("<IQQIQ", 2, cols, rows, QTYPE_Q8_0, offset)
        pad = (-len(raw)) % 32
        payload += raw + b"\0" * pad
        offset += len(raw) + pad
    header += b"\0" * ((-len(header)) % 32)
    Path(path).write_bytes(header + payload)


def write_edit(path, tensors):
    """tensors: name -> F32 array, or name -> (dtype, shape, raw bytes)."""
    header, blob = {"__metadata__": {"formula": "test"}}, b""
    for name, array in tensors.items():
        if isinstance(array, tuple):
            dtype, shape, data = array
        else:
            dtype, shape, data = "F32", list(array.shape), np.ascontiguousarray(array, dtype="<f4").tobytes()
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [len(blob), len(blob) + len(data)]}
        blob += data
    meta = json.dumps(header).encode()
    Path(path).write_bytes(struct.pack("<Q", len(meta)) + meta + blob)


@unittest.skipUnless(LIB.exists(), "build libds4quants first (make -C gguf-tools)")
class ApplyEditTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(41)
        self.dir = tempfile.TemporaryDirectory()
        root = Path(self.dir.name)
        q = Quantizer(str(LIB))
        self.weight = rng.standard_normal((ROWS, COLS)).astype(np.float32)
        self.other = q.encode(rng.standard_normal((ROWS, COLS)).astype(np.float32), QTYPE_Q8_0)
        self.basis = np.linalg.qr(rng.standard_normal((ROWS, 2)))[0].astype(np.float32)
        self.gguf, self.edit, self.backup = root / "m.gguf", root / "e.safetensors", root / "m.bak"
        write_gguf(self.gguf, [("blk.3.attn_output_b.weight", q.encode(self.weight, QTYPE_Q8_0), COLS, ROWS),
                               ("blk.3.attn_q_a.weight", self.other, COLS, ROWS)])
        write_edit(self.edit, {"basis.layer3": self.basis, "strength.layer3.attn.wo_b": np.array([0.75])})
        self.pristine = self.gguf.read_bytes()

    def tearDown(self):
        self.dir.cleanup()

    def run_tool(self, *extra):
        edit.main(["--gguf", str(self.gguf), "--backup", str(self.backup), "--quants-library", str(LIB), *extra])

    def tensor(self, name):
        dims, _, offset = edit.read_directory(self.gguf)[name]
        nbytes = dims[0] * dims[1] // 32 * edit.Q8_0_BLOCK.itemsize
        with open(self.gguf, "rb") as fp:
            fp.seek(offset)
            return fp.read(nbytes)

    def test_apply_matches_formula_and_revert_restores_bytes(self):
        before = edit.q8_0_decode(self.tensor("blk.3.attn_output_b.weight"), ROWS, COLS)
        self.run_tool("--edit", str(self.edit))
        after = edit.q8_0_decode(self.tensor("blk.3.attn_output_b.weight"), ROWS, COLS)
        expected = before - 0.75 * self.basis @ (self.basis.T @ before)
        self.assertLess(np.abs(after - expected).max(), np.abs(expected).max() / 100)
        ratio = np.linalg.norm(self.basis.T @ after) / np.linalg.norm(self.basis.T @ before)
        self.assertAlmostEqual(ratio, 0.25, delta=0.02)
        self.assertEqual(self.tensor("blk.3.attn_q_a.weight"), self.other)
        with self.assertRaises(SystemExit):
            self.run_tool("--edit", str(self.edit))
        self.run_tool("--revert")
        self.assertEqual(self.gguf.read_bytes(), self.pristine)

    def test_weights_replace_with_converter_decoding(self):
        rng = np.random.default_rng(7)
        codes = rng.integers(0, 0x7E, size=(ROWS, COLS), dtype=np.uint8) | (rng.integers(0, 2, size=(ROWS, COLS), dtype=np.uint8) << 7)
        scales = rng.integers(120, 124, size=(ROWS // 32, COLS // 32), dtype=np.uint8)
        weights = Path(self.dir.name) / "w.safetensors"
        write_edit(weights, {"layers.3.attn.wo_b.weight": ("F8_E4M3", [ROWS, COLS], codes.tobytes()),
                             "layers.3.attn.wo_b.scale": ("F8_E8M0", [ROWS // 32, COLS // 32], scales.tobytes())})
        q = edit.NativeQuantizer(str(LIB))
        expected = q.fp8_lut[codes] * np.repeat(np.repeat(np.ldexp(1.0, scales.astype(int) - 127), 32, 0), 32, 1)
        self.run_tool("--weights", str(weights))
        self.assertEqual(self.tensor("blk.3.attn_output_b.weight"), q.encode(expected.astype(np.float32), QTYPE_Q8_0))
        self.assertEqual(self.tensor("blk.3.attn_q_a.weight"), self.other)
        self.run_tool("--revert")
        self.assertEqual(self.gguf.read_bytes(), self.pristine)

    def test_dry_run_writes_nothing(self):
        self.run_tool("--edit", str(self.edit), "--dry-run")
        self.assertEqual(self.gguf.read_bytes(), self.pristine)
        self.assertFalse(self.backup.exists())

    def test_refuses_non_q8_0_target(self):
        raw = bytearray(self.pristine)
        directory_type = raw.find(b"blk.3.attn_output_b.weight") + len("blk.3.attn_output_b.weight") + 4 + 16
        raw[directory_type:directory_type + 4] = struct.pack("<I", 1)
        self.gguf.write_bytes(bytes(raw))
        with self.assertRaises(SystemExit):
            self.run_tool("--edit", str(self.edit), "--dry-run")


if __name__ == "__main__":
    unittest.main()
