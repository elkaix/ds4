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
from glm53_quantize import QTYPE_Q8_0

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


def write_safetensors(path, tensors):
    """tensors: name -> (dtype, shape, raw bytes)."""
    header, blob = {}, b""
    for name, (dtype, shape, data) in tensors.items():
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
        self.q = edit.NativeQuantizer(str(LIB))
        self.other = self.q.encode(rng.standard_normal((ROWS, COLS)).astype(np.float32), QTYPE_Q8_0)
        self.gguf, self.weights, self.backup = root / "m.gguf", root / "w.safetensors", root / "m.bak"
        stock = self.q.encode(rng.standard_normal((ROWS, COLS)).astype(np.float32), QTYPE_Q8_0)
        write_gguf(self.gguf, [("blk.3.attn_output_b.weight", stock, COLS, ROWS),
                               ("blk.3.attn_q_a.weight", self.other, COLS, ROWS)])
        sign = rng.integers(0, 2, size=(ROWS, COLS), dtype=np.uint8) << 7
        self.codes = rng.integers(0, 0x7E, size=(ROWS, COLS), dtype=np.uint8) | sign
        self.scales = rng.integers(120, 124, size=(ROWS // 32, COLS // 32), dtype=np.uint8)
        write_safetensors(self.weights, {
            "layers.3.attn.wo_b.weight": ("F8_E4M3", [ROWS, COLS], self.codes.tobytes()),
            "layers.3.attn.wo_b.scale": ("F8_E8M0", [ROWS // 32, COLS // 32], self.scales.tobytes())})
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

    def test_weights_replace_with_converter_decoding_and_revert(self):
        block_scales = np.ldexp(1.0, self.scales.astype(int) - 127)
        expected = self.q.fp8_lut[self.codes] * np.repeat(np.repeat(block_scales, 32, 0), 32, 1)
        self.run_tool("--weights", str(self.weights))
        self.assertEqual(self.tensor("blk.3.attn_output_b.weight"),
                         self.q.encode(expected.astype(np.float32), QTYPE_Q8_0))
        self.assertEqual(self.tensor("blk.3.attn_q_a.weight"), self.other)
        with self.assertRaises(SystemExit):
            self.run_tool("--weights", str(self.weights))
        self.run_tool("--revert")
        self.assertEqual(self.gguf.read_bytes(), self.pristine)

    def test_dry_run_writes_nothing(self):
        self.run_tool("--weights", str(self.weights), "--dry-run")
        self.assertEqual(self.gguf.read_bytes(), self.pristine)
        self.assertFalse(self.backup.exists())

    def test_refuses_non_q8_0_target(self):
        raw = bytearray(self.pristine)
        directory_type = raw.find(b"blk.3.attn_output_b.weight") + len("blk.3.attn_output_b.weight") + 4 + 16
        raw[directory_type:directory_type + 4] = struct.pack("<I", 1)
        self.gguf.write_bytes(bytes(raw))
        with self.assertRaises(SystemExit):
            self.run_tool("--weights", str(self.weights), "--dry-run")


if __name__ == "__main__":
    unittest.main()
