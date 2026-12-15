#!/usr/bin/env python3
"""Fetch selected tensors from a Hugging Face safetensors checkpoint with range requests.

Writes one local safetensors file holding the selected tensors' exact bytes,
so a fine-tune that changes a few matrices can be used without downloading
its shards. Set HF_TOKEN for gated repositories.
"""
import argparse
import concurrent.futures
import json
import os
import re
import struct
import sys
import urllib.request


def fetch(url, start=None, end=None):
    request = urllib.request.Request(url)
    if os.environ.get("HF_TOKEN"):
        request.add_header("Authorization", f"Bearer {os.environ['HF_TOKEN']}")
    if start is not None:
        request.add_header("Range", f"bytes={start}-{end - 1}")
    with urllib.request.urlopen(request, timeout=120) as response:
        data = response.read()
    if start is not None and len(data) != end - start:
        raise ValueError(f"{url}: asked for {end - start} bytes, got {len(data)}")
    return data


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True)
    parser.add_argument("--revision", default="main")
    parser.add_argument("--names", required=True, help="regular expression matched against whole tensor names")
    parser.add_argument("--out", required=True)
    parser.add_argument("--jobs", type=int, default=16, help="parallel range requests")
    args = parser.parse_args(argv)
    base = f"https://huggingface.co/{args.repo}/resolve/{args.revision}/"
    weight_map = json.loads(fetch(base + "model.safetensors.index.json"))["weight_map"]
    selected = sorted(name for name in weight_map if re.fullmatch(args.names, name))
    if not selected:
        sys.exit("hf-fetch-tensors: no tensor matches --names")
    shard_headers = {}
    for shard in sorted({weight_map[name] for name in selected}):
        size = struct.unpack("<Q", fetch(base + shard, 0, 8))[0]
        shard_headers[shard] = (8 + size, json.loads(fetch(base + shard, 8, 8 + size)))

    def fetch_tensor(name):
        data_start, shard_header = shard_headers[weight_map[name]]
        start, end = shard_header[name]["data_offsets"]
        return fetch(base + weight_map[name], data_start + start, data_start + end)

    header, offset = {"__metadata__": {"repo": args.repo, "revision": args.revision}}, 0
    with concurrent.futures.ThreadPoolExecutor(args.jobs) as pool:
        chunks = list(pool.map(fetch_tensor, selected))
    for name, chunk in zip(selected, chunks):
        info = shard_headers[weight_map[name]][1][name]
        header[name] = {"dtype": info["dtype"], "shape": info["shape"], "data_offsets": [offset, offset + len(chunk)]}
        offset += len(chunk)
        print(f"{name}: {info['dtype']} {info['shape']} from {weight_map[name]}", flush=True)
    blob = json.dumps(header).encode()
    blob += b" " * ((-len(blob)) % 8)
    tmp = args.out + ".part"
    with open(tmp, "wb") as fp:
        fp.write(struct.pack("<Q", len(blob)) + blob)
        for chunk in chunks:
            fp.write(chunk)
    os.replace(tmp, args.out)
    print(f"wrote {len(selected)} tensors, {offset} bytes, to {args.out}")


if __name__ == "__main__":
    main()
