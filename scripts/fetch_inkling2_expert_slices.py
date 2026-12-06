"""Range-read selected expert tensors of Inkling 2 Mini from the 19.5 GB checkpoint (Step 15b).

Reads the safetensors header (8-byte length + JSON) and then only the byte ranges of
the requested tensors; nothing else of the checkpoint is downloaded. Writes the tensors,
under their checkpoint names, to one local safetensors file plus a JSON record of the
byte ranges, bytes downloaded and a SHA-256 per tensor.

Usage: .venv-inkling/bin/python scripts/fetch_inkling2_expert_slices.py --layers 0
"""

import argparse
import hashlib
import json
from pathlib import Path
import struct
import sys
import urllib.request

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
from inspect_inkling2 import REPO_ID, REVISION, WEIGHT_FILE  # noqa: E402

SUFFIXES = ("w13_weight", "w13_weight_scale", "w13_weight_amax", "w13_weight_outer_scale_denominator",
            "w2_weight", "w2_weight_scale", "w2_weight_amax", "w2_weight_outer_scale_denominator")
DTYPES = {"U8": "uint8", "F8_E4M3": "float8_e4m3fn", "F32": "float32", "BF16": "bfloat16"}


def url(revision):
    return f"https://huggingface.co/{REPO_ID}/resolve/{revision}/{WEIGHT_FILE}"


def read_range(address, start, end, chunk=1 << 22):
    """Bytes [start, end) via one HTTP Range request; fails unless the server returns exactly that range."""
    request = urllib.request.Request(address, headers={"Range": f"bytes={start}-{end - 1}", "User-Agent": "fault-lora-range-reader"})
    with urllib.request.urlopen(request) as response:
        if response.status != 206:
            raise RuntimeError(f"Expected HTTP 206 Partial Content, got {response.status}")
        parts, size = [], 0
        while True:
            block = response.read(chunk)
            if not block:
                break
            parts.append(block)
            size += len(block)
    data = b"".join(parts)
    if len(data) != end - start:
        raise RuntimeError(f"Got {len(data)} bytes for a {end - start}-byte range")
    return data


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--layers", type=int, nargs="+", default=[0])
    parser.add_argument("--revision", default=REVISION)
    parser.add_argument("--out-dir", default="results/inkling2/checkpoint_slices")
    args = parser.parse_args(argv)
    import torch
    from safetensors.torch import save_file

    address = url(args.revision)
    length = struct.unpack("<Q", read_range(address, 0, 8))[0]
    header_bytes = read_range(address, 8, 8 + length)
    header = json.loads(header_bytes)
    base = 8 + length
    names = [f"model.llm.layers.{layer}.mlp.experts.{suffix}" for layer in args.layers for suffix in SUFFIXES]
    missing = [n for n in names if n not in header]
    if missing:
        raise KeyError(f"Not in the checkpoint (MXFP8 layers have no amax): {missing[:3]}")
    tensors, record = {}, {"repo": REPO_ID, "revision": args.revision, "file": WEIGHT_FILE, "header_bytes": 8 + length,
                           "header_sha256": hashlib.sha256(header_bytes).hexdigest(), "tensors": {}}
    downloaded = 8 + length
    for name in names:
        info = header[name]
        start, end = info["data_offsets"]
        data = read_range(address, base + start, base + end)
        downloaded += len(data)
        dtype = getattr(torch, DTYPES[info["dtype"]])
        tensors[name] = torch.frombuffer(bytearray(data), dtype=dtype).reshape(info["shape"]).clone()
        record["tensors"][name] = {"dtype": info["dtype"], "shape": info["shape"], "file_byte_range": [base + start, base + end],
                                   "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
        print(json.dumps({"event": "tensor_read", "name": name, "bytes": len(data)}), flush=True)
    record["bytes_downloaded"] = downloaded
    out = PROJECT_ROOT / args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    stem = "layers" + "-".join(f"{layer:02d}" for layer in args.layers) + "_experts"
    save_file(tensors, str(out / f"{stem}.safetensors"), metadata={"source": f"{REPO_ID}@{args.revision}/{WEIGHT_FILE}"})
    (out / f"{stem}.json").write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps({"event": "done", "bytes_downloaded": downloaded, "file": str((out / f"{stem}.safetensors").relative_to(PROJECT_ROOT))}))
    return record


if __name__ == "__main__":
    main()
