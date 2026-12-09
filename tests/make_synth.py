"""Writes a synthetic model directory (two safetensors shards + index.json, all values random and invented) for the
release gate, and optionally a second directory in which one bit of one weight is flipped.

    python3 -B tests/make_synth.py DIR [--tampered DIR2]
"""
import argparse
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import mr_ref as L  # noqa: E402

SHARD_WITH_WEIGHT = "model-00002-of-00002.safetensors"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("directory")
    ap.add_argument("--tampered", help="also write a copy with one flipped bit in the weight q.weight")
    args = ap.parse_args(argv)
    os.makedirs(args.directory, exist_ok=True)
    L.make_synth_dir(args.directory)
    if args.tampered:
        os.makedirs(args.tampered, exist_ok=True)
        for name in os.listdir(args.directory):
            shutil.copyfile(os.path.join(args.directory, name), os.path.join(args.tampered, name))
        L.manipulate("weight_bitflip", os.path.join(args.directory, SHARD_WITH_WEIGHT),
                     os.path.join(args.tampered, SHARD_WITH_WEIGHT), {"weight": "q.weight"})
    return 0


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    sys.exit(main())
