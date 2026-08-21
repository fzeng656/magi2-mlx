#!/usr/bin/env python3
"""Build Phase4O layer banks solely from the verified converted store."""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
from magi2_mlx.phase4o import build_layer_banks

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--converted", default="results/phase4h/converted")
    parser.add_argument("--out", default="results/phase4o/layer_banks")
    args = parser.parse_args()
    manifest = build_layer_banks(ROOT / args.converted, ROOT / args.out)
    print(json.dumps({"status":"PASS", "format":manifest["format"], "layers":len(manifest["layers"]), "out":str(ROOT / args.out)}))
if __name__ == "__main__": main()
