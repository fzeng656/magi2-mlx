#!/usr/bin/env python3
"""Persist an official TurboVAED CPU decode smoke for Phase 4J."""
from __future__ import annotations
import json, resource, time, traceback
from pathlib import Path
import numpy as np

def main():
    root = Path(__file__).resolve().parents[1]
    out = root / "results/phase4j/vae_smoke.json"; out.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    try:
        import torch
        from inference.model.turbo_vaed import get_turbo_vaed
        config = root / "weights/MAGI-2-preview/turbo_vae/TurboV3-Wan22-TinyShallow_7_7.json"
        checkpoint = root / "weights/MAGI-2-preview/turbo_vae/checkpoint.ckpt"
        load_start = time.perf_counter()
        # The official constructor only uses CUDA for its fixed mean/std
        # constants.  Redirect that construction on Apple CPU; decode remains
        # the official eager TurboVAED implementation.
        tensor = torch.tensor
        def cpu_tensor(*a, **kw):
            if kw.get("device") == "cuda": kw["device"] = "cpu"
            return tensor(*a, **kw)
        torch.tensor = cpu_tensor
        try:
            vae = get_turbo_vaed(str(config), str(checkpoint), torch.device("cpu"), weight_dtype=torch.float32).eval()
        finally:
            torch.tensor = tensor
        load_seconds = time.perf_counter()-load_start
        # t=1 is the shortest nonempty latent sequence accepted by the official decoder.
        latent = torch.randn((1, 48, 1, 16, 28), dtype=torch.float32)
        decode_start = time.perf_counter()
        with torch.inference_mode(): output = vae.decode(latent).float()
        decode_seconds = time.perf_counter()-decode_start
        finite = bool(torch.isfinite(output).all().item())
        payload = {"status":"PASS" if finite else "FAIL", "official_source":"inference/model/turbo_vaed.py:get_turbo_vaed;TurboVAED.decode", "checkpoint":str(checkpoint), "input":{"shape":list(latent.shape),"dtype":str(latent.dtype),"device":str(latent.device)}, "output":{"shape":list(output.shape),"dtype":str(output.dtype),"device":str(output.device),"finite":finite}, "load_seconds":load_seconds,"decode_seconds":decode_seconds,"wall_seconds":time.perf_counter()-started,"rss_bytes":int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)}
        out.write_text(json.dumps(payload,indent=2,sort_keys=True)+"\n")
        print(json.dumps(payload))
    except Exception as e:
        out.write_text(json.dumps({"status":"FAIL","error":str(e),"traceback":traceback.format_exc()},indent=2)+"\n"); raise
if __name__ == "__main__": main()
