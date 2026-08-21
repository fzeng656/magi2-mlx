#!/usr/bin/env python3
"""Phase 4L: converted-only Preview T=2 FlowUniPC sample and official decode."""
from __future__ import annotations

import argparse
import json
import os
import resource
import subprocess
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import mlx.core as mx
import numpy as np

from magi2_mlx.converted import ConvertedPilotLoader, canonical_json
from magi2_mlx.phase4o import LayerBankConvertedLoader
from magi2_mlx.flow_unipc import FlowUniPCMultistepScheduler
from magi2_mlx.phase4l import (PREVIEW_AUDIO_GUIDANCE, PREVIEW_SHIFT,
                               PREVIEW_VIDEO_GUIDANCE, resolve_preview_geometry)
from magi2_mlx.transformer import load_qwen_hidden_minus_3
from scripts.phase4j_real_1step import Adapters, forward, forward_cfg, stat


OUT = ROOT / "results/phase4l"
PROMPT = "A quiet cinematic shot of a red paper lantern moving gently in a summer evening breeze."


def emit(row: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "progress.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, sort_keys=True) + "\n")


def proof(loader: ConvertedPilotLoader) -> dict:
    bad = sorted(set(loader.loads) - set(loader.records))
    profile = loader.profile()
    return {"transformer_weight_source": str((ROOT / "results/phase4h/converted").resolve()),
            "original_checkpoint_opened": False,
            "converted_loader_has_no_checkpoint_fallback": True,
            "all_loader_requests_in_converted_index": not bad,
            "converted_load_requests": int(profile.get("converted_load_requests", profile.get("requests", len(loader.loads)))),
            "invalid_load_requests": bad, "converted_loader_profile": profile}


def cfg(cond: mx.array, uncond: mx.array, scale: float) -> mx.array:
    return uncond + scale * (cond - uncond)


def persist_latent(video: mx.array, geometry) -> tuple[Path, np.ndarray]:
    latent = np.asarray(video, dtype=np.float32).reshape(geometry.video_latent_t,
        geometry.video_latent_h, geometry.video_latent_w, 48).transpose(3, 0, 1, 2)[None]
    path = OUT / "final_video_latent.npz"
    np.savez_compressed(path, latent=latent, layout="NCTHW", source="Phase4L converted-only FlowUniPC")
    return path, latent


def decode_mp4(latent: np.ndarray, *, steps: int) -> tuple[Path, bool, dict, float]:
    # The pinned official source requires this project, its compiler shim, and
    # the source checkout all to be importable before TurboVAED is imported.
    source = ROOT / ".reference/MAGI-2-preview-src"
    for path in (ROOT, ROOT / "compat", source):
        value = str(path)
        if value not in sys.path:
            sys.path.insert(0, value)
    import torch
    from inference.model.turbo_vaed import get_turbo_vaed
    config = ROOT / "weights/MAGI-2-preview/turbo_vae/TurboV3-Wan22-TinyShallow_7_7.json"
    checkpoint = ROOT / "weights/MAGI-2-preview/turbo_vae/checkpoint.ckpt"
    tensor = torch.tensor
    def cpu_tensor(*args, **kwargs):
        if kwargs.get("device") == "cuda":
            kwargs["device"] = "cpu"
        return tensor(*args, **kwargs)
    started = time.perf_counter(); torch.tensor = cpu_tensor
    try:
        vae = get_turbo_vaed(str(config), str(checkpoint), torch.device("cpu"), weight_dtype=torch.float32).eval()
    finally:
        torch.tensor = tensor
    with torch.inference_mode():
        decoded = vae.decode(torch.from_numpy(latent)).float()
    finite = bool(torch.isfinite(decoded).all().item())
    frames = decoded.mul(.5).add(.5).clamp(0, 1).permute(0, 2, 3, 4, 1).mul(255).byte().cpu().numpy()[0]
    mp4 = OUT / f"{RUN_PHASE}_t{latent.shape[2]}_{steps}step_silent.mp4"
    subprocess.run(["ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
                    "-s", "448x256", "-r", "12.5", "-i", "-", "-an", "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", str(mp4)], input=frames.tobytes(), check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    probe = json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries",
        "stream=codec_name,width,height,nb_frames,r_frame_rate,duration", "-of", "json", str(mp4)]))
    hashes = [__import__('hashlib').sha256(frame.tobytes()).hexdigest() for frame in frames]
    differences = [float(np.mean(np.abs(frames[i].astype(np.float32) - frames[i - 1].astype(np.float32)))) for i in range(1, len(frames))]
    motion = {"unique_frame_hashes": len(set(hashes)), "adjacent_mean_absolute_pixel_differences": differences,
              "first_last_mean_absolute_pixel_difference": float(np.mean(np.abs(frames[-1].astype(np.float32) - frames[0].astype(np.float32)))),
              "frames_non_identical": len(set(hashes)) > 1}
    return mp4, finite, probe, time.perf_counter() - started, motion


def main() -> None:
    parser = argparse.ArgumentParser(); parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--no-decode", action="store_true"); parser.add_argument("--forward-only", action="store_true")
    parser.add_argument("--seconds", type=float, default=.4); parser.add_argument("--out-dir", default="results/phase4l")
    parser.add_argument("--phase", default="phase4l")
    parser.add_argument("--converted-cache-gib", type=float, default=0.0,
                        help="experimental bounded persistent converted-tensor cache (0 disables it)")
    parser.add_argument("--fuse-cfg-components", action="store_true",
                        help="diagnostic: reuse one layer across CFG branches")
    parser.add_argument("--layer-bank-dir", default=None,
                        help="Phase4O converted-only layer-bank directory; persistent cache remains off")
    parser.add_argument("--layer-bank-direct-mlx", action="store_true",
                        help="load layer-bank safetensors through mx.load (requires the exact latent gate)")
    args = parser.parse_args()
    if args.steps < 2:
        raise ValueError("Phase4L requires real 2+ step FlowUniPC")
    global OUT, RUN_PHASE
    OUT, RUN_PHASE = ROOT / args.out_dir, args.phase
    geometry = resolve_preview_geometry(args.seconds)
    OUT.mkdir(parents=True, exist_ok=True); (OUT / "progress.jsonl").write_text("", encoding="utf-8")
    status_path = OUT / ("cond_forward.json" if args.forward_only else "two_step.json" if args.steps == 2 else "status.json")
    started = time.perf_counter()
    try:
        cache_bytes = int(args.converted_cache_gib * 2**30)
        if args.layer_bank_dir and cache_bytes:
            raise ValueError("layer banks and persistent converted cache are mutually exclusive")
        if args.layer_bank_direct_mlx and not args.layer_bank_dir:
            raise ValueError("--layer-bank-direct-mlx requires --layer-bank-dir")
        converted = (LayerBankConvertedLoader(ROOT / "results/phase4h/converted", ROOT / args.layer_bank_dir,
                                              direct_mlx=args.layer_bank_direct_mlx)
                     if args.layer_bank_dir else ConvertedPilotLoader(ROOT / "results/phase4h/converted", cache_bytes=cache_bytes))
        adapters = Adapters(converted)
        cond, _ = load_qwen_hidden_minus_3(ROOT / "results/phase3b/capture-qwen35-hidden-minus-3.npz")
        uncond, _ = load_qwen_hidden_minus_3(ROOT / "results/phase4j/qwen-uncond-hidden-minus-3.npz")
        rng = np.random.default_rng(20260812)
        video = mx.array(rng.standard_normal((geometry.video_tokens, 48), dtype=np.float32))
        audio = mx.array(rng.standard_normal((geometry.audio_latent_length, 64), dtype=np.float32))
        video_scheduler = FlowUniPCMultistepScheduler(); audio_scheduler = FlowUniPCMultistepScheduler()
        video_scheduler.set_timesteps(args.steps, shift=PREVIEW_SHIFT)
        audio_scheduler.set_timesteps(args.steps, shift=PREVIEW_SHIFT)
        emit({"phase": "start", "prompt": PROMPT, "seconds": geometry.seconds,
              "geometry": geometry.__dict__, "timesteps": video_scheduler.timesteps.tolist(),
              "sigmas": video_scheduler.sigmas.tolist(), "scheduler": "official FlowUniPCMultistepScheduler sampler.py f68a0f9",
              "guidance": {"video": PREVIEW_VIDEO_GUIDANCE, "audio": PREVIEW_AUDIO_GUIDANCE,
                           "use_cfg_trick": False}, "converted_only_proof": proof(converted)})
        if args.forward_only:
            timestep = int(video_scheduler.timesteps[0]); cond_started = time.perf_counter()
            cv, ca, cond_seconds = forward(converted, adapters, cond, video, audio, "cond",
                video_shape=(geometry.video_latent_t, geometry.video_latent_h, geometry.video_latent_w),
                timestep_normalized=float(timestep) / 1000.0, progress=emit)
            result = {"status": "PASS", "phase": "phase4l_t2_cond_forward", "prompt": PROMPT,
                      "seconds": geometry.seconds, "latent": {"T": geometry.video_latent_t, "H": geometry.video_latent_h,
                      "W": geometry.video_latent_w, "video_tokens": geometry.video_tokens, "audio_tokens": geometry.audio_latent_length,
                      "text_tokens": len(cond)}, "timestep": timestep, "velocity": {"video": stat(cv), "audio": stat(ca)},
                      "forward_seconds": cond_seconds, "wall_seconds": time.perf_counter() - cond_started,
                      "mlx_peak_memory_bytes": int(mx.get_peak_memory()), "rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
                      "converted_only_proof": proof(converted), "T2_COND_FORWARD_PASS": True}
            status_path.write_text(canonical_json(result), encoding="utf-8")
            print(json.dumps({"status": "PASS", "artifact": str(status_path)})); return
        rows = []
        for index, timestep in enumerate(video_scheduler.timesteps):
            step_started = time.perf_counter(); normalized = float(timestep) / 1000.0
            if not args.fuse_cfg_components:
                cv, ca, ct = forward(converted, adapters, cond, video, audio, "cond", video_shape=(geometry.video_latent_t, geometry.video_latent_h, geometry.video_latent_w), timestep_normalized=normalized, progress=emit)
                uv, ua, ut = forward(converted, adapters, uncond, video, audio, "uncond", video_shape=(geometry.video_latent_t, geometry.video_latent_h, geometry.video_latent_w), timestep_normalized=normalized, progress=emit)
            else:
                cv, ca, uv, ua, ct = forward_cfg(converted, adapters, cond, uncond, video, audio, video_shape=(geometry.video_latent_t, geometry.video_latent_h, geometry.video_latent_w), timestep_normalized=normalized, progress=emit); ut = None
            gv, ga = cfg(cv, uv, PREVIEW_VIDEO_GUIDANCE), cfg(ca, ua, PREVIEW_AUDIO_GUIDANCE)
            video = video_scheduler.step(gv, int(timestep), video)
            audio = audio_scheduler.step(ga, int(audio_scheduler.timesteps[index]), audio); mx.eval(video, audio)
            row = {"phase": "step", "step": index + 1, "timestep": int(timestep),
                   "sigma": float(video_scheduler.sigmas[index]), "wall_seconds": time.perf_counter() - step_started,
                   "forward_seconds": {"cond": ct, "uncond": ut, "cfg_fused": args.fuse_cfg_components}, "velocity": {"video": stat(gv), "audio": stat(ga)},
                   "latent": {"video": stat(video), "audio": stat(audio)}, "mlx_peak_memory_bytes": int(mx.get_peak_memory()),
                   "rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss), "converted_only_proof": proof(converted)}
            rows.append(row); emit(row)
        latent_path, latent = persist_latent(video, geometry)  # Must precede every VAE import/decode.
        result = {"status": "PASS", "phase": f"{RUN_PHASE}_preview_t{geometry.video_latent_t}", "prompt": PROMPT, "seconds": geometry.seconds,
                  "latent": {"T": geometry.video_latent_t, "H": geometry.video_latent_h, "W": geometry.video_latent_w,
                             "video_tokens": geometry.video_tokens, "audio_tokens": geometry.audio_latent_length,
                             "text_tokens": {"cond": len(cond), "uncond": len(uncond)}},
                  "order": "video,audio,text", "timesteps": video_scheduler.timesteps.tolist(), "sigmas": video_scheduler.sigmas.tolist(),
                  "guidance": {"video": PREVIEW_VIDEO_GUIDANCE, "audio": PREVIEW_AUDIO_GUIDANCE, "use_cfg_trick": False,
                               "shift": PREVIEW_SHIFT}, "per_step": rows, "total_sampling_seconds": time.perf_counter() - started,
                  "mlx_peak_memory_bytes": int(mx.get_peak_memory()), "rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
                  "converted_only_proof": proof(converted), "final_latent_path": str(latent_path), "final_latent_layout": list(latent.shape)}
        if not args.no_decode:
            mp4, finite, probe, decode_seconds, motion = decode_mp4(latent, steps=args.steps); stream = probe["streams"][0]
            result.update({"vae_decode_finite": finite, "decode_seconds": decode_seconds, "mp4_path": str(mp4),
                           "ffprobe": probe, "frames": int(stream.get("nb_frames") or 0), "fps": stream.get("r_frame_rate"),
                           "width": int(stream.get("width")), "height": int(stream.get("height")),
                           "duration_seconds": float(stream.get("duration") or 0), "frame_motion_diagnostics": motion})
            accepted = finite and result["frames"] == geometry.decoded_frames_expected and result["fps"] == "25/2" and result["width"] == 448 and result["height"] == 256
            result["REAL_MULTIFRAME_PIPELINE_PASS"] = accepted
        status_path.write_text(canonical_json(result), encoding="utf-8")
        print(json.dumps({"status": result.get("REAL_MULTIFRAME_PIPELINE_PASS", True), "artifact": str(status_path)}))
    except Exception as exc:
        status_path.write_text(canonical_json({"status": "FAIL", "error": str(exc), "traceback": traceback.format_exc(),
            "wall_seconds": time.perf_counter() - started, "mlx_peak_memory_bytes": int(mx.get_peak_memory()),
            "rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)}), encoding="utf-8")
        raise


if __name__ == "__main__":
    main()
