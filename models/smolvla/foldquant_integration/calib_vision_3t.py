# Copyright (c) 2026 The FoldQuant Authors.
# Licensed under the Apache License, Version 2.0; see LICENSE.

"""SmoothQuant / ascale vectors for SmolVLA's vision tower, calibrated on all 3 SO-101 tasks.

Runs the PyTorch policy (lerobot SmolVLA, CPU) on calibration frames from episode 1 of each
task (episode 0 is the evaluation set) and records the per-channel
absolute max of every vision projection's input:
  L{i}_qkv  LayerNorm1 output (q/k/v share it)        -> folded into ln1.{w,b}
  L{i}_fc1  LayerNorm2 output                          -> folded into ln2.{w,b}
  L{i}_fc2  GELU output                                -> runtime ascale
  conn      pixel-shuffled tokens (connector input)    -> runtime ascale
s = amax^alpha / wmax^(1-alpha) (FoldQuantVLA's compute_sq_scales formula), clamped.
Also reports per-site activation outlier ratios (max / mean of channel amax) before and
after the transform, for the report.

    python calib_vision_3t.py
Output: $SMOLVLA_OUT/calib_vision_3t.npz (+ .json), consumed by export_vision_fq.py --calib.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

import vlm_fakequant as vf  # loaders, run()
from paths import TASKS

# task tag in --frames -> (repo, revision, root); calibration uses episode 1, episode 0 is the eval set
TASK_DATA = {f"t{i}": TASKS[f"task{i}"][:3] for i in (1, 2, 3)}


def load_frames_multi(spec):
    """spec: "task:ep:count" items, e.g. "t1:1:14,t2:1:14,t3:1:14" (frames spread over the episode)."""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    frames, used = [], []
    for item_spec in spec.split(","):
        t, e, cnt = item_spec.split(":")
        repo, rev, root = TASK_DATA[t]
        ds = LeRobotDataset(repo, root=root, revision=rev, episodes=[int(e)], video_backend="pyav")
        for i in np.linspace(0, len(ds) - 1, int(cnt)).astype(int):
            item = ds[int(i)]
            obs = {k: item[k] for k in vf.CAMERAS}
            obs["observation.state"] = item["observation.state"]
            obs["task"] = item["task"]
            frames.append(obs)
            used.append((t, int(e), int(i)))
    return frames, used


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", default="t1:1:14,t2:1:14,t3:1:14")
    ap.add_argument("--alpha", type=float, default=0.4, help="LayerNorm-folded sites (qkv, fc1)")
    ap.add_argument("--alpha-ascale", type=float, default=0.5, help="runtime-ascale sites (fc2, connector)")
    ap.add_argument("--out", default=str(vf.OUT / "calib_vision_3t.npz"))
    args = ap.parse_args()

    torch.manual_seed(0)
    t0 = time.time()
    policy = vf.load_policy()
    pre, _ = vf.make_processors(policy)
    raw, used = load_frames_multi(args.frames)
    batches = [pre(f) for f in raw]
    noise = torch.randn(1, policy.config.chunk_size, policy.config.max_action_dim,
                        generator=torch.Generator().manual_seed(42))
    vm = policy.model.vlm_with_expert.vlm.model
    layers = vm.vision_model.encoder.layers
    conn = vm.connector.modality_projection.proj
    print(f"[load] {time.time() - t0:.0f}s; {len(batches)} frames ({args.frames})", flush=True)

    probes = {}
    for i, L in enumerate(layers):
        probes[f"L{i}_qkv"] = L.self_attn.q_proj
        probes[f"L{i}_o"] = L.self_attn.out_proj
        probes[f"L{i}_fc1"] = L.mlp.fc1
        probes[f"L{i}_fc2"] = L.mlp.fc2
    probes["conn"] = conn
    amax = {}

    def hook(key):
        def h(_m, a, _kw=None):
            x = a[0].detach().float().reshape(-1, a[0].shape[-1])
            v = x.abs().amax(0)
            amax[key] = v if key not in amax else torch.maximum(amax[key], v)
        return h

    hs = [m.register_forward_pre_hook(hook(k), with_kwargs=True) for k, m in probes.items()]
    t0 = time.time()
    with torch.inference_mode():
        for b in batches:
            vf.run(policy, [b], noise)
    for h in hs:
        h.remove()
    print(f"[calib] {time.time() - t0:.0f}s", flush=True)

    def wmax(mods):
        return torch.stack([m.weight.detach().float().abs().amax(0) for m in mods]).amax(0).clamp(min=1e-8)

    def scale(key, mods, alpha):
        a = amax[key].clamp(min=1e-8)
        return (a.pow(alpha) / wmax(mods).pow(1 - alpha)).clamp(min=1e-5, max=1e5)

    def outlier(v):
        return float(v.max() / v.mean().clamp(min=1e-12))

    res, rep = {}, {"frames": used, "alpha": args.alpha, "alpha_ascale": args.alpha_ascale, "sites": {}}
    for i, L in enumerate(layers):
        at = L.self_attn
        for key, mods, alpha in ((f"L{i}_qkv", [at.q_proj, at.k_proj, at.v_proj], args.alpha),
                                 (f"L{i}_fc1", [L.mlp.fc1], args.alpha),
                                 (f"L{i}_fc2", [L.mlp.fc2], args.alpha_ascale)):
            s = scale(key, mods, alpha)
            res[key] = s.numpy().astype(np.float32)
            rep["sites"][key] = {"act_outlier": round(outlier(amax[key]), 2),
                                 "act_outlier_after_sq": round(outlier(amax[key] / s), 2)}
        rep["sites"][f"L{i}_o"] = {"act_outlier": round(outlier(amax[f"L{i}_o"]), 2)}
    s = scale("conn", [conn], args.alpha_ascale)
    res["conn"] = s.numpy().astype(np.float32)
    rep["sites"]["conn"] = {"act_outlier": round(outlier(amax["conn"]), 2),
                            "act_outlier_after_sq": round(outlier(amax["conn"] / s), 2)}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, **res)
    Path(args.out).with_suffix(".json").write_text(json.dumps(rep, indent=2) + "\n")
    worst = sorted(rep["sites"].items(), key=lambda kv: -kv[1]["act_outlier"])[:8]
    print("worst activation outliers (max/mean channel amax):")
    for k, v in worst:
        print(f"  {k:8s} {v}")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
