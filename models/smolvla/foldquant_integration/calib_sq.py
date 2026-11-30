# Copyright (c) 2026 The FoldQuant Authors.
# Licensed under the Apache License, Version 2.0; see LICENSE.

"""Stage A of the FoldQuant export: calibrate SmoothQuant scales for SmolVLA's VLM.

Runs the shipped PyTorch policy (VLM in bf16, as FoldQuant calibrates) on the
calibration frames 5, 15, ..., 195 of task 1 episode 0 (the same frames as
localize_full.py; eval frames 0, 10, ... are never used here) and calls
FoldQuantVLA's own compute_sq_scales_llm (alpha 0.4). Output: one npz with
L{i}_qkv (960), L{i}_gateup (960), L{i}_down (2560) for i in 0..15.

    python calib_sq.py   # paths from paths.py / environment
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

import vlm_fakequant as vf  # loaders, run()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-calib", type=int, default=20)
    ap.add_argument("--alpha", type=float, default=vf.SQ_ALPHA)
    ap.add_argument("--out", type=Path, default=vf.OUT / "sq_scales_vlm.npz")
    args = ap.parse_args()
    torch.manual_seed(0)
    t0 = time.time()
    policy = vf.load_policy()
    pre, _ = vf.make_processors(policy)
    calib_idx = [10 * i + 5 for i in range(args.n_calib)]
    calib_b = [pre(f) for f in vf.load_frames(calib_idx)]
    noise = torch.randn(1, policy.config.chunk_size, policy.config.max_action_dim,
                        generator=torch.Generator().manual_seed(42))
    vlm = policy.model.vlm_with_expert.get_vlm_model().text_model
    print(f"[load] {time.time() - t0:.0f}s, {len(vlm.layers)} VLM layers", flush=True)
    t0 = time.time()
    sq = vf.compute_sq_scales_llm(vlm, calib_b, alpha=args.alpha,
                                  forward_fn=lambda b: vf.run(policy, [b], noise))
    print(f"[calib] {time.time() - t0:.0f}s over {len(calib_b)} frames", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, **{k: v.float().numpy() for k, v in sq.items()})
    meta = {"calib_frames": calib_idx, "alpha": args.alpha, "dataset": vf.REPO, "revision": vf.REV,
            "episode": 0, "checkpoint": str(vf.CKPT), "n_vectors": len(sq)}
    args.out.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
    for k in ("L0_qkv", "L0_down", "L15_down"):
        v = sq[k]
        print(f"  {k}: shape {tuple(v.shape)} min {float(v.min()):.3g} max {float(v.max()):.3g}")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
