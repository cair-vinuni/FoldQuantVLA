# Copyright (c) 2026 The FoldQuant Authors.
# Licensed under the Apache License, Version 2.0; see LICENSE.

"""Step 1: emulate FoldQuant W8A8 on SmolVLA's VLM ("the brain") and compare actions with float.

What it does, in order:
  1. Load the SO-101 SmolVLA checkpoint in PyTorch (float32, CPU).
  2. Read frames of SO-101 task 1, episode 0 from the local dataset:
       - calibration frames: 5, 15, 25, ...   (used to measure activation ranges)
       - evaluation frames:  0, 10, 20, ...   (never seen by calibration)
  3. Run the float model on the evaluation frames -> reference action chunks.
  4. For each scheme: calibrate SmoothQuant on the calibration frames, fold +
     fake-quantize the VLM with FoldQuantVLA's own functions, run the evaluation
     frames again with the same noise, compare, then restore the float weights.

Schemes (each adds one trick):
  w8a8     : plain rounding, per output row (weights) / per token (activations)
  w8a8_s   : + SmoothQuant (trick 1)
  w8a8_sr  : + block-64 Hadamard rotation (trick 2)  <- FoldQuant's default W8A8
  w4a4_sr  : 4-bit with tricks 1+2 but plain rounding instead of GPTQ (trick 3 missing)

Run (from this folder):
  SMOLVLA_CKPT=<checkpoint dir> SMOLVLA_DATA_T1=<task-1 dataset> python vlm_fakequant.py
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from foldquant.llm_fake_quant import install_llm_per_row_emulation
from foldquant.llm_rotation_sq import compute_sq_scales_llm
from load_policy import load_policy
from paths import CKPT, OUT, TASKS

REPO, REV, DATA_ROOT, _ = TASKS["task1"]
CAMERAS = ("observation.images.top", "observation.images.wrist")
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")

SCHEMES = {
    #           bits  SmoothQuant  rotation block
    "w8a8":    (8,    False,       0),
    "w8a8_s":  (8,    True,        0),
    "w8a8_sr": (8,    True,        64),
    "w4a4_sr": (4,    True,        64),
}
SQ_ALPHA = 0.4  # FoldQuantVLA's default migration strength for LLM schemes


def load_frames(indices):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    ds = LeRobotDataset(REPO, root=DATA_ROOT, revision=REV, episodes=[0], video_backend="pyav")
    frames = []
    for i in indices:
        item = ds[i]
        obs = {k: item[k] for k in CAMERAS}
        obs["observation.state"] = item["observation.state"]
        obs["task"] = item["task"]
        frames.append(obs)
    return frames


def make_processors(policy):
    from lerobot.policies.factory import make_pre_post_processors

    over = {"device_processor": {"device": "cpu"}}
    return make_pre_post_processors(policy.config, pretrained_path=str(CKPT),
                                    preprocessor_overrides=over, postprocessor_overrides=over)


def run(policy, batches, noise):
    """Normalized action chunks, shape (n_frames, 50, 6). Same noise every time -> deterministic."""
    out = []
    for b in batches:
        policy.reset()
        out.append(policy.predict_action_chunk(dict(b), noise=noise.clone())[0].float())
    return torch.stack(out)


def compare(ref, test, post):
    """Cosine (normalized space, one 50x6 chunk per frame) and joint-unit differences."""
    a, b = ref.flatten(1), test.flatten(1)
    cos = torch.nn.functional.cosine_similarity(a, b, dim=1).numpy()
    ref_u = torch.stack([post(r) for r in ref]).numpy()   # degrees, gripper 0-100
    test_u = torch.stack([post(t) for t in test]).numpy()
    diff = np.abs(ref_u - test_u)
    return {
        "cosine_median": float(np.median(cos)),
        "cosine_min": float(cos.min()),
        "mean_abs_diff": {j: float(diff[..., k].mean()) for k, j in enumerate(JOINTS)},
        "max_abs_diff": {j: float(diff[..., k].max()) for k, j in enumerate(JOINTS)},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-eval", type=int, default=20)
    ap.add_argument("--n-calib", type=int, default=20)
    ap.add_argument("--schemes", default=",".join(SCHEMES))
    ap.add_argument("--out", type=Path, default=OUT / "vlm_fakequant.json")
    args = ap.parse_args()
    torch.manual_seed(0)

    t0 = time.time()
    policy = load_policy()
    pre, post = make_processors(policy)
    vlm = policy.model.vlm_with_expert.get_vlm_model().text_model  # the 16 "brain" layers
    print(f"[load] {time.time() - t0:.0f}s", flush=True)

    eval_idx = [10 * i for i in range(args.n_eval)]
    calib_idx = [10 * i + 5 for i in range(args.n_calib)]
    eval_b = [pre(f) for f in load_frames(eval_idx)]
    calib_b = [pre(f) for f in load_frames(calib_idx)]
    noise = torch.randn(1, policy.config.chunk_size, policy.config.max_action_dim,
                        generator=torch.Generator().manual_seed(42))

    t0 = time.time()
    ref = run(policy, eval_b, noise)
    ref2 = run(policy, eval_b, noise)  # sanity: float vs float must be identical
    print(f"[float] {time.time() - t0:.0f}s; float-vs-float max diff {float((ref - ref2).abs().max()):.2e}", flush=True)

    results = {"eval_frames": eval_idx, "calib_frames": calib_idx, "sq_alpha": SQ_ALPHA, "schemes": {}}
    for name in args.schemes.split(","):
        bits, use_sq, rot_bs = SCHEMES[name]
        t0 = time.time()
        if use_sq:
            # Trick 1, step a: run the float model on calibration frames, record each
            # channel's largest |activation| at every q/gate/down input, compute s.
            sq = compute_sq_scales_llm(vlm, calib_b, alpha=SQ_ALPHA,
                                       forward_fn=lambda b: run(policy, [b], noise))
        else:
            sq = {}
            for i, layer in enumerate(vlm.layers):  # s = 1 everywhere: no SmoothQuant
                h, f = layer.self_attn.q_proj.in_features, layer.mlp.down_proj.in_features
                sq.update({f"L{i}_qkv": torch.ones(h), f"L{i}_gateup": torch.ones(h), f"L{i}_down": torch.ones(f)})
        # Tricks 1b + 2 + rounding: fold s and the rotation into the weights, round
        # the weights per row, and hook every Linear to rotate + round its input.
        handle = install_llm_per_row_emulation(vlm, sq_scales=sq, gptq_hessians=None, rot_bs=rot_bs, bits=bits)
        try:
            test = run(policy, eval_b, noise)
        finally:
            handle.remove()  # back to the float weights
        r = compare(ref, test, post)
        r["seconds"] = round(time.time() - t0, 1)
        results["schemes"][name] = r
        print(f"[{name:8s}] cosine median {r['cosine_median']:.5f}  min {r['cosine_min']:.5f}  "
              f"mean|diff| {np.mean(list(r['mean_abs_diff'].values())):.3f}  ({r['seconds']}s)", flush=True)

    # Restoring must give back the float model exactly.
    back = run(policy, eval_b[:2], noise)
    results["restore_max_diff"] = float((back - ref[:2]).abs().max())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2))
    print(f"[done] restore max diff {results['restore_max_diff']:.2e}; wrote {args.out}")


if __name__ == "__main__":
    main()
