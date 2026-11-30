# Copyright (c) 2026 The FoldQuant Authors.
# Licensed under the Apache License, Version 2.0; see LICENSE.

"""Stage A2 of the FoldQuant export: GPTQ-round SmolVLA's VLM sites (FoldQuant w4a4_srg / w4a8_srg).

Uses FoldQuantVLA's own functions end to end:
  compute_gptq_hessians_llm  second moment of the TRANSFORMED input x^ = rot(x / s)
                             per site (qkv, o, gateup, down), over the calibration frames
  apply_sq_fold + apply_rot_fold  the same weight fold export_fq_gguf.py writes
  gptq_prepare / gptq_quant_codes  GPTQ rounding, per-output-row scale (act-order, 1% damp)
The SmoothQuant vectors are the ones calib_sq.py saved (the GGUF's folded gammas use
the same file), the calibration frames are the same 5, 15, ..., 195.
Output: npz with `<gguf site>.codes` int8 (N, K) and `<gguf site>.wscale` float32 (N),
consumed by export_fq_gguf.py --codes.

    python calib_gptq.py --wbits 4 --site-bits o:8,down:8
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

import vlm_fakequant as vf  # loaders, run()
from foldquant.llm_gptq import compute_gptq_hessians_llm, gptq_prepare, gptq_quant_codes
from foldquant.llm_rotation_sq import apply_rot_fold, apply_sq_fold
PROJ = {"qkv": [("self_attn.q_proj", "attn_q"), ("self_attn.k_proj", "attn_k"), ("self_attn.v_proj", "attn_v")],
        "o": [("self_attn.o_proj", "attn_o")],
        "gateup": [("mlp.gate_proj", "ffn_gate"), ("mlp.up_proj", "ffn_up")],
        "down": [("mlp.down_proj", "ffn_down")]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wbits", type=int, default=4, choices=(4, 8))
    ap.add_argument("--site-bits", default="o:8,down:8")
    ap.add_argument("--rot-block", type=int, default=64)
    ap.add_argument("--n-calib", type=int, default=20)
    ap.add_argument("--sq", type=Path, default=vf.OUT / "sq_scales_vlm.npz")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    bits = {k: args.wbits for k in PROJ}
    for part in filter(None, args.site_bits.split(",")):
        k, v = part.split(":")
        bits[k] = int(v)
    tag = f"w{args.wbits}" + "".join(f"_{k}{v}" for k, v in bits.items() if v != args.wbits)
    out = args.out or vf.OUT / f"gptq_codes_vlm_{tag}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(0)
    t0 = time.time()
    policy = vf.load_policy()
    pre, _ = vf.make_processors(policy)
    calib_idx = [10 * i + 5 for i in range(args.n_calib)]
    calib_b = [pre(f) for f in vf.load_frames(calib_idx)]
    noise = torch.randn(1, policy.config.chunk_size, policy.config.max_action_dim,
                        generator=torch.Generator().manual_seed(42))
    vlm = policy.model.vlm_with_expert.get_vlm_model().text_model
    sq = {k: torch.from_numpy(v) for k, v in np.load(args.sq).items()}
    print(f"[load] {time.time() - t0:.0f}s", flush=True)

    t0 = time.time()
    hess = compute_gptq_hessians_llm(vlm, calib_b, sq_scales=sq, rot_bs=args.rot_block,
                                     forward_fn=lambda b: vf.run(policy, [b], noise))
    print(f"[hessians] {time.time() - t0:.0f}s, {len(hess)} sites", flush=True)

    t0 = time.time()
    res, rel = {}, []
    for i, layer in enumerate(vlm.layers):
        ls = {k: v.detach().float().clone() for k, v in layer.state_dict().items()}
        ls = apply_sq_fold(ls, sq[f"L{i}_qkv"], sq[f"L{i}_gateup"], sq[f"L{i}_down"])
        ls = apply_rot_fold(ls, args.rot_block)
        for site, projs in PROJ.items():
            prep = gptq_prepare(hess.pop(f"L{i}_{site}"))
            qmax = 7 if bits[site] == 4 else 127
            for hf, gname in projs:
                w = ls[f"{hf}.weight"]
                codes, scale = gptq_quant_codes(w, prep, qmax=float(qmax))
                deq = codes.float() * scale[:, None]
                rel.append(float((deq - w).norm() / w.norm()))
                res[f"vlm.blk.{i}.{gname}.codes"] = codes.to(torch.int8).numpy()
                res[f"vlm.blk.{i}.{gname}.wscale"] = scale.numpy().astype(np.float32)
        print(f"  L{i} done ({time.time() - t0:.0f}s)", flush=True)
    np.savez(out, **res)
    meta = {"scheme": tag, "bits": bits, "rot_block": args.rot_block, "calib_frames": calib_idx,
            "sq": str(args.sq), "weight_rel_err_mean": float(np.mean(rel)), "weight_rel_err_max": float(np.max(rel))}
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
