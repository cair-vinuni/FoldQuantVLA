# Copyright (c) 2026 The FoldQuant Authors.
# Licensed under the Apache License, Version 2.0; see LICENSE.

"""FoldQuant for SmolVLA's action expert, in a width-padded frame (720 -> 768).

Why padded: the expert is 720 wide, and vla.cpp's FoldQuant contract needs K and N
to be multiples of 64 (its fast kernels: 128 for INT8, 256 for INT4). 96 of the
expert's 112 projections fail that. Padding the residual stream with zero channels
is exact when every RMSNorm that reads it is compensated:
    rms_P(x_pad) = sqrt(S/P + eps') with eps' = eps * D/P  equals  sqrt(D/P) * rms_D(x)
so gamma' = gamma * sqrt(D/P) on the real channels (0 on the pad) reproduces the
unpadded norm output exactly; o_proj/down_proj get zero output rows so the pad
channels of the residual stay 0. The runtime applies eps' (smolvla.quant.action_pad_to).

Recipe per layer (FoldQuantVLA's LLM recipe; the expert's inputs come out of plain
RMSNorms with a gamma, so SmoothQuant folds into the gammas, no runtime ascale):
  self-attn layer:  qkv share the input_layernorm output     -> one site, SQ folded into gamma
  cross-attn layer: q reads input_layernorm (SQ into gamma);  k and v read the VLM's
                    cached K / V (320 wide, no norm)          -> two sites, rotation only
  o: rotation only (as FoldQuant); gate/up: SQ into post_attention_layernorm gamma;
  down: SQ folded into up's rows (SiLU(gate)*up is linear in up).
Then W' = pad(W) . H64^T, and GPTQ (FoldQuant's gptq_prepare / gptq_quant_codes) on
the Hessian of the transformed input, computed exactly from the raw second moment:
  x^ = H . pad(x / s)  =>  E[x^ x^T] = H . pad(D^-1 G D^-1) . H^T   (one calibration pass).
Widths (--wbits 4): sites whose K the INT4 kernel can take (768, 2048 after padding)
are 4-bit; o (K = 960) and the cross k/v (K = 320) stay INT8, like FoldQuant's
selective INT8 for o/down; down stays INT8 too (od8).

    python calib_expert.py --wbits 8
    python calib_expert.py --wbits 4
Output: $SMOLVLA_OUT/expert_codes_<tag>.npz with aex.blk.{i}.<proj>.codes/.wscale (padded,
rotated frame) and aex.blk.{i}.{attn_norm,ffn_norm} (folded, padded gammas), and a .json.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

import vlm_fakequant as vf  # loaders, run()
from foldquant.llm_gptq import gptq_prepare, gptq_quant_codes
from foldquant.llm_rotation_sq import _hadamard
D, P, ROT = 720, 768, 64


def pad_cols(w, k):
    return torch.nn.functional.pad(w, (0, k - w.shape[1]))


def pad_rows(w, n):
    return torch.nn.functional.pad(w, (0, 0, 0, n - w.shape[0]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wbits", type=int, default=8, choices=(4, 8))
    ap.add_argument("--n-calib", type=int, default=20)
    ap.add_argument("--alpha", type=float, default=vf.SQ_ALPHA)
    args = ap.parse_args()
    tag = "w8" if args.wbits == 8 else "w4_o8_down8_xkv8"
    out = vf.OUT / f"expert_codes_{tag}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(0)
    t0 = time.time()
    policy = vf.load_policy()
    pre, _ = vf.make_processors(policy)
    calib_idx = [10 * i + 5 for i in range(args.n_calib)]
    calib_b = [pre(f) for f in vf.load_frames(calib_idx)]
    noise = torch.randn(1, policy.config.chunk_size, policy.config.max_action_dim,
                        generator=torch.Generator().manual_seed(42))
    expert = policy.model.vlm_with_expert.lm_expert
    layers = expert.layers
    is_self = [L.self_attn.k_proj.in_features == D for L in layers]
    print(f"[load] {time.time() - t0:.0f}s; expert {len(layers)} layers, self-attn at "
          f"{[i for i, s in enumerate(is_self) if s]}", flush=True)

    # Calibration pass: per-channel amax (SmoothQuant) and raw second moment (GPTQ).
    probes = {}
    for i, L in enumerate(layers):
        probes[f"L{i}_q"] = L.self_attn.q_proj           # self: shared by q/k/v
        if not is_self[i]:
            probes[f"L{i}_xk"] = L.self_attn.k_proj
            probes[f"L{i}_xv"] = L.self_attn.v_proj
        probes[f"L{i}_o"] = L.self_attn.o_proj
        probes[f"L{i}_gu"] = L.mlp.gate_proj
        probes[f"L{i}_dn"] = L.mlp.down_proj
    amax, gram, ntok = {}, {}, {}

    def hook(key):
        def h(_m, a, _kw=None):
            x = a[0].detach().float().reshape(-1, a[0].shape[-1])
            v = x.abs().amax(0)
            amax[key] = v if key not in amax else torch.maximum(amax[key], v)
            g = x.t() @ x
            gram[key] = g if key not in gram else gram[key] + g
            ntok[key] = ntok.get(key, 0) + x.shape[0]
        return h

    hs = [m.register_forward_pre_hook(hook(k), with_kwargs=True) for k, m in probes.items()]
    t0 = time.time()
    with torch.inference_mode():
        for b in calib_b:
            vf.run(policy, [b], noise)
    for h in hs:
        h.remove()
    print(f"[calib] {time.time() - t0:.0f}s over {len(calib_b)} frames x 10 denoise steps; "
          f"tokens per q site {ntok['L0_q']}", flush=True)

    H64 = _hadamard(ROT).double()

    def rot_cols(w):  # W . H^T, block-diagonal over the last dim
        n, k = w.shape
        return (w.double().reshape(n, k // ROT, ROT) @ H64.t()).reshape(n, k).float()

    def hess(key, s, k_pad):
        g = gram[key].double()
        if s is not None:
            g = g / s.double()[:, None] / s.double()[None, :]
        k = g.shape[0]
        if k_pad > k:
            g = torch.nn.functional.pad(g, (0, k_pad - k, 0, k_pad - k))
        kb = k_pad // ROT
        g = g.reshape(kb, ROT, kb, ROT)
        g = torch.einsum("ab,ibjc,dc->iajd", H64, g, H64).reshape(k_pad, k_pad)
        return g.float()

    def sq_scale(key, weights):
        a = amax[key].clamp(min=1e-8)
        w = torch.stack([wt.float().abs().amax(0) for wt in weights]).amax(0).clamp(min=1e-8)
        return (a.pow(args.alpha) / w.pow(1 - args.alpha)).clamp(min=1e-5, max=1e5)

    res, report = {}, {"sites": {}}
    gpad = (D / P) ** 0.5
    t0 = time.time()
    for i, L in enumerate(layers):
        sd = {k: v.detach().float().clone() for k, v in L.state_dict().items()}
        Wq, Wk, Wv = sd["self_attn.q_proj.weight"], sd["self_attn.k_proj.weight"], sd["self_attn.v_proj.weight"]
        Wo, Wg, Wu, Wd = (sd["self_attn.o_proj.weight"], sd["mlp.gate_proj.weight"],
                          sd["mlp.up_proj.weight"], sd["mlp.down_proj.weight"])
        g_in, g_post = sd["input_layernorm.weight"], sd["post_attention_layernorm.weight"]
        s_q = sq_scale(f"L{i}_q", [Wq, Wk, Wv] if is_self[i] else [Wq])
        s_gu = sq_scale(f"L{i}_gu", [Wg, Wu])
        s_dn = sq_scale(f"L{i}_dn", [Wd])
        # Fold (apply_sq_fold's order: down before gate/up), all in fp32.
        g_in = g_in / s_q
        Wq = Wq * s_q[None, :]
        if is_self[i]:
            Wk, Wv = Wk * s_q[None, :], Wv * s_q[None, :]
        Wu = Wu / s_dn[:, None]
        Wd = Wd * s_dn[None, :]
        g_post = g_post / s_gu
        Wg, Wu = Wg * s_gu[None, :], Wu * s_gu[None, :]
        res[f"aex.blk.{i}.attn_norm"] = pad_cols((g_in * gpad)[None, :], P)[0].numpy()
        res[f"aex.blk.{i}.ffn_norm"] = pad_cols((g_post * gpad)[None, :], P)[0].numpy()

        # (gguf name, padded weight in the rotated frame, Hessian key, SQ vector, width)
        w4 = args.wbits == 4
        sites = [("attn_q", pad_cols(Wq, P), f"L{i}_q", s_q, P, 4 if w4 else 8)]
        if is_self[i]:
            sites += [("attn_k", pad_cols(Wk, P), f"L{i}_q", s_q, P, 4 if w4 else 8),
                      ("attn_v", pad_cols(Wv, P), f"L{i}_q", s_q, P, 4 if w4 else 8)]
        else:
            sites += [("attn_k", Wk, f"L{i}_xk", None, Wk.shape[1], 8),
                      ("attn_v", Wv, f"L{i}_xv", None, Wv.shape[1], 8)]
        sites += [("attn_o", pad_rows(Wo, P), f"L{i}_o", None, Wo.shape[1], 8),
                  ("ffn_gate", pad_cols(Wg, P), f"L{i}_gu", s_gu, P, 4 if w4 else 8),
                  ("ffn_up", pad_cols(Wu, P), f"L{i}_gu", s_gu, P, 4 if w4 else 8),
                  ("ffn_down", pad_rows(Wd, P), f"L{i}_dn", s_dn, Wd.shape[1], 8)]
        preps = {}
        for name, w, hk, s, kp, bits in sites:
            assert w.shape[1] == kp and kp % ROT == 0 and w.shape[0] % 64 == 0, (i, name, tuple(w.shape))
            wr = rot_cols(w)
            pk = (hk, kp)
            if pk not in preps:
                preps[pk] = gptq_prepare(hess(hk, s, kp))
            codes, scale = gptq_quant_codes(wr, preps[pk], qmax=7.0 if bits == 4 else 127.0)
            rel = float((codes.float() * scale[:, None] - wr).norm() / wr.norm().clamp(min=1e-12))
            res[f"aex.blk.{i}.{name}.codes"] = codes.to(torch.int8).numpy()
            res[f"aex.blk.{i}.{name}.wscale"] = scale.numpy().astype(np.float32)
            report["sites"][f"aex.blk.{i}.{name}"] = {"K": int(kp), "N": int(w.shape[0]), "bits": bits,
                                                      "rel_err": round(rel, 5)}
        print(f"  L{i} ({'self' if is_self[i] else 'cross'}) done ({time.time() - t0:.0f}s)", flush=True)

    np.savez(out, **res)
    rels = [v["rel_err"] for v in report["sites"].values()]
    report.update({"tag": tag, "pad": [D, P], "rot_block": ROT, "alpha": args.alpha, "calib_frames": calib_idx,
                   "eps_scale": D / P, "gamma_scale": gpad, "weight_rel_err_mean": float(np.mean(rels)),
                   "weight_rel_err_max": float(np.max(rels)), "n_sites": len(report["sites"])})
    out.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "sites"}, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
