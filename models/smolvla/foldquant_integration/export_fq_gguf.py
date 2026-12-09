# Copyright (c) 2026 The FoldQuant Authors.
# Licensed under the Apache License, Version 2.0; see LICENSE.

"""Stage B of the FoldQuant export: write a calibrated FoldQuant GGUF for SmolVLA's VLM.

Input: the float (bf16) SmolVLA GGUF and the SmoothQuant vectors from calib_sq.py.
Per VLM layer, exactly FoldQuantVLA's apply_sq_fold (llm_rotation_sq.py), in fp32:
  qkv     attn_norm gamma /= s_qkv,  W_{q,k,v}[:, c] *= s_qkv[c]
  down    W_up[c, :] /= s_dn[c],     W_down[:, c] *= s_dn[c]   (SiLU(gate)*up is linear in up)
  gateup  ffn_norm gamma /= s_gu,    W_{gate,up}[:, c] *= s_gu[c]
then every site W' = W . H_block^T (block Hadamard, 64) and per-row symmetric RTN
(INT8; INT4 nibble-packed with --wbits 4), via scripts/foldquant_ref.py, the numpy
mirror of the runtime arithmetic (docs/QUANTIZATION.md). Folded gammas are written
back in the GGUF's dtype (bf16), rounded once, as FoldQuant's emitter does.
Vision, connector and the action expert are copied unchanged (float).

    VLA_CPP_DIR=<vla.cpp checkout> python export_fq_gguf.py \
        --in smolvla-3tasks-bf16.gguf --out smolvla-3tasks-fq-w8a8.gguf \
        --expert $SMOLVLA_OUT/expert_codes_w8.npz --llm-pad 1024
(--llm-pad 1024 pads K=960 -> 1024 so the fast INT8 kernel [K % 128 == 0] and
INT4 kernel [K % 256 == 0] both apply; omit it only if keeping K=960.)
The bf16 input GGUF comes from vla.cpp's SmolVLA converter (scripts/convert_smolvla_to_gguf.py).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np

from paths import OUT, vla_cpp_scripts

vla_cpp_scripts()
import gguf  # noqa: E402
import foldquant_ref as fq  # noqa: E402  (vla.cpp scripts/: numpy mirror of the runtime arithmetic)
from quantize_gguf import to_f32  # noqa: E402
SITE = re.compile(r"^vlm\.blk\.(\d+)\.(attn_q|attn_k|attn_v|attn_o|ffn_gate|ffn_up|ffn_down)\.weight$")
NORM = re.compile(r"^vlm\.blk\.(\d+)\.(attn_norm|ffn_norm)\.weight$")
SITE_KEY = {"attn_q": "qkv", "attn_k": "qkv", "attn_v": "qkv", "attn_o": "o",
            "ffn_gate": "gateup", "ffn_up": "gateup", "ffn_down": "down"}


def bf16_bits(a: np.ndarray) -> np.ndarray:
    u = np.ascontiguousarray(a, dtype=np.float32).view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def parse_site_bits(spec: str, default: int) -> dict:
    bits = {k: default for k in ("qkv", "o", "gateup", "down")}
    for part in filter(None, (p.strip() for p in spec.split(","))):
        k, v = part.split(":")
        bits[k] = int(v)
    return bits


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in", dest="src", required=True, type=Path)
    ap.add_argument("--out", dest="dst", required=True, type=Path)
    ap.add_argument("--sq", type=Path, default=OUT / "sq_scales_vlm.npz")
    ap.add_argument("--rot-block", type=int, default=64)
    ap.add_argument("--wbits", type=int, default=8, choices=(8, 4))
    ap.add_argument("--abits", type=int, default=8, choices=(8, 4))
    ap.add_argument("--site-bits", default="", help='per-site weight widths, e.g. "o:8,down:8"')
    ap.add_argument("--codes", type=Path, default=None,
                    help="npz from calib_gptq.py (<site>.codes int8 (N,K), <site>.wscale): GPTQ codes used "
                         "instead of RTN; the widths come from --wbits/--site-bits and are checked against them")
    ap.add_argument("--deq-out", type=Path, default=None,
                    help="also write a plain bf16 GGUF whose sites are the dequantized weights (W_eff = codes*wscale "
                         "rotated back, SQ folds kept), runnable on the stock float path: weight-only error check. "
                         "scripts/foldquant_dequant.py ignores site_bits, so mixed widths need this.")
    ap.add_argument("--llm-pad", type=int, default=0,
                    help="pad the VLM residual width (960) to this (1024): exact with the RMSNorm compensation "
                         "(gamma*sqrt(D/P) here, eps*D/P in the runtime); makes K a multiple of 256 so the INT4 "
                         "CUDA kernel takes the q/k/v and gate/up sites")
    ap.add_argument("--expert", type=Path, default=None,
                    help="npz from calib_expert.py: the action expert's sites (padded to 768) and folded gammas")
    ap.add_argument("--action-abits", type=int, default=8, choices=(8, 4),
                    help="activation width of the expert's 4-bit sites (8-bit sites always run A8)")
    args = ap.parse_args()
    if args.llm_pad and args.deq_out:
        raise SystemExit("--deq-out writes the stock float layout; it cannot carry a padded VLM")
    sq = dict(np.load(args.sq))
    expert = dict(np.load(args.expert)) if args.expert else None
    expert_meta = json.loads(args.expert.with_suffix(".json").read_text()) if args.expert else None
    gptq = dict(np.load(args.codes)) if args.codes else None
    site_bits = parse_site_bits(args.site_bits, args.wbits)

    r = gguf.GGUFReader(str(args.src))
    arch = r.fields["general.architecture"].contents()
    assert arch == "smolvla", arch
    qp = f"{arch}.quant."
    if any(k.startswith(qp) for k in r.fields):
        raise SystemExit(f"{args.src} is already a FoldQuant GGUF")
    tens = {t.name: t for t in r.tensors}
    n_layers = sum(1 for n in tens if n.startswith("vlm.blk.") and n.endswith(".attn_q.weight"))

    # Fold SmoothQuant per layer, in fp32 (apply_sq_fold's order: down before gateup).
    folded_w, folded_g = {}, {}
    for i in range(n_layers):
        g = lambda n: to_f32(tens[f"vlm.blk.{i}.{n}.weight"]).copy()  # noqa: E731
        s_qkv, s_gu, s_dn = sq[f"L{i}_qkv"], sq[f"L{i}_gateup"], sq[f"L{i}_down"]
        folded_g[f"vlm.blk.{i}.attn_norm.weight"] = g("attn_norm") / s_qkv
        for n in ("attn_q", "attn_k", "attn_v"):
            folded_w[f"vlm.blk.{i}.{n}.weight"] = g(n) * s_qkv[None, :]
        up = g("ffn_up") / s_dn[:, None]
        folded_w[f"vlm.blk.{i}.ffn_down.weight"] = g("ffn_down") * s_dn[None, :]
        folded_g[f"vlm.blk.{i}.ffn_norm.weight"] = g("ffn_norm") / s_gu
        folded_w[f"vlm.blk.{i}.ffn_gate.weight"] = g("ffn_gate") * s_gu[None, :]
        folded_w[f"vlm.blk.{i}.ffn_up.weight"] = up * s_gu[None, :]
        folded_w[f"vlm.blk.{i}.attn_o.weight"] = g("attn_o")

    w = gguf.GGUFWriter(str(args.dst), arch)
    meta = {"GGUF.version", "GGUF.tensor_count", "GGUF.kv_count", "general.architecture"}
    for name, f in r.fields.items():
        if name in meta:
            continue
        if f.types and f.types[0] == gguf.GGUFValueType.ARRAY:
            w.add_array(name, f.contents())
        else:
            w.add_key_value(name, f.contents(), f.types[0])
    scheme = {(8, 8): "w8a8_sr", (4, 8): "w4a8_sr", (4, 4): "w4a4_sr"}[(args.wbits, args.abits)]
    if args.codes:
        scheme += "g"   # FoldQuant's suffix for GPTQ rounding (w4a4_srg)
    w.add_string(qp + "method", "foldquant")
    w.add_string(qp + "applied_at", "smolvla_foldquant_export")
    w.add_string(qp + "scheme_llm", scheme)
    if expert is not None:
        ebits = {k: v["bits"] for k, v in expert_meta["sites"].items()}
        e_w = min(ebits.values())
        e_a = args.action_abits if e_w == 4 else 8
        w.add_string(qp + "scheme_action", ("w8a8_sr" if e_w == 8 else f"w4a{e_a}_sr") + "g_pad768")
    else:
        w.add_string(qp + "scheme_action", "float")
    w.add_uint32(qp + "llm_weight_bits", args.wbits)
    w.add_uint32(qp + "llm_act_bits", args.abits)
    w.add_uint32(qp + "llm_rot_block_size", args.rot_block)
    w.add_uint32(qp + "action_weight_bits", e_w if expert is not None else 16)
    w.add_uint32(qp + "action_act_bits", e_a if expert is not None else 32)
    w.add_uint32(qp + "action_rot_block_size", expert_meta["rot_block"] if expert is not None else 0)
    # SmolVLA extensions (read by src/models/smolvla.cpp, outside docs/QUANTIZATION.md):
    #   llm_pad_to / action_pad_to: residual width the sites were padded to (0 = none); the
    #     runtime pads the residual with zeros and scales the fused RMSNorm eps by D/P.
    #   action_site_bits: per-site expert widths (the runtime also reads them off the shapes).
    w.add_uint32(qp + "llm_pad_to", args.llm_pad)
    w.add_uint32(qp + "action_pad_to", expert_meta["pad"][1] if expert is not None else 0)
    if expert is not None:
        w.add_string(qp + "action_site_bits", "attn_q/k/v(self),attn_q(cross),ffn_gate,ffn_up:%d; "
                     "attn_k/v(cross),attn_o,ffn_down:8" % e_w)
    w.add_string(qp + "action_fold_order", "before")
    w.add_float32(qp + "act_clip_ratio", 1.0)
    w.add_string(qp + "site_bits", ",".join(f"{k}:{v}" for k, v in site_bits.items() if v != args.wbits))
    sq_digest = hashlib.sha256(args.sq.read_bytes()).hexdigest()[:16]
    w.add_string(qp + "provenance", f"FoldQuantVLA models/smolvla export_fq_gguf.py from {args.src.name}; "
                                    f"SQ {args.sq.name} sha256:{sq_digest} (alpha/frames in its .json); "
                                    + (f"GPTQ codes {args.codes.name}" if args.codes else "RTN per row")
                                    + (f"; VLM padded to {args.llm_pad}" if args.llm_pad else "")
                                    + (f"; expert {args.expert.name} (GPTQ, padded 720->768)" if expert is not None else ""))

    n_sites = 0
    stats = []
    deq_tensors = {}
    for t in r.tensors:
        m = SITE.match(t.name)
        if m:
            wf = folded_w[t.name]
            n_out, k_in = wf.shape
            assert n_out % 64 == 0 and k_in % 64 == 0, (t.name, wf.shape)
            bits = site_bits[SITE_KEY[m.group(2)]]
            bs = fq.rotation_block_for(k_in, args.rot_block)
            rot = fq.fold_weight(wf, bs)
            if gptq is not None:
                base = t.name[:-len(".weight")]
                codes, wscale = gptq[base + ".codes"].astype(np.int8), gptq[base + ".wscale"].astype(np.float32)
                assert codes.shape == rot.shape and wscale.shape == (n_out,), (t.name, codes.shape, rot.shape)
                assert np.abs(codes).max() <= (7 if bits == 4 else 127), (t.name, "codes exceed the site width")
            else:
                codes, wscale = fq.weight_quant_per_row(rot, bits)
            if args.llm_pad:
                # 960 = 15 blocks of 64: padding adds whole zero blocks, so the rotated codes of the
                # real channels are unchanged; K-side pad = zero columns, N-side (o, down) = zero rows.
                D, Pd = 960, args.llm_pad
                assert D % args.rot_block == 0 and (Pd - D) % args.rot_block == 0
                # By role, not by size: q's N and o's K are 15 heads x 64 = 960 too.
                reads_residual = m.group(2) in ("attn_q", "attn_k", "attn_v", "ffn_gate", "ffn_up")
                if reads_residual:
                    assert k_in == D, (t.name, k_in)
                    codes = np.pad(codes, ((0, 0), (0, Pd - D)))
                    rot = np.pad(rot, ((0, 0), (0, Pd - D)))
                else:   # attn_o, ffn_down write the residual
                    assert n_out == D, (t.name, n_out)
                    codes = np.pad(codes, ((0, Pd - D), (0, 0)))
                    wscale = np.pad(wscale, (0, Pd - D), constant_values=1.0)
                    rot = np.pad(rot, ((0, Pd - D), (0, 0)))
                n_out = codes.shape[0]
            deq = codes.astype(np.float32) * wscale[:, None]
            stats.append(float(np.linalg.norm(deq - rot) / np.linalg.norm(rot)))
            if args.deq_out is not None:
                deq_tensors[t.name] = fq.fwht_rows(deq, bs) if bs > 1 else deq
            body = fq.pack_nibbles(codes) if bits == 4 else codes.view(np.uint8)
            w.add_tensor(t.name, np.ascontiguousarray(body), raw_shape=[n_out, body.shape[1]],
                         raw_dtype=gguf.GGMLQuantizationType.I8)
            w.add_tensor(t.name[:-len(".weight")] + ".wscale", np.ascontiguousarray(wscale, dtype=np.float32),
                         raw_shape=[n_out], raw_dtype=gguf.GGMLQuantizationType.F32)
            n_sites += 1
            continue
        if expert is not None and t.name.startswith("aex.blk."):
            base = t.name[:-len(".weight")]
            if base + ".codes" in expert:
                codes, wscale = expert[base + ".codes"].astype(np.int8), expert[base + ".wscale"].astype(np.float32)
                bits = expert_meta["sites"][base]["bits"]
                assert np.abs(codes).max() <= (7 if bits == 4 else 127), base
                body = fq.pack_nibbles(codes) if bits == 4 else codes.view(np.uint8)
                w.add_tensor(t.name, np.ascontiguousarray(body), raw_shape=[codes.shape[0], body.shape[1]],
                             raw_dtype=gguf.GGMLQuantizationType.I8)
                w.add_tensor(base + ".wscale", np.ascontiguousarray(wscale), raw_shape=[codes.shape[0]],
                             raw_dtype=gguf.GGMLQuantizationType.F32)
                n_sites += 1
                continue
            if base in expert:   # attn_norm / ffn_norm: folded, padded gamma, F32
                w.add_tensor(t.name, np.ascontiguousarray(expert[base], dtype=np.float32),
                             raw_dtype=gguf.GGMLQuantizationType.F32)
                continue
        if NORM.match(t.name):
            gv = folded_g[t.name]
            if args.llm_pad:
                gv = np.pad(gv * np.float32(np.sqrt(960.0 / args.llm_pad)), (0, args.llm_pad - 960))
                w.add_tensor(t.name, np.ascontiguousarray(gv, dtype=np.float32), raw_dtype=gguf.GGMLQuantizationType.F32)
                continue
            assert t.tensor_type == gguf.GGMLQuantizationType.BF16, (t.name, t.tensor_type)
            w.add_tensor(t.name, bf16_bits(gv), raw_shape=list(gv.shape), raw_dtype=gguf.GGMLQuantizationType.BF16)
            continue
        data = np.ascontiguousarray(t.data)
        if t.tensor_type == gguf.GGMLQuantizationType.BF16:
            data = data.view(np.uint16)
        elif t.tensor_type == gguf.GGMLQuantizationType.F32:
            data = data.astype(np.float32, copy=False)
        w.add_tensor(t.name, data, raw_dtype=t.tensor_type)

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    assert n_sites == 7 * n_layers + (len(expert_meta["sites"]) if expert is not None else 0), n_sites
    if args.deq_out is not None:
        d = gguf.GGUFWriter(str(args.deq_out), arch)
        for name, f in r.fields.items():
            if name in meta:
                continue
            if f.types and f.types[0] == gguf.GGUFValueType.ARRAY:
                d.add_array(name, f.contents())
            else:
                d.add_key_value(name, f.contents(), f.types[0])
        for t in r.tensors:
            if t.name in deq_tensors:
                v = deq_tensors[t.name]
            elif t.name in folded_g:
                v = folded_g[t.name]
            else:
                data = np.ascontiguousarray(t.data)
                data = data.view(np.uint16) if t.tensor_type == gguf.GGMLQuantizationType.BF16 else data
                d.add_tensor(t.name, data, raw_dtype=t.tensor_type)
                continue
            d.add_tensor(t.name, bf16_bits(v), raw_shape=list(v.shape), raw_dtype=gguf.GGMLQuantizationType.BF16)
        d.write_header_to_file()
        d.write_kv_data_to_file()
        d.write_tensors_to_file()
        d.close()
    info = {"out": str(args.dst), "scheme": scheme, "site_bits": site_bits, "sites": n_sites,
            "weight_rel_err_mean": float(np.mean(stats)), "weight_rel_err_max": float(np.max(stats)),
            "bytes": args.dst.stat().st_size}
    args.dst.with_suffix(".export.json").write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps(info, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
