# Copyright (c) 2026 The FoldQuant Authors.
# Licensed under the Apache License, Version 2.0; see LICENSE.

"""Add FoldQuant vision sites (SigLIP encoder + connector) to a SmolVLA FoldQuant GGUF.

Input: a SmolVLA GGUF whose VLM/expert are already FoldQuant (export_fq_gguf.py), vision float.
Per SigLIP layer i (all in fp32):
  qkv  SmoothQuant folded into LayerNorm1: ln1.w /= s, ln1.b /= s, W_{q,k,v}[:, c] *= s[c]
  fc1  SmoothQuant folded into LayerNorm2: ln2.w /= s, ln2.b /= s, W_fc1[:, c] *= s[c]
  o    rotation only
  fc2  runtime ascale a (GELU output): W_fc2[:, c] *= a[c], `.ascale` = a
and the connector mm.fc (pixel-shuffled input): runtime ascale. Then every site
W' = W . H64^T and per-row symmetric RTN (or GPTQ codes from --codes). Without --calib
every s / a is 1 (plain rotation + RTN: the speed spike).

    VLA_CPP_DIR=<vla.cpp checkout> python export_vision_fq.py \
        --in smolvla-3tasks-fq-w8a8.gguf --out smolvla-3tasks-fq-w8a8-vit.gguf \
        --calib $SMOLVLA_OUT/calib_vision_3t.npz
The vision sites need the SmolVLA FoldQuant runtime in vla.cpp (smolvla.quant.vision_* keys).
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

from paths import vla_cpp_scripts

vla_cpp_scripts()
import gguf  # noqa: E402
import foldquant_ref as fq  # noqa: E402
from quantize_gguf import to_f32  # noqa: E402

SITE = re.compile(r"^vit\.blk\.(\d+)\.(attn_q|attn_k|attn_v|attn_o|fc1|fc2)\.weight$")
LN = re.compile(r"^vit\.blk\.(\d+)\.(ln1|ln2)\.(weight|bias)$")
ROT = 64


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in", dest="src", required=True, type=Path)
    ap.add_argument("--out", dest="dst", required=True, type=Path)
    ap.add_argument("--calib", type=Path, default=None, help="npz from calib_vision_3t.py (SmoothQuant / ascale vectors)")
    ap.add_argument("--codes", type=Path, default=None, help="optional npz with GPTQ codes: <site>.codes/.wscale")
    ap.add_argument("--wbits", type=int, default=8, choices=(8, 4))
    ap.add_argument("--abits", type=int, default=8, choices=(8, 4))
    ap.add_argument("--site-bits", default="", help='e.g. "fc2:8,mm:8,L0:8" (per kind or per layer)')
    ap.add_argument("--no-connector", action="store_true", help="leave mm.fc float")
    ap.add_argument("--float-layers", default="", help='vision layers kept float, e.g. "0,5"')
    args = ap.parse_args()

    cal = dict(np.load(args.calib)) if args.calib else {}
    codes_npz = dict(np.load(args.codes)) if args.codes else None
    over = dict(p.split(":") for p in filter(None, args.site_bits.split(",")))

    def bits_for(layer, kind):
        for key in (f"L{layer}" if layer is not None else None, kind):
            if key and key in over:
                return int(over[key])
        return args.wbits

    r = gguf.GGUFReader(str(args.src))
    assert r.fields["general.architecture"].contents() == "smolvla"
    tens = {t.name: t for t in r.tensors}
    n_layers = sum(1 for n in tens if SITE.match(n) and n.endswith("attn_q.weight"))
    one = lambda n: np.ones(n, np.float32)  # noqa: E731

    float_layers = {int(x) for x in args.float_layers.split(",") if x.strip()}
    w_new, ln_new, asc = {}, {}, {}
    for i in range(n_layers):
        if i in float_layers:
            continue
        f = lambda n: to_f32(tens[f"vit.blk.{i}.{n}"]).astype(np.float32).copy()  # noqa: E731
        s_qkv = cal.get(f"L{i}_qkv", one(768)).astype(np.float32)
        s_fc1 = cal.get(f"L{i}_fc1", one(768)).astype(np.float32)
        a_fc2 = cal.get(f"L{i}_fc2", None)
        ln_new[f"vit.blk.{i}.ln1.weight"] = f("ln1.weight") / s_qkv
        ln_new[f"vit.blk.{i}.ln1.bias"] = f("ln1.bias") / s_qkv
        ln_new[f"vit.blk.{i}.ln2.weight"] = f("ln2.weight") / s_fc1
        ln_new[f"vit.blk.{i}.ln2.bias"] = f("ln2.bias") / s_fc1
        for p in ("attn_q", "attn_k", "attn_v"):
            w_new[f"vit.blk.{i}.{p}.weight"] = f(f"{p}.weight") * s_qkv[None, :]
        w_new[f"vit.blk.{i}.attn_o.weight"] = f("attn_o.weight")
        w_new[f"vit.blk.{i}.fc1.weight"] = f("fc1.weight") * s_fc1[None, :]
        w2 = f("fc2.weight")
        if a_fc2 is not None:
            a_fc2 = a_fc2.astype(np.float32)
            w2 = w2 * a_fc2[None, :]
            asc[f"vit.blk.{i}.fc2"] = a_fc2
        w_new[f"vit.blk.{i}.fc2.weight"] = w2
    if not args.no_connector:
        wm = to_f32(tens["mm.fc.weight"]).astype(np.float32).copy()
        a = cal.get("conn", None)
        if a is not None:
            a = a.astype(np.float32)
            wm = wm * a[None, :]
            asc["mm.fc"] = a
        w_new["mm.fc.weight"] = wm

    w = gguf.GGUFWriter(str(args.dst), "smolvla")
    skip = {"GGUF.version", "GGUF.tensor_count", "GGUF.kv_count", "general.architecture"}
    for name, fld in r.fields.items():
        if name in skip:
            continue
        if name == "smolvla.quant.provenance":
            w.add_string(name, fld.contents() + f"; vision {args.dst.name} from export_vision_fq.py"
                         + (f" calib {args.calib.name}" if args.calib else " (RTN, no SmoothQuant)"))
            continue
        if fld.types and fld.types[0] == gguf.GGUFValueType.ARRAY:
            w.add_array(name, fld.contents())
        else:
            w.add_key_value(name, fld.contents(), fld.types[0])
    tag = {(8, 8): "w8a8", (4, 8): "w4a8", (4, 4): "w4a4"}[(args.wbits, args.abits)]
    w.add_string("smolvla.quant.vision_scheme", tag + ("_sr" if args.calib else "_r") + ("g" if args.codes else "")
                 + ("" if args.no_connector else "+connector"))
    w.add_uint32("smolvla.quant.vision_weight_bits", args.wbits)
    w.add_uint32("smolvla.quant.vision_act_bits", args.abits)
    w.add_uint32("smolvla.quant.vision_rot_block_size", ROT)
    w.add_string("smolvla.quant.vision_site_bits", args.site_bits)
    w.add_string("smolvla.quant.vision_float_layers", args.float_layers)

    stats, n_sites, used_bits = [], 0, {}
    for t in r.tensors:
        if t.name in w_new:
            wf = w_new[t.name]
            n_out, k_in = wf.shape
            m = SITE.match(t.name)
            layer, kind = (int(m.group(1)), m.group(2)) if m else (None, "mm")
            kind_key = {"attn_q": "qkv", "attn_k": "qkv", "attn_v": "qkv", "attn_o": "o"}.get(kind, kind)
            bits = bits_for(layer, kind_key)
            bs = fq.rotation_block_for(k_in, ROT)
            rot = fq.fold_weight(wf, bs)
            base = t.name[:-len(".weight")]
            if codes_npz is not None and base + ".codes" in codes_npz:
                codes = codes_npz[base + ".codes"].astype(np.int8)
                wscale = codes_npz[base + ".wscale"].astype(np.float32)
                assert codes.shape == rot.shape and np.abs(codes).max() <= (7 if bits == 4 else 127), base
            else:
                codes, wscale = fq.weight_quant_per_row(rot, bits)
            stats.append(float(np.linalg.norm(codes.astype(np.float32) * wscale[:, None] - rot) / np.linalg.norm(rot)))
            body = fq.pack_nibbles(codes) if bits == 4 else codes.view(np.uint8)
            w.add_tensor(t.name, np.ascontiguousarray(body), raw_shape=[n_out, body.shape[1]],
                         raw_dtype=gguf.GGMLQuantizationType.I8)
            w.add_tensor(base + ".wscale", np.ascontiguousarray(wscale), raw_shape=[n_out],
                         raw_dtype=gguf.GGMLQuantizationType.F32)
            if base in asc:
                w.add_tensor(base + ".ascale", np.ascontiguousarray(asc[base]), raw_shape=[k_in],
                             raw_dtype=gguf.GGMLQuantizationType.F32)
            used_bits[base] = bits
            n_sites += 1
            continue
        if t.name in ln_new:
            w.add_tensor(t.name, np.ascontiguousarray(ln_new[t.name], dtype=np.float32),
                         raw_dtype=gguf.GGMLQuantizationType.F32)
            continue
        data = np.ascontiguousarray(t.data)
        if t.tensor_type == gguf.GGMLQuantizationType.BF16:
            data = data.view(np.uint16)
        elif t.tensor_type == gguf.GGMLQuantizationType.F32:
            data = data.astype(np.float32, copy=False)
        w.add_tensor(t.name, data, raw_shape=list(reversed([int(x) for x in t.shape])) if t.tensor_type == gguf.GGMLQuantizationType.I8 else None,
                     raw_dtype=t.tensor_type)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    info = {"out": str(args.dst), "vision_sites": n_sites, "ascale_sites": len(asc),
            "bits": {b: sum(1 for v in used_bits.values() if v == b) for b in (4, 8)},
            "weight_rel_err_mean": float(np.mean(stats)), "weight_rel_err_max": float(np.max(stats)),
            "bytes": args.dst.stat().st_size}
    args.dst.with_suffix(".export.json").write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps(info, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
