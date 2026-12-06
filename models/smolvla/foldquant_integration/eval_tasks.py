# Copyright (c) 2026 The FoldQuant Authors.
# Licensed under the Apache License, Version 2.0; see LICENSE.

"""Action deviation of the SO-101 GGUFs on all 3 tasks (open-loop replay, no robot).

For each task: episode 0, 20 frames spread over the whole episode, fixed noise seed 42,
through the vla.cpp LeRobot client (replay_client.py) and vla-server. No robot is used.
Reference = the bf16 GGUF with default flags. Noise floor = the same GGUF with seed 43
instead of 42. Every other variant runs with the robot flags (--flash-attn 1 --mm-prec default).

    python eval_tasks.py --ref smolvla-3tasks-bf16.gguf \
        --add q8_0=smolvla-3tasks-q8_0.gguf --add fq_w8a8_vit=smolvla-3tasks-fq-w8a8-vit.gguf
    python eval_tasks.py --summarize   # rebuild the table from saved runs

vla-server must be built from a vla.cpp tree with the SmolVLA FoldQuant runtime (VLA_SERVER /
VLA_CPP_DIR in paths.py). The client needs the `lerobot.vla_cpp` package.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from paths import CKPT, OUT as OUT_ROOT, TASKS, TOKENIZER, VLA_SERVER

HERE = Path(__file__).resolve().parent
OUT = OUT_ROOT / "task_eval"
STATS = CKPT / "policy_postprocessor_step_0_unnormalizer_processor.safetensors"
ADDR = "tcp://127.0.0.1:15555"
ROBOT = ["--flash-attn", "1", "--mm-prec", "default"]
VARIANTS = {}  # label: (gguf, flags, seed); filled in main()
STEPS = 20


def run(task, label):
    repo, rev, root, n = TASKS[task]
    gguf, flags, seed = VARIANTS[label]
    folder = OUT / task / label
    if (folder / "replay/actions.npz").exists():
        print(f"[skip] {task}/{label}", flush=True)
        return
    folder.mkdir(parents=True, exist_ok=True)
    stride = n // STEPS
    cmd = [str(VLA_SERVER), "--warmup", "0", "--bind", ADDR, *flags, str(gguf)]
    (folder / "cmd.json").write_text(json.dumps({"server": cmd, "stride": stride, "seed": seed}, indent=2) + "\n")
    logpath = folder / "server.log"
    with logpath.open("w") as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    try:
        deadline = time.monotonic() + 120
        while "ready." not in logpath.read_text():
            if proc.poll() is not None:
                raise RuntimeError(f"server exited: {logpath}")
            if time.monotonic() > deadline:
                raise TimeoutError("server readiness timeout")
            time.sleep(0.2)
        t0 = time.time()
        with (folder / "client.log").open("w") as client_log:
            subprocess.run([sys.executable, str(HERE / "replay_client.py"),
                            "--server-address", ADDR, "--repo-id", repo, "--revision", rev, "--root", str(root),
                            "--tokenizer", TOKENIZER, "--steps", str(STEPS), "--stride", str(stride),
                            "--seed", str(seed), "--out", str(folder / "replay")],
                           env=dict(os.environ), stdout=client_log, stderr=subprocess.STDOUT, check=True, timeout=900)
        print(f"[done] {task}/{label} {time.time() - t0:.0f}s", flush=True)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def metrics(q, b, mean, std):
    assert np.array_equal(b["states"], q["states"]), "state mismatch: not the same frames"
    p, r = q["predicted"], b["predicted"]
    assert p.shape == r.shape and np.isfinite(p).all()
    pn, rn = ((p - mean) / std).reshape(len(p), -1), ((r - mean) / std).reshape(len(r), -1)
    cos = (pn * rn).sum(1) / np.linalg.norm(pn, axis=1) / np.linalg.norm(rn, axis=1)
    d = np.abs(p - r)
    return {"cos_min": float(cos.min()), "arm_mean": float(d[:, :, :5].mean()),
            "arm_max": float(d[:, :, :5].max()), "grip_mean": float(d[:, :, 5].mean())}


def summarize():
    from safetensors.numpy import load_file
    st = load_file(str(STATS))
    mean, std = st["action.mean"], st["action.std"]
    rows = {}
    for task in TASKS:
        ref = OUT / task / "ref_bf16/replay/actions.npz"
        if not ref.exists():
            continue
        b = np.load(ref)
        labels = list(VARIANTS) + sorted({p.parent.parent.name for p in (OUT / task).glob("*/replay/actions.npz")} - set(VARIANTS))
        for label in labels:
            f = OUT / task / label / "replay/actions.npz"
            if label != "ref_bf16" and f.exists():
                rows.setdefault(label, {})[task] = metrics(np.load(f), b, mean, std)
    lines = ["| variant | " + " | ".join(f"{t} arm mean ° | {t} arm max ° | {t} grip" for t in TASKS) + " |",
             "|---|" + "--:|" * (3 * len(TASKS))]
    for label, per in rows.items():
        cells = []
        for t in TASKS:
            m = per.get(t)
            cells += [f"{m['arm_mean']:.3f}", f"{m['arm_max']:.2f}", f"{m['grip_mean']:.3f}"] if m else ["", "", ""]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "table.json").write_text(json.dumps(rows, indent=2) + "\n")
    (OUT / "table.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", type=Path, help="bf16 GGUF: reference (seed 42) and noise floor (seed 43)")
    ap.add_argument("--add", action="append", default=[], metavar="LABEL=GGUF",
                    help="variant to compare, run with the robot flags (repeatable)")
    ap.add_argument("--summarize", action="store_true", help="only rebuild the table from saved runs")
    args = ap.parse_args()
    if args.ref:
        ref = args.ref.expanduser().resolve()
        VARIANTS["ref_bf16"] = (ref, [], 42)
        VARIANTS["noise_seed43"] = (ref, [], 43)
    for spec in args.add:
        label, path = spec.split("=", 1)
        VARIANTS[label] = (Path(path).expanduser().resolve(), ROBOT, 42)
    if not args.summarize:
        if not args.ref and not (OUT / "task1" / "ref_bf16").exists():
            ap.error("--ref is required for the first run")
        for task in TASKS:
            for label in VARIANTS:
                run(task, label)
    summarize()


if __name__ == "__main__":
    main()
