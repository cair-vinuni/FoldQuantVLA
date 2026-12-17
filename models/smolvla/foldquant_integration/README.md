# FoldQuant on SmolVLA (deployed through vla.cpp)

This folder applies FoldQuant to [SmolVLA](https://huggingface.co/lerobot/smolvla_base)
(SmolVLM2-500M backbone + action expert, ~450M parameters) and writes a calibrated
FoldQuant GGUF that runs on [vla.cpp](https://github.com/VinRobotics/vla.cpp)'s integer
kernels. Unlike the GR00T and π₀.₅ adapters in this repo, there is no TensorRT engine:
calibration runs in PyTorch (lerobot), and the runtime is vla.cpp.

Discussion: [cair-vinuni/FoldQuantVLA#3](https://github.com/cair-vinuni/FoldQuantVLA/issues/3).
Full evaluation: [VinRobotics/vla.cpp#89](https://github.com/VinRobotics/vla.cpp/issues/89).

## What is quantized

| module | sites | recipe |
|---|--:|---|
| VLM (16 text-decoder layers, width 960) | 112 | FoldQuant LLM recipe: SmoothQuant α = 0.4 folded into the RMSNorm gains (`compute_sq_scales_llm`, `apply_sq_fold`), block Hadamard 64, per-row INT8 weights, per-token INT8 activations |
| action expert (16 layers, width 720) | 112 | same recipe; the residual stream is padded 720 → 768 so K and N are multiples of 64 (exact: gain × √(D/P), eps × D/P, zero output rows for o/down) |
| vision encoder (12 SigLIP layers) + connector | 73 | extension: SmoothQuant folded into LayerNorm γ **and** β for q/k/v and fc1; a runtime activation scale (`.ascale`) for fc2 (after GELU) and the connector (after pixel shuffle); Hadamard 64; per-row INT8 weights |

The 4-bit variants use GPTQ (`foldquant.llm_gptq`) with o/down kept at INT8; the VLM
residual is then padded 960 → 1024 because the INT4 kernel needs K % 256 == 0.

## Results (SO-101 3-task checkpoint, RTX 3060 Laptop)

Mean action error over the 5 arm joints, in degrees, vs the reference: the bf16 model with
default flags and fixed noise (seed 42), 20 frames of episode 0 per task. Every row below
runs with `--flash-attn 1 --mm-prec default`. Latency is measured on a single unified
`vla-bench` binary (2 views 512×512, 48 tokens, 30 repetitions × 3 interleaved rounds,
RTX 3060 Laptop) with the fused-FA vision runtime optimization enabled:

| model | task 1 | task 2 | task 3 | latency (same binary) | file |
|---|--:|--:|--:|--:|--:|
| noise floor (bf16, noise seed 43 instead of 42) | 1.08° | 1.33° | 1.33° | | |
| bf16 (old vision path, no fused-FA) | | | | 74.7 ms | 815 MB |
| bf16 | 0.03° | 0.03° | 0.03° | 61.9 ms | 815 MB |
| stock Q8_0 | 0.11° | 0.15° | 0.11° | 62.3 ms | 657 MB |
| FoldQuant W8A8, VLM + expert (vision float) | 0.15° | 0.16° | 0.17° | 55.3 ms | 574 MB |
| FoldQuant W8A8, whole model, vision calibrated on task 1 | 0.19° | 0.20° | 0.20° | | 478 MB |
| **FoldQuant W8A8, whole model, vision calibrated on 3 tasks** | **0.13°** | **0.19°** | **0.24°** | **48.1 ms (−22%)** | **478 MB** |
| FoldQuant W4A8 (GPTQ, o/down 8-bit) + vision W8A8 | 0.86° | 1.32° | 1.21° | 48.3 ms | 390 MB |

On the same binary and runtime, FoldQuant W8A8 reduces SO-101 latency by **22%** (61.9 → 48.1 ms;
quantizing vision accounts for 7.2 ms, 30.9 → 23.9 ms). An earlier −36% figure (75.4 → 48.6 ms)
combined quantization with the separate fused-FA vision runtime optimization (−17%, 74.7 → 61.9 ms).
The bf16 row is not 0 because it uses the faster flags; the flags alone move the actions by
0.03°. W4A8 is no faster than W8A8 here (the 4-bit codes are widened to INT8 at load time,
since vla.cpp has no W4A8 CUDA kernel) and its error is close to the noise floor, so W8A8 is
the recommended scheme.

On the real SO-101 arm (5 trials per task, sync mode) the full W8A8 model matches the
original unquantized SmolVLA: 3/5 on task 1 and 0/5 on both drawer tasks, for both models.
Records: per-task action error in [`results/smolvla/w8a8/verify.json`](../../../results/smolvla/w8a8/verify.json),
initial single-run latency record in [`results/smolvla/benchmark.json`](../../../results/smolvla/benchmark.json), vision calibration
statistics in [`results/smolvla/w8a8/calib_vision_3t.json`](../../../results/smolvla/w8a8/calib_vision_3t.json).

On the robot, the server logged a median of about 94–135 ms per request (sync mode) vs
48.1 ms in `vla-bench`. The most likely cause is the laptop GPU lowering its clocks while
idle between requests, so the speed-up is not yet visible on the robot.

## LIBERO evaluation (protocol P3, 95% CI)

Evaluated `HuggingFaceVLA/smolvla_libero` through vla.cpp's LIBERO client (`4 suites × 10 tasks × 20 episodes = 800 episodes` per config; simulator seed 7, 10 no-op steps, `n_action_steps=1`). All three configs ran on the same `vla-server` binary with `--flash-attn 1 --mm-prec default --warmup 0`. Deviations from P3: vla.cpp's client caps episodes at 500 steps (P3 uses 520) and server flow-matching noise is unpinned (clock-seeded RNG).

| Config | Spatial | Object | Goal | Long (`libero_10`) | All (800 ep, Wilson 95% CI) | Latency (same binary) | File |
|---|--:|--:|--:|--:|--:|--:|--:|
| bf16 | 76.0% | 90.0% | 79.0% | 39.0% | **71.0%** `[67.8, 74.0]` | 79.7 ms | 1126 MB |
| FoldQuant W8A8, VLM + expert | 79.0% | 92.0% | 77.0% | 39.5% | **71.9%** `[68.7, 74.9]` | 72.9 ms | 717 MB (−36%) |
| FoldQuant W8A8, whole model (+ vision) | 74.0% | 88.5% | 74.5% | 39.5% | **69.1%** `[65.8, 72.2]` | 64.9 ms (−19%) | 620 MB (−45%) |

Paired episode-by-episode comparison on the same 800 initial states (95% CI from per-episode differences; two-sided exact McNemar `p`; task-clustered bootstrap over 10,000 resamples for cross-check):

| Pair | only first | only second | diff (95% CI, pp) | McNemar `p` | task-bootstrap 95% CI |
|---|--:|--:|--:|--:|--:|
| bf16 vs W8A8 VLM + expert | 87 | 94 | **+0.9 [−2.4, +4.2]** | 0.66 | `[−1.9, +3.5]` |
| bf16 vs W8A8 whole model | 112 | 97 | **−1.9 [−5.4, +1.7]** | 0.33 | `[−4.9, +1.1]` |
| W8A8 VLM + expert vs whole model | 111 | 89 | −2.8 [−6.2, +0.7] | 0.14 | — |

- Every per-suite and overall 95% CI contains `0`: there is no statistically significant SR drop for either W8A8 variant.
- Because server noise is unpinned, 181–209 of 800 paired episodes flip outcome in both directions, so random-noise runs only bound a potential drop at ~2.4 pp (VLM + expert) and ~5.4 pp (whole model); isolating a ~2 pp vision effect directly would require pinned-noise (`VLA_FIXED_NOISE_SEED`) runs.
- Offline on 20 held-out LIBERO training frames, normalized action error is `0.015` (VLM + expert) and `0.017` (whole model), ~20× smaller than the bf16 seed-noise floor (`0.340`). Successful episodes finish in nearly identical step counts (median 131 / 131 / 134).

## Design notes

**Where the drop comes from.** Before writing integer files, the whole model was
fake-quantized in PyTorch (fp32) and compared with bf16 on 20 task-1 frames:

| scheme (whole model) | mean arm error | notes |
|---|--:|---|
| W8A8, plain round-to-nearest | 0.43° | mostly from **activation** outliers in vision and the VLM |
| W8A8 + SmoothQuant + Hadamard | 0.13° | almost no drop: the scheme used here |
| W4A4 + SmoothQuant + Hadamard (RTN) | 3.65° | VLM ~55% (layers 0–3), vision ~36% (spread, layer 0 worst), expert ~7% |

The largest activation outliers (max/RMS) are at the connector (15.5), vision fc2 (15.2)
and VLM down (13.0); the Hadamard rotation removes most of the rounding error there.

**Why vision needs more than the LLM recipe.** SigLIP uses LayerNorm (γ and β), so the
SmoothQuant vector is folded into both. fc2 (after GELU) and the connector (after pixel
shuffle) have no norm in front of them, so their vector is applied at runtime (`.ascale`).
Vision W8A8 adds about 0.03° over float vision. Without SmoothQuant (rotation + RTN only)
the max error is 1.57°; with SmoothQuant + `ascale` it is 0.97°. Keeping layer 0 or the
connector in float gave no clear improvement.

**Calibration on all 3 tasks.** Vision was first calibrated on task 1 only (mean error
0.19° / 0.20° / 0.21°, max up to 3.05° on task 2). Recalibrating on episode 1 of all three
tasks (`calib_vision_3t.py`) gives 0.13° / 0.19° / 0.24°, with the max at or below 2.24°
on every task; this is the variant in the results table.

## Requirements

- This repo installed (`pip install -e .`), plus `lerobot` with SmolVLA support and `num2words` (required by SmolVLM2's tokenizer).
- A vla.cpp checkout with the SmolVLA FoldQuant runtime, built with CUDA
  (`VLA_CPP_DIR`). This runtime is not upstream yet; it is on the
  [`research/smolvla-fq-runtime`](https://github.com/hientran-ai/vla.cpp/tree/research/smolvla-fq-runtime)
  branch of a vla.cpp fork. The exporters import its `scripts/foldquant_ref.py` and
  `scripts/quantize_gguf.py` and the `gguf` Python package.
- For `eval_tasks.py`: the vla.cpp LeRobot client package (`lerobot.vla_cpp`, `VlaCppClient`).
  It is not published yet, so the evaluation step cannot be reproduced without it;
  calibration and export do not need it.
- The SmolVLA checkpoint (lerobot format) and episodes 0–1 of the three SO-101 datasets
  listed in [`paths.py`](paths.py).

All paths are set through environment variables, documented in [`paths.py`](paths.py):

```bash
export SMOLVLA_CKPT=/path/to/smolvla_so101_left_arm_3tasks
export SMOLVLA_DATA_T1=/path/to/task1 SMOLVLA_DATA_T2=/path/to/task2 SMOLVLA_DATA_T3=/path/to/task3
export VLA_CPP_DIR=/path/to/vla.cpp
export SMOLVLA_OUT=outputs/smolvla
```

## Pipeline (W8A8, VLM + expert + vision)

Run from this folder. Calibration runs on CPU.

```bash
# 0. float GGUF from the lerobot checkpoint (vla.cpp)
python $VLA_CPP_DIR/scripts/convert_smolvla_to_gguf.py --ckpt $SMOLVLA_CKPT --out smolvla-bf16.gguf

# 1. calibration
python calib_sq.py                   # VLM SmoothQuant vectors -> $SMOLVLA_OUT/sq_scales_vlm.npz
python calib_expert.py --wbits 8     # expert codes, padded 720->768 -> expert_codes_w8.npz
python calib_vision_3t.py            # vision / connector vectors -> calib_vision_3t.npz

# 2. export
python export_fq_gguf.py --in smolvla-bf16.gguf --out smolvla-fq-w8a8.gguf \
    --expert $SMOLVLA_OUT/expert_codes_w8.npz --llm-pad 1024
python export_vision_fq.py --in smolvla-fq-w8a8.gguf --out smolvla-fq-w8a8-vit.gguf \
    --calib $SMOLVLA_OUT/calib_vision_3t.npz

# 3. offline check vs bf16 on the 3 tasks (no robot)
python eval_tasks.py --ref smolvla-bf16.gguf --add fq_w8a8_vit=smolvla-fq-w8a8-vit.gguf
```

4-bit variants: `calib_gptq.py --wbits 4 --site-bits o:8,down:8` and
`calib_expert.py --wbits 4`, then `export_fq_gguf.py --wbits 4 --site-bits o:8,down:8
--codes <gptq npz> --llm-pad 1024 --expert expert_codes_w4_o8_down8_xkv8.npz`.

## Files

| file | role |
|---|---|
| `paths.py` | checkpoint, dataset, vla.cpp and output locations (environment variables) |
| `load_policy.py` | load the lerobot SmolVLA policy on CPU |
| `vlm_fakequant.py` | shared loaders and `run()`; standalone, a fake-quant scheme sweep on the VLM |
| `calib_sq.py` | VLM SmoothQuant vectors |
| `calib_gptq.py` | GPTQ codes for the 4-bit VLM sites |
| `calib_expert.py` | action expert: SmoothQuant fold, padding, GPTQ/RTN codes |
| `calib_vision_3t.py` | vision encoder + connector SmoothQuant / activation-scale vectors |
| `export_fq_gguf.py` | write the FoldQuant GGUF (VLM + expert) |
| `export_vision_fq.py` | add the vision sites to that GGUF |
| `eval_tasks.py`, `replay_client.py` | replay recorded frames through vla-server and compare with bf16 |

## Limitations

- The GGUF keys for padding, per-site expert widths and vision sites
  (`smolvla.quant.llm_pad_to`, `action_pad_to`, `action_site_bits`, `vision_*`) are
  SmolVLA extensions that are not yet part of vla.cpp's `docs/QUANTIZATION.md`.
- The export writes a GGUF directly, not FoldQuantVLA's quantized checkpoint format.
- Offline error is measured on 20 frames per task; the robot trial is one session with
  5 trials per task, sync mode only.
- The numbers above come from the original research versions of these scripts; the
  cleaned-up versions here have been byte-compiled but not yet re-run end to end.
