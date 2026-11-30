# Action deviation on all 3 tasks (2026-11-27)

Episode 0 of each task, 20 frames, noise seed 42, vs bf16 reference (default flags). Arm = mean/max over 5 joints in degrees; grip on the 0-100 scale. Script: `eval_tasks.py`. `vit_sq3t` = FQ W8A8 for VLM + expert + vision, vision calibrated on 3 tasks (`calib_vision_3t.py`).

| variant | task1 arm mean ° | task1 arm max ° | task1 grip | task2 arm mean ° | task2 arm max ° | task2 grip | task3 arm mean ° | task3 arm max ° | task3 grip |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| noise_seed43 | 1.078 | 8.50 | 0.519 | 1.334 | 9.21 | 0.460 | 1.328 | 13.12 | 0.591 |
| bf16_robotflags | 0.032 | 0.50 | 0.019 | 0.035 | 0.25 | 0.014 | 0.034 | 0.26 | 0.014 |
| q8_0 | 0.107 | 0.50 | 0.048 | 0.149 | 1.27 | 0.065 | 0.111 | 0.53 | 0.048 |
| fq_w8a8 | 0.145 | 1.27 | 0.090 | 0.158 | 0.83 | 0.068 | 0.168 | 1.17 | 0.085 |
| fq_vit_w8a8 | 0.187 | 1.37 | 0.084 | 0.204 | 3.05 | 0.083 | 0.205 | 2.00 | 0.094 |
| vit_sq3t | 0.134 | 2.12 | 0.079 | 0.187 | 0.88 | 0.063 | 0.240 | 2.24 | 0.061 |

Latency (vla-bench, 2 views 512x512, 48 tokens, --flash-attn 1 --mm-prec default, 30 reps):

```
bf16_stock: min 74.0 ms  mean 75.4 ms  p50 75.5 ms  p90 76.1 ms  vision 44.1 ms  (2 views, 512x512, 48 tokens, 30 reps)
q8_0: min 74.6 ms  mean 75.6 ms  p50 75.6 ms  p90 76.3 ms  vision 44.2 ms  (2 views, 512x512, 48 tokens, 30 reps)
fq_w8a8: min 54.6 ms  mean 55.9 ms  p50 55.8 ms  p90 56.5 ms  vision 31.0 ms  (2 views, 512x512, 48 tokens, 30 reps)
vit_sq3t: min 47.7 ms  mean 48.6 ms  p50 48.6 ms  p90 49.2 ms  vision 23.8 ms  (2 views, 512x512, 48 tokens, 30 reps)
w4a8_vit_sq3t: min 47.4 ms  mean 48.3 ms  p50 48.3 ms  p90 48.9 ms  vision 23.7 ms  (2 views, 512x512, 48 tokens, 30 reps)
```
