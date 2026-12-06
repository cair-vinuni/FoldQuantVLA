# Copyright (c) 2026 The FoldQuant Authors.
# Licensed under the Apache License, Version 2.0; see LICENSE.

"""Load the SO-101 SmolVLA checkpoint into PyTorch (CPU, float32) for offline experiments.

Run from this folder (prints the layer counts as a smoke test):
  SMOLVLA_CKPT=<checkpoint dir> python load_policy.py
"""
import json
from pathlib import Path

from paths import CKPT


def load_policy(ckpt: Path = CKPT, device: str = "cpu"):
    import draccus
    from safetensors.torch import load_file
    from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    cfg = json.loads((ckpt / "config.json").read_text())
    cfg.pop("type")
    cfg.pop("prune_vlm_layers", None)  # empty in this checkpoint; unknown to this lerobot version
    cfg["load_vlm_weights"] = False  # every weight comes from model.safetensors below
    cfg["device"] = device
    policy = SmolVLAPolicy(draccus.decode(SmolVLAConfig, cfg))
    missing, unexpected = policy.load_state_dict(load_file(ckpt / "model.safetensors"), strict=False)
    if unexpected or [k for k in missing if "rtc" not in k]:
        raise RuntimeError(f"state dict mismatch: missing={missing[:5]} unexpected={unexpected[:5]}")
    return policy.to(device).eval()


if __name__ == "__main__":
    import torch

    p = load_policy()
    m = p.model.vlm_with_expert
    vlm = m.get_vlm_model().text_model
    lin = lambda mod: sum(isinstance(x, torch.nn.Linear) for x in mod.modules())
    print("VLM layers:", len(vlm.layers), "| expert layers:", len(m.lm_expert.layers))
    print("VLM layer parts:", [n for n, _ in vlm.layers[0].named_children()])
    print("Linear layers -> VLM:", lin(vlm), "expert:", lin(m.lm_expert), "vision:", lin(m.get_vlm_model().vision_model))
    print("params: %.0f M" % (sum(x.numel() for x in p.parameters()) / 1e6))
