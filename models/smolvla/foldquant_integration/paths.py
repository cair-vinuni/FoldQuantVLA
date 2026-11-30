# Copyright (c) 2026 The FoldQuant Authors.
# Licensed under the Apache License, Version 2.0; see LICENSE.

"""Local paths and datasets for the SmolVLA FoldQuant scripts.

Every path can be overridden with an environment variable, so the scripts run
unchanged on any machine:

  SMOLVLA_CKPT       lerobot SmolVLA checkpoint directory (config.json, model.safetensors,
                     policy_*processor* files)
  SMOLVLA_DATA_T1..3 LeRobot dataset roots for the three SO-101 tasks (episodes 0 and 1:
                     episode 0 is the evaluation set, episode 1 the vision calibration set)
  SMOLVLA_TOKENIZER  SmolVLM2 tokenizer (Hugging Face id or local directory)
  SMOLVLA_OUT        where calibration results and evaluation runs are written
  VLA_CPP_DIR        vla.cpp checkout; the exporters import its scripts/ (foldquant_ref.py,
                     quantize_gguf.py) and the evaluation runs its vla-server
"""
import os
from pathlib import Path


def _path(var: str, default: str) -> Path:
    return Path(os.environ.get(var, default)).expanduser()


CKPT = _path("SMOLVLA_CKPT", "checkpoints/smolvla_so101_left_arm_3tasks")
TOKENIZER = os.environ.get("SMOLVLA_TOKENIZER", "HuggingFaceTB/SmolVLM2-500M-Instruct")
OUT = _path("SMOLVLA_OUT", "outputs/smolvla")
VLA_CPP = _path("VLA_CPP_DIR", "../vla.cpp")
VLA_SERVER = _path("VLA_SERVER", str(VLA_CPP / "build-cuda" / "vla-server"))

# SO-101 left-arm tasks: (Hugging Face dataset id, revision, local root, episode-0 length)
TASKS = {
    "task1": ("hungho77/so101-left_arm_task_red_cube_out_of_pot_into_the_orange_hollow_cube",
              "3eab5b85634d5dcd7c3d870560feebf25c4e3750", _path("SMOLVLA_DATA_T1", "data/so101-task1"), 697),
    "task2": ("hungho77/so101-left_arm_task_drawer_placing_red_squre_block",
              "1bf3312f3fd1f95604a6361b778013543f158619", _path("SMOLVLA_DATA_T2", "data/so101-task2"), 1196),
    "task3": ("hungho77/so101_left_arm_open_drawer_pick_red_cube_stack_on_blue_cube",
              "16943465b231465b0261dd515bed68382ee84c1f", _path("SMOLVLA_DATA_T3", "data/so101-task3"), 852),
}


def vla_cpp_scripts() -> Path:
    """Put vla.cpp's scripts/ on sys.path (foldquant_ref, quantize_gguf) and return it."""
    import sys

    scripts = VLA_CPP / "scripts"
    if not (scripts / "foldquant_ref.py").exists():
        raise SystemExit(f"vla.cpp scripts not found at {scripts}; set VLA_CPP_DIR to a vla.cpp checkout")
    sys.path.insert(0, str(scripts))
    return scripts
