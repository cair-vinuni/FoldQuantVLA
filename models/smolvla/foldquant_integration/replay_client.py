# Copyright (c) 2026 The FoldQuant Authors.
# Licensed under the Apache License, Version 2.0; see LICENSE.

"""Replay recorded SO-101 frames through vla-server with the vla.cpp LeRobot client, without robot hardware.

Called by eval_tasks.py; writes actions.npz (predicted chunks + states) and summary.json (round-trip times).

Explicit camera order avoids metadata ordering and excludes depth inputs.
The public task dataset is a source dataset, not the unavailable merged RGB dataset.
"""
import argparse
import json
import os
from pathlib import Path
import time

import numpy as np


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--server-address', default='tcp://127.0.0.1:5555')
    ap.add_argument('--repo-id', required=True)
    ap.add_argument('--revision', required=True)
    ap.add_argument('--root', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--steps', type=int, default=20)
    ap.add_argument('--stride', type=int, default=10)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--tokenizer', default=None, help='Optional local tokenizer directory for offline use')
    args = ap.parse_args()
    if args.steps < 1 or args.stride < 1:
        ap.error('steps and stride must be positive')
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.vla_cpp.client import VlaCppClient

    os.environ['VLA_FIXED_NOISE_SEED'] = str(args.seed)
    dataset = LeRobotDataset(args.repo_id, root=args.root, revision=args.revision,
                             episodes=[0], video_backend='pyav')
    cameras = ('observation.images.top', 'observation.images.wrist')
    for key in cameras:
        assert key in dataset.meta.features, f'missing RGB camera: {key}'
    assert tuple(dataset.meta.features['action']['shape']) == (6,)
    args.out.mkdir(parents=True, exist_ok=True)
    client = VlaCppClient(address=args.server_address, arch='smolvla',
                          image_keys=cameras, action_dim=6, tokenizer=args.tokenizer)
    chunks, recorded, states, rows = [], [], [], []
    try:
        for step in range(args.steps):
            index = step * args.stride
            if index >= len(dataset):
                break
            item = dataset[index]
            observation = {key: item[key].numpy().astype(np.float32) for key in cameras}
            state = item['observation.state'].numpy().astype(np.float32)
            observation.update({'observation.state': state, 'task': item['task']})
            started = time.perf_counter()
            chunk = client.predict_chunk(observation)
            elapsed = (time.perf_counter() - started) * 1000
            assert chunk.ndim == 2 and chunk.shape[0] == 50 and chunk.shape[1] >= 6
            assert np.isfinite(chunk).all(), f'nonfinite action at frame {index}'
            chunks.append(chunk[:, :6].copy())
            recorded.append(item['action'].numpy())
            states.append(state)
            rows.append({'index': index, 'task': item['task'], 'roundtrip_ms': elapsed,
                         'wire_shape': list(chunk.shape)})
            print(json.dumps(rows[-1]), flush=True)
    finally:
        client.close()
    assert chunks, 'no observations replayed'
    np.savez(args.out / 'actions.npz', predicted=np.stack(chunks),
             recorded_first=np.stack(recorded), states=np.stack(states))
    # First call includes the fixed-noise shape probe and tokenizer initialization.
    measured = [r['roundtrip_ms'] for r in rows[1:]]
    summary = {'repo_id': args.repo_id, 'revision': args.revision, 'episode': 0,
               'camera_order': cameras, 'seed': args.seed, 'rows': rows,
               'finite': True, 'action_shape': list(np.stack(chunks).shape),
               'mean_ms_excluding_first': float(np.mean(measured)) if measured else None,
               'p90_ms_excluding_first': float(np.percentile(measured, 90)) if measured else None,
               'note': 'Source dataset replay; not held-out evaluation or robot task success.'}
    (args.out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')


if __name__ == '__main__':
    main()
