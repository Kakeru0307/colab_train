"""Drum イベント pairs Dataset（in=24 → target 3ch event）。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from dataset_drum import make_beat_onehot_map
from util.density_cond import make_bpm_cond_map


class DrumEventPairDataset(Dataset):
    def __init__(self, input_dir: str | Path, target_dir: str | Path):
        self.input_dir = Path(input_dir)
        self.target_dir = Path(target_dir)
        self.files: list[Path] = sorted(self.target_dir.rglob("*_drum_event.npy"))
        if not self.files:
            raise FileNotFoundError(f"no *_drum_event.npy under {self.target_dir}")

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        tg_path = self.files[idx]
        # target/.../barXXXX_drum_event.npy → input/.../barXXXX_tonal.npy
        rel = tg_path.relative_to(self.target_dir)
        stem = tg_path.name.replace("_drum_event.npy", "")
        in_dir = self.input_dir / rel.parent
        tonal = np.load(in_dir / f"{stem}_tonal.npy").astype(np.float32)
        h, w = int(tonal.shape[1]), int(tonal.shape[2])
        bpm_path = in_dir / f"{stem}_cond.npy"
        beat_path = in_dir / f"{stem}_beat.npy"
        bpm_unit = float(np.asarray(np.load(bpm_path)).reshape(-1)[0])
        # reconstruct bpm approx from unit for map helper: unit is already 0-1
        bpm_map = np.full((1, h, w), np.float32(bpm_unit), dtype=np.float32)
        beat_id = int(np.asarray(np.load(beat_path)).reshape(-1)[0])
        beat_map = make_beat_onehot_map(beat_id, height=h, width=w)
        x = np.concatenate([tonal, bpm_map, beat_map], axis=0)
        y = np.load(tg_path).astype(np.float32)
        return torch.from_numpy(x), torch.from_numpy(y)


def get_drum_event_dataloader(
    input_dir: str | Path,
    target_dir: str | Path,
    *,
    batch_size: int = 4,
    shuffle: bool = True,
) -> DataLoader:
    ds = DrumEventPairDataset(input_dir, target_dir)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=0)
