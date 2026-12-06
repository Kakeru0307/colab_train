"""Drum イベント pairs Dataset。

input : tonal11 + bpm1 + beat12 + density1 + fill1 = 26ch
genre  : 6-dim ベクトル（*_genre.npy）→ genre_proj で z に加算
target : (3,T,P) onset/delta/vel
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from dataset_drum import make_beat_onehot_map
from util.density_cond import make_bpm_cond_map

GENRE_DIM = 6


class DrumEventPairDataset(Dataset):
    def __init__(self, input_dir: str | Path, target_dir: str | Path):
        self.input_dir = Path(input_dir)
        self.target_dir = Path(target_dir)
        self.files: list[Path] = sorted(self.target_dir.rglob("*_drum_event.npy"))
        if not self.files:
            raise FileNotFoundError(f"no *_drum_event.npy under {self.target_dir}")

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int) -> tuple:
        tg_path = self.files[idx]
        rel = tg_path.relative_to(self.target_dir)
        stem = tg_path.name.replace("_drum_event.npy", "")
        in_dir = self.input_dir / rel.parent

        tonal = np.load(in_dir / f"{stem}_tonal.npy").astype(np.float32)
        h, w = int(tonal.shape[1]), int(tonal.shape[2])

        # BPM
        bpm_path = in_dir / f"{stem}_cond.npy"
        bpm_unit = float(np.asarray(np.load(bpm_path)).reshape(-1)[0])
        bpm_map = np.full((1, h, w), np.float32(bpm_unit), dtype=np.float32)

        # beat (time_feel)
        beat_path = in_dir / f"{stem}_beat.npy"
        beat_id = int(np.asarray(np.load(beat_path)).reshape(-1)[0])
        beat_map = make_beat_onehot_map(beat_id, height=h, width=w)

        # density
        density_path = in_dir / f"{stem}_density.npy"
        if density_path.is_file():
            density_val = float(np.asarray(np.load(density_path)).reshape(-1)[0])
        else:
            density_val = 0.5
        density_map = np.full((1, h, w), np.float32(density_val), dtype=np.float32)

        # fill
        fill_path = in_dir / f"{stem}_fill.npy"
        if fill_path.is_file():
            fill_val = float(np.asarray(np.load(fill_path)).reshape(-1)[0])
        else:
            fill_val = 0.0
        fill_map = np.full((1, h, w), np.float32(fill_val), dtype=np.float32)

        # input concat: 11+1+12+1+1 = 26ch
        x = np.concatenate([tonal, bpm_map, beat_map, density_map, fill_map], axis=0)

        # genre_vec (6-dim) — model の genre_proj に渡す
        genre_path = in_dir / f"{stem}_genre.npy"
        if genre_path.is_file():
            genre = np.asarray(np.load(genre_path), dtype=np.float32).reshape(-1)
        else:
            genre = np.zeros(GENRE_DIM, dtype=np.float32)

        y = np.load(tg_path).astype(np.float32)
        return (
            torch.from_numpy(x),
            torch.from_numpy(y),
            torch.from_numpy(genre),
        )


def get_drum_event_dataloader(
    input_dir: str | Path,
    target_dir: str | Path,
    *,
    batch_size: int = 4,
    shuffle: bool = True,
) -> DataLoader:
    ds = DrumEventPairDataset(input_dir, target_dir)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=0)
