"""Drum kit24 pairs Dataset。

input : tonal11 + bpm1 + time_feel4 + density1 + fill1 = 18ch
  （tonal はゼロ生成。*_tonal / *_bpm_map / *_time_feel_map は不要）
genre  : 6-dim（*_genre.npy）→ genre_proj
target : (24,T,P) kit（ディスク上はヒット一覧 (N,3) float32）
幅は z（CVAE）。BEAT_TYPES 12 は使わない。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from util.event_codec import drum_kit_to_tensor
from util.time_feel_from_midi import TIME_FEEL_DIM, make_time_feel_onehot_map

GENRE_DIM = 6


class DrumEventPairDataset(Dataset):
    def __init__(self, input_dir: str | Path, target_dir: str | Path):
        self.input_dir = Path(input_dir)
        self.target_dir = Path(target_dir)
        self.files: list[Path] = sorted(self.target_dir.rglob("*_drum_kit.npy"))
        if not self.files:
            # 旧 event 名は拒否（合意 kit24 と非互換）
            raise FileNotFoundError(
                f"no *_drum_kit.npy under {self.target_dir} "
                "(旧 *_drum_event.npy は使わない。pairs を kit24 で再生成)"
            )

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int) -> tuple:
        tg_path = self.files[idx]
        rel = tg_path.relative_to(self.target_dir)
        stem = tg_path.name.replace("_drum_kit.npy", "")
        in_dir = self.input_dir / rel.parent

        y = drum_kit_to_tensor(np.load(tg_path))
        h, w = int(y.shape[1]), int(y.shape[2])
        tonal = np.zeros((11, h, w), dtype=np.float32)

        bpm_path = in_dir / f"{stem}_cond.npy"
        bpm_unit = (
            float(np.asarray(np.load(bpm_path)).reshape(-1)[0])
            if bpm_path.is_file()
            else 0.5
        )
        bpm_map = np.full((1, h, w), np.float32(bpm_unit), dtype=np.float32)

        feel_map_path = in_dir / f"{stem}_time_feel_map.npy"
        feel_path = in_dir / f"{stem}_time_feel.npy"
        # 旧 *_beat_map.npy（12ch）は拒否（time_feel4 再生成が必要）
        beat_map_path = in_dir / f"{stem}_beat_map.npy"
        beat_path = in_dir / f"{stem}_beat.npy"
        if feel_map_path.is_file():
            feel_map = np.load(feel_map_path).astype(np.float32)
            if feel_map.shape[0] != TIME_FEEL_DIM:
                raise ValueError(
                    f"time_feel_map expects {TIME_FEEL_DIM}ch, got {feel_map.shape[0]} "
                    f"at {feel_map_path}（pairs を time_feel4 で再生成）"
                )
        elif feel_path.is_file():
            feel_id = int(np.asarray(np.load(feel_path)).reshape(-1)[0])
            feel_map = make_time_feel_onehot_map(feel_id, height=h, width=w)
        elif beat_map_path.is_file() or beat_path.is_file():
            raise ValueError(
                f"旧 beat_*（12箱）を検出: {in_dir}/{stem}_beat* "
                "→ time_feel4 で pairs 再生成が必要"
            )
        else:
            feel_map = make_time_feel_onehot_map(0, height=h, width=w)

        density_path = in_dir / f"{stem}_density.npy"
        density_val = (
            float(np.asarray(np.load(density_path)).reshape(-1)[0])
            if density_path.is_file()
            else 0.5
        )
        density_map = np.full((1, h, w), np.float32(density_val), dtype=np.float32)

        fill_path = in_dir / f"{stem}_fill.npy"
        fill_val = (
            float(np.asarray(np.load(fill_path)).reshape(-1)[0])
            if fill_path.is_file()
            else 0.0
        )
        fill_map = np.full((1, h, w), np.float32(fill_val), dtype=np.float32)

        # 11+1+4+1+1 = 18
        x = np.concatenate([tonal, bpm_map, feel_map, density_map, fill_map], axis=0)

        genre_path = in_dir / f"{stem}_genre.npy"
        if genre_path.is_file():
            genre = np.asarray(np.load(genre_path), dtype=np.float32).reshape(-1)
            if genre.shape[0] != GENRE_DIM:
                genre = np.zeros(GENRE_DIM, dtype=np.float32)
        else:
            genre = np.zeros(GENRE_DIM, dtype=np.float32)

        # soft vel → 学習は onset 二値 + 値をターゲットに（BCE は >0）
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
    num_workers: int = 4,
) -> DataLoader:
    ds = DrumEventPairDataset(input_dir, target_dir)
    nw = max(0, int(num_workers))
    pin = torch.cuda.is_available()
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=nw,
        pin_memory=pin,
        persistent_workers=(nw > 0),
    )
