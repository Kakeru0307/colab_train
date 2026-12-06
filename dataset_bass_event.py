"""Bass イベント pairs Dataset。

input  : tonal11 + bpm1 = 12ch（tonal は onset から再構成。*_tonal.npy は読まない）
cond   : genre(6) + technique(4) = 10-dim → genre_proj に渡す
target : (4,T,P) onset/delta/dur/vel（ディスク上はノート一覧 (N,5) float32）
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from makeData.event_schema import BASS_COND_DIM
from util.event_codec import bass_event_to_tensor, root_skeleton_tonal

GENRE_DIM = 6
TECHNIQUE_DIM = 4


class BassEventPairDataset(Dataset):
    def __init__(self, input_dir: str | Path, target_dir: str | Path):
        self.input_dir = Path(input_dir)
        self.target_dir = Path(target_dir)
        self.files: list[Path] = sorted(self.target_dir.rglob("*_bass_event.npy"))
        if not self.files:
            raise FileNotFoundError(f"no *_bass_event.npy under {self.target_dir}")

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int) -> tuple:
        tg_path = self.files[idx]
        rel = tg_path.relative_to(self.target_dir)
        stem = tg_path.name.replace("_bass_event.npy", "")
        in_dir = self.input_dir / rel.parent

        y = bass_event_to_tensor(np.load(tg_path))
        tonal = root_skeleton_tonal(y)
        h, w = int(y.shape[1]), int(y.shape[2])

        # BPM
        bpm_path = in_dir / f"{stem}_cond.npy"
        if bpm_path.is_file():
            bpm_unit = float(np.asarray(np.load(bpm_path)).reshape(-1)[0])
        else:
            bpm_unit = 0.5
        bpm_map = np.full((1, h, w), np.float32(bpm_unit), dtype=np.float32)

        x = np.concatenate([tonal, bpm_map], axis=0)  # 12ch

        # combined cond: bass_cond.npy (10-dim) が優先、なければ genre+technique を結合
        cond_path = in_dir / f"{stem}_bass_cond.npy"
        if cond_path.is_file():
            cond = np.asarray(np.load(cond_path), dtype=np.float32).reshape(-1)
        else:
            genre_path = in_dir / f"{stem}_genre.npy"
            technique_path = in_dir / f"{stem}_technique.npy"
            g = (
                np.asarray(np.load(genre_path), dtype=np.float32).reshape(-1)
                if genre_path.is_file()
                else np.zeros(GENRE_DIM, dtype=np.float32)
            )
            t = (
                np.asarray(np.load(technique_path), dtype=np.float32).reshape(-1)
                if technique_path.is_file()
                else np.zeros(TECHNIQUE_DIM, dtype=np.float32)
            )
            cond = np.concatenate([g, t], axis=0)

        return (
            torch.from_numpy(x),
            torch.from_numpy(y),
            torch.from_numpy(cond),
        )


def get_bass_event_dataloader(
    input_dir: str | Path,
    target_dir: str | Path,
    *,
    batch_size: int = 4,
    shuffle: bool = True,
) -> DataLoader:
    ds = BassEventPairDataset(input_dir, target_dir)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=0)
