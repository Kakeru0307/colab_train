"""パッチ Dataset（通常: tonal11+BPM1、backing: +groove8、lead: +power+section）。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from util.density_cond import make_bpm_cond_map
from util.midi_to_patch import normalize_pianoroll


class PatchPairDataset(Dataset):
    """入力・正解の tonal パッチ (.npy) ペアを読み込む。

    同階層の ``*_cond.npy`` に正規化 BPM（スカラーまたは (1,H,W)）を置く。
    無い場合は中立 0.5（旧ペア互換・非推奨）。
    backing: ``*_groove.npy``（型 ID）→ one-hot 8ch。
    lead: ``*_power.npy`` / ``*_section.npy`` / 任意で ``*_genre.npy``（MUSIC_AXES ベクトル）。

    cache=False（デフォルト）。True のとき初回に全件を RAM 展開する。
    数万件規模では起動時の無言ロードが長く、Colab が Interrupt しやすいので既定 OFF。
    """

    def __init__(
        self,
        input_dir: str | Path,
        target_dir: str | Path | None = None,
        *,
        require_power_cond: bool = False,
        section_cond: bool = False,
        require_section_cond: bool = False,
        require_groove_cond: bool = False,
        genre_cond: bool = False,
        require_genre_cond: bool = False,
        genre_dim: int = 6,
        cache: bool = False,
        load_velocity: bool = False,
    ):
        self.input_dir = Path(input_dir)
        self.target_dir = Path(target_dir) if target_dir else self.input_dir
        self.require_power_cond = require_power_cond
        self.section_cond = bool(section_cond or require_section_cond)
        self.require_section_cond = require_section_cond
        self.require_groove_cond = require_groove_cond
        self.genre_cond = bool(genre_cond or require_genre_cond)
        self.require_genre_cond = require_genre_cond
        self.genre_dim = int(genre_dim)
        self.load_velocity = bool(load_velocity)
        self.files = sorted(self.input_dir.rglob("*_tonal.npy"))
        if not self.files:
            raise FileNotFoundError(f"パッチが見つかりません: {self.input_dir}")
        if self.require_genre_cond:
            before = len(self.files)
            kept: list[Path] = []
            for f in self.files:
                g = f.with_name(f.name.replace("_tonal.npy", "_genre.npy"))
                if g.is_file():
                    kept.append(f)
            self.files = kept
            print(
                f"[dataset] require_genre_cond: {len(self.files)}/{before} "
                f"(genre.npy ありのみ)",
                flush=True,
            )
            if not self.files:
                raise FileNotFoundError(
                    f"genre.npy 付きパッチがありません: {self.input_dir}"
                )

        self._cache: list[tuple] | None = None
        if cache:
            n = len(self.files)
            print(f"[dataset] キャッシュ構築中 ({n} 件)…", flush=True)
            cached: list[tuple] = []
            step = max(1, n // 20)
            for i in range(n):
                cached.append(self._load(i))
                if (i + 1) % step == 0 or (i + 1) == n:
                    print(f"[dataset] cache {i + 1}/{n}", flush=True)
            self._cache = cached
            print("[dataset] キャッシュ完了", flush=True)
        else:
            print(
                f"[dataset] cache=OFF（都度ロード） files={len(self.files)}"
                f" load_velocity={self.load_velocity}",
                flush=True,
            )

    def __len__(self) -> int:
        return len(self.files)

    def _load_cond(self, input_path: Path, height: int, width: int) -> np.ndarray:
        cond_path = input_path.with_name(
            input_path.name.replace("_tonal.npy", "_cond.npy")
        )
        if cond_path.is_file():
            raw = np.load(cond_path)
            arr = np.asarray(raw)
            if arr.ndim >= 2 and arr.shape[-2:] == (height, width):
                if arr.ndim == 2:
                    return arr.reshape(1, height, width).astype(np.float32, copy=False)
                return arr.astype(np.float32, copy=False)[:1]
            unit = float(arr.reshape(-1)[0])
            return np.full((1, height, width), np.float32(unit), dtype=np.float32)
        return np.full((1, height, width), np.float32(0.5), dtype=np.float32)

    def _load_power_cond(
        self,
        input_path: Path,
        height: int,
        width: int,
    ) -> np.ndarray | None:
        power_path = input_path.with_name(
            input_path.name.replace("_tonal.npy", "_power.npy")
        )
        if not power_path.is_file():
            if self.require_power_cond:
                raise FileNotFoundError(
                    f"power maskがありません。lead pairsを再生成してください: "
                    f"{power_path}"
                )
            return None
        arr = np.asarray(np.load(power_path), dtype=np.float32)
        if arr.shape == (height, width):
            return arr.reshape(1, height, width)
        if arr.shape == (1, height, width):
            return arr
        raise ValueError(
            f"power mask shape mismatch: {power_path} {arr.shape} "
            f"!= {(height, width)}"
        )

    def _load_section_cond(
        self,
        input_path: Path,
        height: int,
        width: int,
    ) -> np.ndarray | None:
        if not self.section_cond:
            return None
        from song_form import SECTION_ROLES, make_section_onehot_map

        section_path = input_path.with_name(
            input_path.name.replace("_tonal.npy", "_section.npy")
        )
        n = len(SECTION_ROLES)
        if not section_path.is_file():
            if self.require_section_cond:
                raise FileNotFoundError(
                    f"section ラベルがありません: {section_path}"
                )
            return np.zeros((n, height, width), dtype=np.float32)
        sid = int(np.asarray(np.load(section_path)).reshape(-1)[0])
        return make_section_onehot_map(sid, height=height, width=width)

    def _load_genre_vec(self, input_path: Path) -> np.ndarray | None:
        if not self.genre_cond:
            return None
        genre_path = input_path.with_name(
            input_path.name.replace("_tonal.npy", "_genre.npy")
        )
        if not genre_path.is_file():
            if self.require_genre_cond:
                raise FileNotFoundError(f"genre 条件がありません: {genre_path}")
            return np.zeros((self.genre_dim,), dtype=np.float32)
        arr = np.asarray(np.load(genre_path), dtype=np.float32).reshape(-1)
        if arr.shape[0] == self.genre_dim:
            return arr
        # 旧 8軸 (… tempo_fast, energy, bgm, ballad) → 6軸へその場で吸収
        if arr.shape[0] == 8 and self.genre_dim == 6:
            # rock jazz electronic classical tempo_fast energy bgm ballad
            out = np.zeros((6,), dtype=np.float32)
            out[0] = arr[0]  # rock
            out[1] = arr[1]  # jazz
            out[2] = arr[2]  # electronic
            out[3] = arr[3]  # classical
            out[4] = max(float(arr[4]), float(arr[5]))  # tempo_fast|energy → energy
            out[5] = max(float(arr[6]), float(arr[7]))  # bgm|ballad → ballad
            return out
        raise ValueError(
            f"genre dim mismatch: {genre_path} {arr.shape} != ({self.genre_dim},)"
        )

    def _load_groove_cond(
        self,
        input_path: Path,
        height: int,
        width: int,
    ) -> np.ndarray | None:
        from makeData.constants import GROOVE_COND_TYPES
        from makeData.stroke_cond import make_groove_onehot_map

        groove_path = input_path.with_name(
            input_path.name.replace("_tonal.npy", "_groove.npy")
        )
        n = len(GROOVE_COND_TYPES)
        if not groove_path.is_file():
            if self.require_groove_cond:
                raise FileNotFoundError(
                    f"groove ラベルがありません。synthetic pairs を再生成してください: "
                    f"{groove_path}"
                )
            return None
        gid = int(np.asarray(np.load(groove_path)).reshape(-1)[0])
        return make_groove_onehot_map(gid, height=height, width=width, n_types=n)

    def _load_velocity(
        self,
        target_path: Path,
        height: int,
        width: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """target 横の ``*_vel.npy`` → (vel[1,H,W], mask[1,H,W])。無ければゼロ。"""
        vel_path = target_path.with_name(
            target_path.name.replace("_tonal.npy", "_vel.npy")
        )
        if not vel_path.is_file():
            z = np.zeros((1, height, width), dtype=np.float32)
            return z, z.copy()
        arr = np.asarray(np.load(vel_path), dtype=np.float32)
        if arr.ndim == 2:
            vel = arr.reshape(1, height, width)
        elif arr.ndim == 3 and arr.shape[0] == 1:
            vel = arr
        else:
            raise ValueError(f"vel shape mismatch: {vel_path} {arr.shape}")
        if vel.shape[-2:] != (height, width):
            raise ValueError(
                f"vel spatial mismatch: {vel_path} {vel.shape} != {(1, height, width)}"
            )
        # 有効セル: vel>0（onset 焼き込み想定）。SynthTab にはファイル自体が無い。
        mask = (vel > 0).astype(np.float32)
        return vel, mask

    def _load(self, idx: int) -> tuple:
        input_path = self.files[idx]
        rel_path = input_path.relative_to(self.input_dir)
        target_path = self.target_dir / rel_path

        input_arr = normalize_pianoroll(np.load(input_path))
        if self.target_dir == self.input_dir:
            target_arr = input_arr.copy()
        else:
            target_arr = normalize_pianoroll(np.load(target_path))

        cond = self._load_cond(input_path, input_arr.shape[1], input_arr.shape[2])
        channels = [input_arr.astype(np.float32), cond]
        # backing: groove。lead: power → section。同時指定は想定外。
        groove = self._load_groove_cond(
            input_path, input_arr.shape[1], input_arr.shape[2]
        )
        if groove is not None:
            channels.append(groove)
        else:
            power = self._load_power_cond(
                input_path, input_arr.shape[1], input_arr.shape[2]
            )
            if power is not None:
                channels.append(power)
            section = self._load_section_cond(
                input_path, input_arr.shape[1], input_arr.shape[2]
            )
            if section is not None:
                channels.append(section)
        model_in = np.concatenate(channels, axis=0)

        items: list = [
            torch.from_numpy(model_in),
            torch.from_numpy(target_arr.astype(np.float32)),
        ]
        if self.load_velocity:
            vel, mask = self._load_velocity(
                target_path, target_arr.shape[1], target_arr.shape[2]
            )
            items.extend([torch.from_numpy(vel), torch.from_numpy(mask)])
        genre = self._load_genre_vec(input_path)
        if genre is not None:
            items.append(torch.from_numpy(genre.astype(np.float32)))
        return tuple(items)

    def __getitem__(self, idx: int) -> tuple:
        if self._cache is not None:
            return self._cache[idx]
        return self._load(idx)


class SinglePatchDataset(Dataset):
    """1 枚のパッチを繰り返し返す（過学習テスト用）。"""

    def __init__(self, patch_path: str | Path, length: int = 32, bpm: float = 120.0):
        tonal = normalize_pianoroll(np.load(patch_path))
        cond = make_bpm_cond_map(bpm, height=tonal.shape[1], width=tonal.shape[2])
        self.patch_in = torch.from_numpy(
            np.concatenate([tonal.astype(np.float32), cond], axis=0)
        )
        self.patch_tg = torch.from_numpy(tonal.astype(np.float32))
        self.length = length

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.patch_in, self.patch_tg


def get_dataloader(
    dataset: Dataset,
    batch_size: int = 4,
    shuffle: bool = True,
    num_workers: int = 2,
) -> DataLoader:
    import torch
    pin = torch.cuda.is_available()
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin,
        persistent_workers=(num_workers > 0),
    )
