"""MidiCaps pool → Drum kit24 pairs（上限付き）。

is_drum トラックのみ。fill=0 固定。genre は MidiCaps タグ。
time_feel は MIDI から 4値（straight_8/16, swing, half）。BEAT_TYPES 12 は使わない。
幅は z（CVAE）。既定 max_patches=2000（GMD を潰さないため）。
"""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path

import numpy as np
import pretty_midi as pm
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem

from makeData.event_schema import PATCH_SLOTS
from util.density_cond import bpm_to_unit, make_bpm_cond_map
from util.event_codec import encode_drum_kit24
from util.time_feel_from_midi import (
    TIME_FEEL_TYPES,
    infer_time_feel_for_patch,
    make_time_feel_onehot_map,
    time_feel_to_id,
)

_MIDICAS_GENRE_TO_AXIS: dict[str, str] = {
    "rock": "rock", "metal": "rock", "punk": "rock", "alternative": "rock",
    "jazz": "jazz", "blues": "jazz", "latin": "jazz",
    "electronic": "electronic", "techno": "electronic", "trance": "electronic",
    "house": "electronic", "ambient": "electronic",
    "classical": "classical",
    "funk": "energy", "r&b": "energy", "soul": "energy", "hip-hop": "energy",
    "hiphop": "energy", "gospel": "energy", "reggae": "energy",
    "folk": "ballad", "country": "ballad", "pop": "ballad", "new age": "ballad",
}
_AXES = ("rock", "jazz", "electronic", "classical", "energy", "ballad")
_AXIS_IDX = {a: i for i, a in enumerate(_AXES)}

DEFAULT_OUT = Path(r"c:\Users\kake0\github\研究\data_local\pairs\drum_kit_gmd")


def _genre_to_vec(genre_str: str | None) -> np.ndarray:
    vec = np.zeros(6, dtype=np.float32)
    if not genre_str:
        return vec
    for tag in str(genre_str).lower().replace(";", ",").split(","):
        tag = tag.strip()
        axis = _MIDICAS_GENRE_TO_AXIS.get(tag)
        if axis is not None:
            vec[_AXIS_IDX[axis]] = 1.0
    return vec


def _estimate_bpm(midi: pm.PrettyMIDI, fallback: float = 120.0) -> float:
    try:
        bpm = float(midi.estimate_tempo())
        if 40.0 <= bpm <= 240.0:
            return bpm
    except Exception:
        pass
    return float(fallback)


def _n_slots_for_duration(duration_sec: float, bpm: float) -> int:
    sps = (60.0 / float(bpm)) / 4.0
    return max(PATCH_SLOTS, int(np.ceil(float(duration_sec) / sps)))


def _has_drum(midi: pm.PrettyMIDI) -> bool:
    return any(inst.is_drum and inst.notes for inst in midi.instruments)


def build_pairs(
    pairs_dir: Path,
    *,
    max_patches: int = 2000,
    min_hits: int = 8,
    seed: int = 42,
    shard_indices: list[int] | None = None,
) -> dict:
    rng = np.random.default_rng(seed)
    fs = HfFileSystem()
    if shard_indices is None:
        shard_indices = list(range(8))
    # シャード順をシャッフルして偏りを減らす
    shard_indices = list(shard_indices)
    rng.shuffle(shard_indices)

    input_root = pairs_dir / "input"
    target_root = pairs_dir / "target"
    input_root.mkdir(parents=True, exist_ok=True)
    target_root.mkdir(parents=True, exist_ok=True)

    stats = {
        "mode": "drum_kit_midicaps",
        "max_patches": int(max_patches),
        "in_channels": "tonal11+bpm1+time_feel4+density1+fill1=18",
        "out_channels": "kit24",
        "time_feel_types": list(TIME_FEEL_TYPES),
        "n_songs": 0,
        "n_patches": 0,
        "skipped_parse": 0,
        "skipped_no_drum": 0,
    }

    for si in shard_indices:
        if stats["n_patches"] >= max_patches:
            break
        path = f"datasets/korigamik/lakh-midicaps-dedup/data/pool-{si:05d}-of-00008.parquet"
        print(f"[midicaps] shard {si}/7 ... patches={stats['n_patches']}/{max_patches}", flush=True)
        table = pq.read_table(
            f"hf://{path}",
            columns=["id", "midi", "tempo", "genre"],
            filesystem=fs,
        )
        ids = table["id"].to_pylist()
        midis = table["midi"].to_pylist()
        tempos = table["tempo"].to_pylist()
        try:
            genres = table["genre"].to_pylist()
        except Exception:
            genres = [None] * len(ids)
        del table

        order = np.arange(len(ids))
        rng.shuffle(order)
        for i in order:
            if stats["n_patches"] >= max_patches:
                break
            id_ = ids[int(i)]
            cell = midis[int(i)]
            raw = cell.get("bytes") if isinstance(cell, dict) else cell
            if not raw or isinstance(raw, str):
                stats["skipped_parse"] += 1
                continue
            try:
                midi = pm.PrettyMIDI(io.BytesIO(raw))
            except Exception:
                stats["skipped_parse"] += 1
                continue
            if not _has_drum(midi):
                stats["skipped_no_drum"] += 1
                continue

            tempo_meta = tempos[int(i)]
            try:
                fb = float(tempo_meta) if tempo_meta is not None else 120.0
            except (TypeError, ValueError):
                fb = 120.0
            bpm = _estimate_bpm(midi, fallback=fb)
            genre_str = genres[int(i)]
            if isinstance(genre_str, list):
                genre_str = ",".join(str(x) for x in genre_str)
            genre_vec = _genre_to_vec(genre_str)
            feel_hist: dict[str, int] = stats.setdefault("time_feel_hist", {})

            duration = float(midi.get_end_time())
            total_slots = _n_slots_for_duration(duration, bpm)
            song_id = f"mc_{id_}"
            saved = 0
            for start in range(0, max(1, total_slots - PATCH_SLOTS + 1), PATCH_SLOTS):
                if stats["n_patches"] >= max_patches:
                    break
                target, n_hits = encode_drum_kit24(
                    midi, bpm=bpm, start_slot=start, n_slots=PATCH_SLOTS
                )
                if n_hits < min_hits:
                    continue
                feel = infer_time_feel_for_patch(
                    midi, bpm=bpm, start_slot=start, n_slots=PATCH_SLOTS
                )
                feel_id = time_feel_to_id(feel)
                feel_hist[feel] = int(feel_hist.get(feel, 0)) + 1
                tonal = np.zeros((11, PATCH_SLOTS, 128), dtype=np.float32)
                bpm_map = make_bpm_cond_map(bpm, height=PATCH_SLOTS, width=128)
                feel_map = make_time_feel_onehot_map(
                    feel_id, height=PATCH_SLOTS, width=128
                )
                density = np.float32(min(1.0, n_hits / max(1, PATCH_SLOTS)))
                fill = np.float32(0.0)

                in_dir = input_root / song_id
                tg_dir = target_root / song_id
                in_dir.mkdir(parents=True, exist_ok=True)
                tg_dir.mkdir(parents=True, exist_ok=True)
                stem = f"bar{start:04d}"
                np.save(in_dir / f"{stem}_tonal.npy", tonal)
                np.save(in_dir / f"{stem}_cond.npy", np.float32(bpm_to_unit(bpm)))
                np.save(in_dir / f"{stem}_bpm_map.npy", bpm_map)
                np.save(in_dir / f"{stem}_time_feel.npy", np.int64(feel_id))
                np.save(in_dir / f"{stem}_time_feel_map.npy", feel_map)
                np.save(in_dir / f"{stem}_genre.npy", genre_vec)
                np.save(in_dir / f"{stem}_density.npy", density)
                np.save(in_dir / f"{stem}_fill.npy", fill)
                np.save(tg_dir / f"{stem}_drum_kit.npy", target)
                saved += 1
                stats["n_patches"] += 1
            if saved:
                stats["n_songs"] += 1

    man_path = pairs_dir / "manifest_midicaps.json"
    man_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    return stats


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--pairs-dir", type=Path, default=DEFAULT_OUT)
    p.add_argument("--max-patches", type=int, default=2000)
    p.add_argument("--min-hits", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    build_pairs(
        args.pairs_dir,
        max_patches=args.max_patches,
        min_hits=args.min_hits,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
