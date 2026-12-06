"""GMD midionly → Drum スロット・イベント pairs。

input : ゼロ tonal11 + BPM1 + density1 + fill1 = 14ch
target: (3,128,128) onset/delta/vel（Magenta k 列）
genre_vec(6) は *_genre.npy として別途保存し、genre_proj に渡す。

旧 time_feel / beat 12ch は廃止（genre と二重のため）。
fill は GMD info.csv の beat_type="beat"|"fill" を使う（別名なので混同注意）。
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
import pretty_midi as pm

from makeData.event_schema import PATCH_SLOTS
from util.density_cond import bpm_to_unit, make_bpm_cond_map
from util.event_codec import drum_hits_from_pretty_midi, encode_drum_hits

# GMD style → MUSIC_AXES(6) : rock/jazz/electronic/classical/energy/ballad
_STYLE_TO_AXIS: dict[str, str] = {
    "rock": "rock", "metal": "rock", "punk": "rock",
    "jazz": "jazz", "blues": "jazz",
    "electronic": "electronic",
    "classical": "classical",
    "funk": "energy", "soul": "energy", "gospel": "energy",
    "hiphop": "energy", "hip-hop": "energy", "afrobeat": "energy",
    "country": "ballad", "folk": "ballad",
    "latin": "jazz", "neworleans": "jazz",
    "pop": "rock",
    "dance": "electronic",
}
_AXES_ORDER = ("rock", "jazz", "electronic", "classical", "energy", "ballad")
_AXIS_IDX = {a: i for i, a in enumerate(_AXES_ORDER)}


def _style_to_genre_vec(style: str) -> np.ndarray:
    vec = np.zeros(6, dtype=np.float32)
    primary = str(style or "").split("/")[0].strip().lower().replace(" ", "")
    axis = _STYLE_TO_AXIS.get(primary)
    if axis is not None:
        vec[_AXIS_IDX[axis]] = 1.0
    return vec

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_GMD = Path(r"c:\Users\kake0\github\研究\data_local\_probe_gmd\out\groove")
DEFAULT_OUT = Path(r"c:\Users\kake0\github\研究\data_local\pairs\drum_event_gmd")


def _n_slots_for_duration(duration_sec: float, bpm: float) -> int:
    sps = (60.0 / float(bpm)) / 4.0
    return max(PATCH_SLOTS, int(np.ceil(float(duration_sec) / sps)))


def build_pairs(
    gmd_root: Path,
    pairs_dir: Path,
    *,
    min_hits: int = 8,
    seed: int = 42,
) -> dict:
    info_path = gmd_root / "info.csv"
    if not info_path.is_file():
        raise FileNotFoundError(info_path)

    input_root = pairs_dir / "input"
    target_root = pairs_dir / "target"
    input_root.mkdir(parents=True, exist_ok=True)
    target_root.mkdir(parents=True, exist_ok=True)

    rows = list(csv.DictReader(info_path.open(encoding="utf-8")))
    _ = random.Random(seed)
    stats = {
        "mode": "drum_event_gmd",
        "gmd_root": str(gmd_root),
        "pairs_dir": str(pairs_dir),
        "in_channels": "tonal11+bpm1+density1+fill1=14",
        "genre_dim": 6,
        "n_files": 0,
        "n_patches": 0,
        "skipped": 0,
        "n_fill": 0,
        "n_beat": 0,
    }

    for row in rows:
        rel = row["midi_filename"]
        midi_path = gmd_root / rel
        if not midi_path.is_file():
            stats["skipped"] += 1
            continue
        bpm = float(row["bpm"])
        if bpm <= 0:
            stats["skipped"] += 1
            continue
        try:
            midi = pm.PrettyMIDI(str(midi_path))
        except Exception:
            stats["skipped"] += 1
            continue

        duration = float(row.get("duration") or midi.get_end_time())
        total_slots = _n_slots_for_duration(duration, bpm)
        song_id = rel.replace("/", "_").replace(".mid", "")
        saved = 0
        genre_vec = _style_to_genre_vec(row.get("style", ""))
        # GMD 列名 beat_type = "beat"|"fill"（time_feel ではない）
        is_fill = str(row.get("beat_type", "beat")).strip().lower() == "fill"

        for start in range(0, max(1, total_slots - PATCH_SLOTS + 1), PATCH_SLOTS):
            hits = drum_hits_from_pretty_midi(
                midi, bpm=bpm, start_slot=start, n_slots=PATCH_SLOTS
            )
            if len(hits) < min_hits:
                continue
            target = encode_drum_hits(hits, start_slot=start, n_slots=PATCH_SLOTS)
            tonal = np.zeros((11, PATCH_SLOTS, 128), dtype=np.float32)
            bpm_map = make_bpm_cond_map(bpm, height=PATCH_SLOTS, width=128)
            density = np.float32(min(1.0, len(hits) / max(1, PATCH_SLOTS)))
            fill = np.float32(1.0 if is_fill else 0.0)

            in_dir = input_root / song_id
            tg_dir = target_root / song_id
            in_dir.mkdir(parents=True, exist_ok=True)
            tg_dir.mkdir(parents=True, exist_ok=True)
            stem = f"bar{start:04d}"
            np.save(in_dir / f"{stem}_tonal.npy", tonal.astype(np.float32))
            np.save(in_dir / f"{stem}_cond.npy", np.float32(bpm_to_unit(bpm)))
            np.save(in_dir / f"{stem}_bpm_map.npy", bpm_map)
            np.save(in_dir / f"{stem}_genre.npy", genre_vec)
            np.save(in_dir / f"{stem}_density.npy", density)
            np.save(in_dir / f"{stem}_fill.npy", fill)
            np.save(tg_dir / f"{stem}_drum_event.npy", target)
            saved += 1
            stats["n_patches"] += 1
            if is_fill:
                stats["n_fill"] += 1
            else:
                stats["n_beat"] += 1

        if saved:
            stats["n_files"] += 1
        else:
            stats["skipped"] += 1

    (pairs_dir / "manifest.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    return stats


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--gmd-root", type=Path, default=DEFAULT_GMD)
    p.add_argument("--pairs-dir", type=Path, default=DEFAULT_OUT)
    p.add_argument("--min-hits", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    build_pairs(args.gmd_root, args.pairs_dir, min_hits=args.min_hits, seed=args.seed)


if __name__ == "__main__":
    main()
