"""MidiCaps pool → Drum kit24 pairs（軸枠＋強ゲート）。

合意（曲数枠）:
  jazz=全部 / classical=全部 / rock=8000 / electronic=8000 / ballad=8000
  energy・none は採取対象外。マルチタグは薄い軸優先で1曲1軸。

強ゲート（曲単位・音数帯の軸別縛りはしない）:
  kick+snare+キット≥3 / HH支配しない / 40秒ヒット≤500 /
  vel が完全フラットでない / kick・snare 各≥4
  メタ: Drums|128、長さ20–420s、tempo 70–180、ドラム以外楽器≥2

fill=0。genre は MidiCaps→MUSIC_AXES。time_feel は MIDI から4値。
選んだ曲から 8小節パッチを全部採る（min_hits 未満は捨てる）。
"""

from __future__ import annotations

import argparse
import io
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pretty_midi as pm
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem

from makeData.event_schema import PATCH_SLOTS
from util.density_cond import bpm_to_unit
from util.event_codec import encode_drum_kit24, pack_drum_kit24
from util.time_feel_from_midi import (
    TIME_FEEL_TYPES,
    infer_time_feel_for_patch,
    time_feel_to_id,
)

_MIDICAS_GENRE_TO_AXIS: dict[str, str] = {
    "rock": "rock",
    "metal": "rock",
    "punk": "rock",
    "alternative": "rock",
    "jazz": "jazz",
    "blues": "jazz",
    "latin": "jazz",
    "electronic": "electronic",
    "techno": "electronic",
    "trance": "electronic",
    "house": "electronic",
    "ambient": "electronic",
    "classical": "classical",
    "funk": "energy",
    "r&b": "energy",
    "soul": "energy",
    "hip-hop": "energy",
    "hiphop": "energy",
    "gospel": "energy",
    "reggae": "energy",
    "folk": "ballad",
    "country": "ballad",
    "pop": "ballad",
    "new age": "ballad",
}
_AXES = ("rock", "jazz", "electronic", "classical", "energy", "ballad")
_AXIS_IDX = {a: i for i, a in enumerate(_AXES)}

# 採取対象軸（薄い順）。energy は入れない
_TARGET_PRIORITY = ("jazz", "classical", "rock", "electronic", "ballad")
# None = 全部（強ゲート通過分）
DEFAULT_SONG_QUOTA: dict[str, int | None] = {
    "jazz": None,
    "classical": None,
    "rock": 8000,
    "electronic": 8000,
    "ballad": 8000,
}

_KICK = {35, 36}
_SNARE = {37, 38, 39, 40}
_HH = {42, 44, 46, 22}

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


def _axes_from_vec(genre_vec: np.ndarray) -> set[str]:
    g = np.asarray(genre_vec, dtype=np.float32).reshape(-1)
    out: set[str] = set()
    for i, name in enumerate(_AXES):
        if i < g.size and float(g[i]) > 0.0:
            out.add(name)
    return out


def _primary_axis(axes: set[str]) -> str | None:
    for a in _TARGET_PRIORITY:
        if a in axes:
            return a
    return None


def _meta_has_drum(summary, numbers) -> bool:
    if numbers and 128 in numbers:
        return True
    if summary and any(s and "drum" in str(s).lower() for s in summary):
        return True
    return False


def _meta_ok(dur, tempo, summary, numbers) -> bool:
    if not _meta_has_drum(summary, numbers):
        return False
    try:
        d = float(dur or 0)
    except Exception:
        d = 0.0
    if d < 20.0 or d > 420.0:
        return False
    try:
        t = float(tempo if tempo is not None else 120.0)
    except Exception:
        t = 120.0
    if not (70.0 <= t <= 180.0):
        return False
    non = sum(1 for x in (numbers or []) if int(x) != 128)
    return non >= 2


def _drum_notes(midi: pm.PrettyMIDI) -> list[pm.Note]:
    notes: list[pm.Note] = []
    for inst in midi.instruments:
        if inst.is_drum and inst.notes:
            notes.extend(inst.notes)
    if not notes:
        for inst in midi.instruments:
            for n in inst.notes:
                if 35 <= int(n.pitch) <= 81:
                    notes.append(n)
    return notes


def _strong_gate(midi: pm.PrettyMIDI) -> tuple[bool, str]:
    notes = _drum_notes(midi)
    if len(notes) < 24:
        return False, "few_hits"
    pitches = [int(n.pitch) for n in notes]
    uniq = set(pitches)
    if not (uniq & _KICK):
        return False, "no_kick"
    if not (uniq & _SNARE):
        return False, "no_snare"
    if len(uniq) < 3:
        return False, "few_kit"
    end = min(float(midi.get_end_time()), 40.0)
    win = [n for n in notes if n.start < end]
    if len(win) < 16:
        return False, "sparse_win"
    if len(win) > 500:
        return False, "too_dense"
    hh = sum(1 for p in pitches if p in _HH)
    if hh / max(1, len(pitches)) > 0.85:
        return False, "hh_spam"
    vels = [int(n.velocity) for n in win]
    if max(vels) - min(vels) < 8 and len(set(vels)) <= 2:
        return False, "flat_vel"
    k = sum(1 for p in pitches if p in _KICK)
    s = sum(1 for p in pitches if p in _SNARE)
    if k < 4 or s < 4:
        return False, "weak_ks"
    return True, "ok"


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


def _quota_remaining(counts: dict[str, int], quotas: dict[str, int | None]) -> bool:
    for a, q in quotas.items():
        if q is None:
            continue
        if counts.get(a, 0) < int(q):
            return True
    # jazz/classical 全部は「まだ shard がある限り」継続。上限枠だけ見ると early-stop できない
    return any(q is None for q in quotas.values())


def _axis_full(axis: str, counts: dict[str, int], quotas: dict[str, int | None]) -> bool:
    q = quotas.get(axis)
    if q is None:
        return False
    return counts.get(axis, 0) >= int(q)


def build_pairs(
    pairs_dir: Path,
    *,
    song_quota: dict[str, int | None] | None = None,
    min_hits: int = 8,
    seed: int = 42,
    shard_indices: list[int] | None = None,
) -> dict:
    rng = np.random.default_rng(seed)
    fs = HfFileSystem()
    if shard_indices is None:
        shard_indices = list(range(8))
    shard_indices = list(shard_indices)
    rng.shuffle(shard_indices)

    quotas = dict(DEFAULT_SONG_QUOTA if song_quota is None else song_quota)
    song_counts: dict[str, int] = defaultdict(int)

    input_root = pairs_dir / "input"
    target_root = pairs_dir / "target"
    input_root.mkdir(parents=True, exist_ok=True)
    target_root.mkdir(parents=True, exist_ok=True)

    stats: dict = {
        "mode": "drum_kit_midicaps_axis_quota",
        "song_quota": {k: ("all" if v is None else int(v)) for k, v in quotas.items()},
        "strong_gate": "kick+snare+kit3+hh+dens500+vel+ks4",
        "in_channels": "tonal11+bpm1+time_feel4+density1+fill1=18",
        "out_channels": "kit24",
        "time_feel_types": list(TIME_FEEL_TYPES),
        "n_songs": 0,
        "n_patches": 0,
        "skipped_meta": 0,
        "skipped_parse": 0,
        "skipped_gate": 0,
        "skipped_axis_full": 0,
        "gate_reject": {},
        "song_axis_hist": {},
        "time_feel_hist": {},
    }

    used_ids: set[str] = set()
    finite_done = False

    for si in shard_indices:
        # 有限枠が全部満タンで、全部枠も「もう増やさなくてよい」わけではないが、
        # jazz/classical は all なので shard を最後まで見る。
        # 有限枠だけなら満タンで break 可。
        finite = [a for a, q in quotas.items() if q is not None]
        if finite and all(song_counts[a] >= int(quotas[a]) for a in finite):  # type: ignore[arg-type]
            # all 軸は継続
            finite_done = True
        path = f"datasets/korigamik/lakh-midicaps-dedup/data/pool-{si:05d}-of-00008.parquet"
        print(
            f"[midicaps] shard {si}/7 songs={dict(song_counts)} patches={stats['n_patches']}",
            flush=True,
        )
        table = pq.read_table(
            f"hf://{path}",
            columns=[
                "id",
                "midi",
                "tempo",
                "genre",
                "instrument_summary",
                "instrument_numbers_sorted",
                "duration",
            ],
            filesystem=fs,
        )
        ids = table["id"].to_pylist()
        midis = table["midi"].to_pylist()
        tempos = table["tempo"].to_pylist()
        genres = table["genre"].to_pylist()
        summaries = table["instrument_summary"].to_pylist()
        numbers_list = table["instrument_numbers_sorted"].to_pylist()
        durations = table["duration"].to_pylist()
        del table

        order = np.arange(len(ids))
        rng.shuffle(order)
        for i in order:
            id_ = str(ids[int(i)])
            if id_ in used_ids:
                continue
            summary = summaries[int(i)]
            numbers = numbers_list[int(i)]
            dur = durations[int(i)]
            tempo_meta = tempos[int(i)]
            if not _meta_ok(dur, tempo_meta, summary, numbers):
                stats["skipped_meta"] += 1
                continue

            genre_raw = genres[int(i)]
            if isinstance(genre_raw, list):
                genre_str = ",".join(str(x) for x in genre_raw)
            else:
                genre_str = genre_raw
            genre_vec = _genre_to_vec(genre_str)
            axis = _primary_axis(_axes_from_vec(genre_vec))
            if axis is None:
                stats["skipped_meta"] += 1
                continue
            if _axis_full(axis, song_counts, quotas):
                stats["skipped_axis_full"] += 1
                continue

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

            ok, reason = _strong_gate(midi)
            if not ok:
                stats["skipped_gate"] += 1
                gr = stats["gate_reject"]
                gr[reason] = int(gr.get(reason, 0)) + 1
                continue

            try:
                fb = float(tempo_meta) if tempo_meta is not None else 120.0
            except (TypeError, ValueError):
                fb = 120.0
            bpm = _estimate_bpm(midi, fallback=fb)

            duration = float(midi.get_end_time())
            total_slots = _n_slots_for_duration(duration, bpm)
            song_id = f"mc_{id_}"
            saved = 0
            feel_hist: dict[str, int] = stats["time_feel_hist"]

            for start in range(0, max(1, total_slots - PATCH_SLOTS + 1), PATCH_SLOTS):
                target, n_hits = encode_drum_kit24(
                    midi, bpm=bpm, start_slot=start, n_slots=PATCH_SLOTS
                )
                if n_hits < min_hits:
                    continue
                feel = infer_time_feel_for_patch(
                    midi, bpm=bpm, start_slot=start, n_slots=PATCH_SLOTS
                )
                feel_id = time_feel_to_id(feel)
                density = np.float32(min(1.0, n_hits / max(1, PATCH_SLOTS)))
                packed = pack_drum_kit24(target)

                in_dir = input_root / song_id
                tg_dir = target_root / song_id
                in_dir.mkdir(parents=True, exist_ok=True)
                tg_dir.mkdir(parents=True, exist_ok=True)
                stem = f"bar{start:04d}"
                out_tg = tg_dir / f"{stem}_drum_kit.npy"
                if out_tg.is_file():
                    continue
                np.save(in_dir / f"{stem}_cond.npy", np.float32(bpm_to_unit(bpm)))
                np.save(in_dir / f"{stem}_time_feel.npy", np.int64(feel_id))
                np.save(in_dir / f"{stem}_genre.npy", genre_vec)
                np.save(in_dir / f"{stem}_density.npy", density)
                np.save(in_dir / f"{stem}_fill.npy", np.float32(0.0))
                np.save(out_tg, packed)
                saved += 1
                stats["n_patches"] += 1
                feel_hist[feel] = int(feel_hist.get(feel, 0)) + 1

            if saved <= 0:
                # ゲート通過でもパッチが取れなければ曲として数えない
                continue

            used_ids.add(id_)
            song_counts[axis] += 1
            stats["n_songs"] += 1
            stats["song_axis_hist"][axis] = int(stats["song_axis_hist"].get(axis, 0)) + 1

        # 有限枠が全て満タン、かつ all 軸もこの shard までで十分回したあとは
        # all は最後まで見る（母数が小さいため）。
        _ = finite_done

    stats["song_counts"] = {k: int(song_counts.get(k, 0)) for k in quotas}
    man_path = pairs_dir / "manifest_midicaps.json"
    man_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    return stats


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--pairs-dir", type=Path, default=DEFAULT_OUT)
    p.add_argument("--min-hits", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--rock", type=int, default=8000)
    p.add_argument("--electronic", type=int, default=8000)
    p.add_argument("--ballad", type=int, default=8000)
    p.add_argument(
        "--jazz-all",
        action="store_true",
        default=True,
        help="jazz は強ゲート通過を全部（既定）",
    )
    p.add_argument(
        "--classical-all",
        action="store_true",
        default=True,
        help="classical は強ゲート通過を全部（既定）",
    )
    # 互換: 旧 --max-patches は無視して警告
    p.add_argument("--max-patches", type=int, default=None, help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.max_patches is not None:
        print(
            f"警告: --max-patches は廃止。軸曲数枠を使います（無視: {args.max_patches})",
            flush=True,
        )
    quotas: dict[str, int | None] = {
        "jazz": None if args.jazz_all else None,
        "classical": None if args.classical_all else None,
        "rock": int(args.rock),
        "electronic": int(args.electronic),
        "ballad": int(args.ballad),
    }
    build_pairs(
        args.pairs_dir,
        song_quota=quotas,
        min_hits=args.min_hits,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
