"""Lakh midicaps-dedup pool → Bass イベント pairs → zip。

1) pool parquet から prog 33–37 候補を列投影＋MIDI抽出
2) 品質ゲート
3) 8小節パッチの (4,T,P) target + ルート骨格 input
4) zip 化（Colab 渡し用）
"""

from __future__ import annotations

import argparse
import io
import json
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import pretty_midi as pm
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem

from makeData.event_schema import (
    BASS_COND_DIM,
    BASS_IN_RANGE_FRAC,
    BASS_MAX_POLY_FRAC,
    BASS_MIN_NOTES,
    BASS_MIN_VEL_UNIQUE,
    BASS_N_TECHNIQUE,
    BASS_PITCH_MAX,
    BASS_PITCH_MIN,
    BASS_PROG_TO_TECHNIQUE,
    BASS_PROGRAMS,
    PATCH_SLOTS,
)

# MidiCaps genre tag → MUSIC_AXES(6): rock/jazz/electronic/classical/energy/ballad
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
_MUSIC_AXES_ORDER = ("rock", "jazz", "electronic", "classical", "energy", "ballad")
_AXIS_IDX = {a: i for i, a in enumerate(_MUSIC_AXES_ORDER)}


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


def _technique_onehot(prog: int) -> np.ndarray:
    vec = np.zeros(BASS_N_TECHNIQUE, dtype=np.float32)
    idx = BASS_PROG_TO_TECHNIQUE.get(int(prog), 0)
    vec[idx] = 1.0
    return vec
from util.density_cond import bpm_to_unit
from util.event_codec import bass_notes_from_instrument, encode_bass_notes

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_OUT = Path(r"c:\Users\kake0\github\研究\data_local\pairs\bass_event_lakh")


def _pick_bass_instrument(midi: pm.PrettyMIDI) -> pm.Instrument | None:
    cands: list[pm.Instrument] = []
    for inst in midi.instruments:
        if inst.is_drum:
            continue
        if int(inst.program) in BASS_PROGRAMS and inst.notes:
            cands.append(inst)
    if not cands:
        return None
    # ノート数最大の1本
    cands.sort(key=lambda i: len(i.notes), reverse=True)
    return cands[0]


def _gate_bass_track(inst: pm.Instrument) -> tuple[bool, str]:
    notes = list(inst.notes)
    if len(notes) < BASS_MIN_NOTES:
        return False, "too_few_notes"
    pitches = np.array([n.pitch for n in notes], dtype=np.int32)
    in_range = ((pitches >= BASS_PITCH_MIN) & (pitches <= BASS_PITCH_MAX)).mean()
    if float(in_range) < BASS_IN_RANGE_FRAC:
        return False, "pitch_range"
    # polyphony: overlapping notes
    events = sorted([(n.start, 1) for n in notes] + [(n.end, -1) for n in notes])
    cur = 0
    poly_time = 0.0
    last_t = events[0][0]
    overlap = 0.0
    total = max(1e-6, notes[-1].end - notes[0].start) if notes else 1.0
    for t, d in events:
        if cur >= 2:
            overlap += max(0.0, t - last_t)
        cur += d
        last_t = t
    if overlap / total > BASS_MAX_POLY_FRAC:
        return False, "poly"
    vels = {int(n.velocity) for n in notes}
    if len(vels) < BASS_MIN_VEL_UNIQUE:
        return False, "flat_vel"
    return True, "ok"


def _estimate_bpm(midi: pm.PrettyMIDI) -> float:
    try:
        tempo = float(midi.estimate_tempo())
        if 40 <= tempo <= 240:
            return tempo
    except Exception:
        pass
    return 120.0


def _root_skeleton_tonal(notes_enc: np.ndarray) -> np.ndarray:
    """target onset から拍頭ルート骨格（cat4=bass）を雑に作る。"""
    # tonal (11,T,P)
    tonal = np.zeros((11, PATCH_SLOTS, 128), dtype=np.float32)
    cat = 4  # bass category
    onset = notes_enc[0]
    for s in range(0, PATCH_SLOTS, 4):  # 拍頭
        window = onset[s : s + 4]
        if not window.any():
            continue
        # first onset pitch in window
        flat = np.argwhere(window > 0.5)
        if len(flat) == 0:
            continue
        local_t, p = int(flat[0][0]), int(flat[0][1])
        tonal[cat, s, p] = 1.0
    return tonal


def _song_already_built(input_root: Path, target_root: Path, song_id: str) -> bool:
    """既存曲はスキップ（tonal と bass_event が1組以上ある）。"""
    in_dir = input_root / song_id
    tg_dir = target_root / song_id
    if not in_dir.is_dir() or not tg_dir.is_dir():
        return False
    for tonal in in_dir.glob("*_tonal.npy"):
        stem = tonal.name.replace("_tonal.npy", "")
        if (tg_dir / f"{stem}_bass_event.npy").is_file():
            return True
    return False


def _load_existing_raw_ids(input_root: Path, target_root: Path) -> set[str]:
    """disk 上の完成曲 id（bass_ 無し）。MIDI再取得判定用。"""
    out: set[str] = set()
    if not input_root.is_dir():
        return out
    for d in input_root.iterdir():
        if not d.is_dir() or not d.name.startswith("bass_"):
            continue
        if _song_already_built(input_root, target_root, d.name):
            out.add(d.name[len("bass_") :])
    return out


def _load_fail_ids(path: Path) -> set[str]:
    if not path.is_file():
        return set()
    return {
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    }


def _append_fail_id(path: Path, id_: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(f"{id_}\n")


def _process_one_song(
    *,
    id_: str,
    midi_bytes: object,
    tempo: object,
    genre_str: str | None = None,
    input_root: Path,
    target_root: Path,
    midi_keep: Path,
    keep_midi: bool,
    stats: dict,
) -> str:
    """成功なら 'ok'、失敗なら理由文字列。"""
    song_id = f"bass_{id_}"
    try:
        raw = bytes(midi_bytes) if not isinstance(midi_bytes, (bytes, bytearray)) else midi_bytes
        midi = pm.PrettyMIDI(io.BytesIO(raw))
    except Exception:
        stats["gate_fail"]["parse"] += 1
        return "parse"
    stats["parsed_ok"] += 1
    bass = _pick_bass_instrument(midi)
    if bass is None:
        stats["gate_fail"]["no_bass_track"] += 1
        return "no_bass_track"
    ok, reason = _gate_bass_track(bass)
    if not ok:
        stats["gate_fail"][reason] += 1
        return reason

    bpm = float(tempo) if tempo and 40 <= float(tempo) <= 240 else _estimate_bpm(midi)
    end_t = float(midi.get_end_time())
    sps = (60.0 / bpm) / 4.0
    total_slots = max(PATCH_SLOTS, int(np.ceil(end_t / sps)))

    # 条件ベクトル（曲単位）
    genre_vec = _genre_to_vec(genre_str)
    technique_vec = _technique_onehot(int(bass.program))
    cond_vec = np.concatenate([genre_vec, technique_vec], axis=0)  # (10,)

    saved = 0
    for start in range(0, max(1, total_slots - PATCH_SLOTS + 1), PATCH_SLOTS):
        notes = bass_notes_from_instrument(
            bass, bpm=bpm, start_slot=start, n_slots=PATCH_SLOTS
        )
        if len(notes) < 4:
            continue
        target = encode_bass_notes(notes, start_slot=start, n_slots=PATCH_SLOTS)
        tonal = _root_skeleton_tonal(target)
        in_dir = input_root / song_id
        tg_dir = target_root / song_id
        in_dir.mkdir(parents=True, exist_ok=True)
        tg_dir.mkdir(parents=True, exist_ok=True)
        stem = f"bar{start:04d}"
        tonal_path = in_dir / f"{stem}_tonal.npy"
        event_path = tg_dir / f"{stem}_bass_event.npy"
        if tonal_path.is_file() and event_path.is_file():
            saved += 1
            stats["n_patches"] += 1
            continue
        try:
            np.save(tonal_path, tonal)
        except OSError as exc:
            raise OSError(
                f"ディスク不足などで保存失敗: {tonal_path} ({exc}). "
                "不要データを消すか max-songs を下げて再実行。"
            ) from exc
        np.save(in_dir / f"{stem}_cond.npy", np.float32(bpm_to_unit(bpm)))
        np.save(in_dir / f"{stem}_genre.npy", genre_vec)
        np.save(in_dir / f"{stem}_technique.npy", technique_vec)
        np.save(in_dir / f"{stem}_bass_cond.npy", cond_vec)  # genre+technique 10-dim
        np.save(event_path, target)
        saved += 1
        stats["n_patches"] += 1

    if saved:
        stats["gated_ok"] += 1
        if keep_midi:
            (midi_keep / f"{id_}.mid").write_bytes(
                bytes(midi_bytes) if not isinstance(midi_bytes, (bytes, bytearray)) else midi_bytes
            )
        return "ok"
    stats["gate_fail"]["no_patch"] += 1
    return "no_patch"


def collect_and_build(
    pairs_dir: Path,
    *,
    max_songs: int | None = None,
    keep_midi: bool = False,
    shard_indices: list[int] | None = None,
) -> dict:
    fs = HfFileSystem()
    meta_cols = ["id", "instrument_numbers_sorted", "tempo", "duration", "genre"]
    if shard_indices is None:
        shard_indices = list(range(8))
    for si in shard_indices:
        if si < 0 or si > 7:
            raise ValueError(f"shard index out of range: {si}")
    shards = [
        (
            si,
            f"datasets/korigamik/lakh-midicaps-dedup/data/pool-{si:05d}-of-00008.parquet",
        )
        for si in shard_indices
    ]

    input_root = pairs_dir / "input"
    target_root = pairs_dir / "target"
    midi_keep = pairs_dir / "midi_gated"
    input_root.mkdir(parents=True, exist_ok=True)
    target_root.mkdir(parents=True, exist_ok=True)
    if keep_midi:
        midi_keep.mkdir(parents=True, exist_ok=True)

    existing_ids = _load_existing_raw_ids(input_root, target_root)
    fail_path = pairs_dir / "gate_fail_ids.txt"
    fail_ids = _load_fail_ids(fail_path)
    print(
        f"[resume] existing_songs={len(existing_ids)} "
        f"known_fails={len(fail_ids)} (MIDI 再取得しない)",
        flush=True,
    )

    stats: dict = {
        "mode": "bass_event_lakh",
        "meta_33or34": 0,
        "parsed_ok": 0,
        "gated_ok": int(len(existing_ids)),
        "skipped_existing": int(len(existing_ids)),
        "skipped_fail": 0,
        "n_patches": 0,
        "gate_fail": Counter(),
        "keep_midi": bool(keep_midi),
        "shards_midi_fetched": 0,
        "shards_midi_skipped": 0,
        "shard_indices": list(shard_indices),
    }

    for si, path in shards:
        if max_songs is not None and stats["gated_ok"] >= max_songs:
            break
        print(f"shard {si}/7 meta ...", flush=True)
        # 1) メタだけ（midi列は読まない）
        meta = pq.read_table(
            f"hf://{path}",
            columns=meta_cols,
            filesystem=fs,
        )
        ids = meta["id"].to_pylist()
        insts = meta["instrument_numbers_sorted"].to_pylist()
        tempos = meta["tempo"].to_pylist()
        try:
            genres = meta["genre"].to_pylist()
        except (KeyError, AttributeError):
            genres = [None] * len(ids)
        del meta

        need_idx: list[int] = []
        for i, (id_, inst_list) in enumerate(zip(ids, insts)):
            inst_list = [int(x) for x in (inst_list or [])]
            # 合意: 33–37 すべて対象
            if not any(p in BASS_PROGRAMS for p in inst_list):
                continue
            stats["meta_33or34"] += 1
            if id_ in existing_ids:
                continue
            if id_ in fail_ids:
                stats["skipped_fail"] += 1
                continue
            need_idx.append(i)

        if not need_idx:
            stats["shards_midi_skipped"] += 1
            print(f"shard {si}/7 midi SKIP (新規0)", flush=True)
            continue

        # 2) 初回と同じ hf:// 一括読み（row-group の fs.open は HF でハングしやすかった）
        print(f"shard {si}/7 midi load need={len(need_idx)} ...", flush=True)
        stats["shards_midi_fetched"] += 1
        midi_table = pq.read_table(
            f"hf://{path}",
            columns=["midi"],
            filesystem=fs,
        )
        midis = midi_table["midi"].to_pylist()
        del midi_table
        print(f"shard {si}/7 midi loaded, process {len(need_idx)}", flush=True)

        new_ok = 0
        for n, i in enumerate(need_idx):
            if max_songs is not None and stats["gated_ok"] >= max_songs:
                break
            id_ = ids[i]
            if id_ in existing_ids or id_ in fail_ids:
                continue
            status = _process_one_song(
                id_=id_,
                midi_bytes=midis[i],
                tempo=tempos[i],
                genre_str=genres[i] if genres else None,
                input_root=input_root,
                target_root=target_root,
                midi_keep=midi_keep,
                keep_midi=keep_midi,
                stats=stats,
            )
            if status == "ok":
                existing_ids.add(id_)
                new_ok += 1
            else:
                fail_ids.add(id_)
                _append_fail_id(fail_path, id_)
            if n == 0 or (n + 1) % 25 == 0 or (n + 1) == len(need_idx):
                print(
                    f"  shard{si} {n+1}/{len(need_idx)} "
                    f"new_ok={new_ok} fail_total={len(fail_ids)} last={status}",
                    flush=True,
                )
        del midis

    stats["gate_fail"] = dict(stats["gate_fail"])
    (pairs_dir / "manifest.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    return stats


def zip_pairs(pairs_dir: Path, zip_path: Path) -> None:
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in pairs_dir.rglob("*"):
            if path.is_file() and path.suffix.lower() in {".npy", ".json"}:
                # midi_gated は zip に入れない（重い）
                if "midi_gated" in path.parts:
                    continue
                zf.write(path, path.relative_to(pairs_dir).as_posix())
    print(f"zip={zip_path} size_mb={zip_path.stat().st_size/1e6:.1f}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--pairs-dir", type=Path, default=DEFAULT_OUT)
    p.add_argument("--max-songs", type=int, default=None)
    p.add_argument("--zip-out", type=Path, default=None)
    p.add_argument("--skip-build", action="store_true")
    p.add_argument(
        "--keep-midi",
        action="store_true",
        help="ゲート通過MIDIを midi_gated に残す（監査用。既定は保存しない）",
    )
    p.add_argument(
        "--shards",
        type=str,
        default=None,
        help="処理する shard 番号（例: 7 または 0,7）。省略時は 0-7 全部",
    )
    args = p.parse_args()
    shard_indices = None
    if args.shards:
        shard_indices = [int(x.strip()) for x in str(args.shards).split(",") if x.strip() != ""]
    if not args.skip_build:
        collect_and_build(
            args.pairs_dir,
            max_songs=args.max_songs,
            keep_midi=args.keep_midi,
            shard_indices=shard_indices,
        )
    zip_path = args.zip_out or (args.pairs_dir.parent / "bass_event_lakh.zip")
    zip_pairs(args.pairs_dir, zip_path)


if __name__ == "__main__":
    main()
