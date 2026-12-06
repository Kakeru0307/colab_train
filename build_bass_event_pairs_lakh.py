"""Lakh midicaps-dedup pool → Bass イベント pairs → zip。

1) pool parquet から prog 33–37 候補を列投影＋MIDI抽出
2) 品質ゲート
3) 8小節パッチの target はノート一覧 (N,5) float32（slot, pitch, delta, dur, vel）
   学習時に (4,T,128) へ戻す。入力 tonal は保存せず onset から再構成
4) zip 化（Colab 渡し用）

--max-songs あり（既定）:
  prog 比率 fretless 7割 / slap 2割 / finger·pick 1割。
  例: max_songs=10000 → 枠 7000 / 2000 / 1000。
  （slap 母集団が薄ければその枠は満タン前に終わる。他枠へ移さない）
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
from util.event_codec import (
    bass_event_to_tensor,
    bass_notes_from_instrument,
    encode_bass_notes,
    pack_bass_events,
)

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_OUT = Path(r"c:\Users\kake0\github\研究\data_local\pairs\bass_event_lakh")


BASS_PROG_FRETLESS = frozenset({35})
BASS_PROG_SLAP = frozenset({36, 37})
BASS_PROG_COMMON = frozenset({33, 34})  # finger / pick
BASS_PROG_RARE = BASS_PROG_FRETLESS | BASS_PROG_SLAP

def _pick_bass_instrument(
    midi: pm.PrettyMIDI,
    *,
    prefer_programs: frozenset[int] | None = None,
) -> pm.Instrument | None:
    cands: list[pm.Instrument] = []
    for inst in midi.instruments:
        if inst.is_drum:
            continue
        if int(inst.program) in BASS_PROGRAMS and inst.notes:
            cands.append(inst)
    if not cands:
        return None
    if prefer_programs:
        preferred = [i for i in cands if int(i.program) in prefer_programs]
        if preferred:
            cands = preferred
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


def _rewrite_sparse_event(event_path: Path, tonal_path: Path) -> None:
    """密な (4,T,128) をノート一覧へ置換し、対の tonal を消す。"""
    dense = np.load(event_path)
    if getattr(dense, "ndim", 0) != 3:
        return
    packed = pack_bass_events(bass_event_to_tensor(dense))
    del dense
    tmp = event_path.with_name(event_path.name + ".writing.npy")
    np.save(tmp, packed)
    tmp.replace(event_path)
    tonal_path.unlink(missing_ok=True)


def _compact_existing_dense(input_root: Path, target_root: Path) -> int:
    """再開時、既にある密な bass_event をノート一覧にして空きを戻す。"""
    if not target_root.is_dir():
        return 0
    n = 0
    for event_path in target_root.rglob("*_bass_event.npy"):
        if event_path.name.endswith(".writing.npy"):
            continue
        head = np.load(event_path)
        is_dense = getattr(head, "ndim", 0) == 3
        del head
        if not is_dense:
            continue
        rel = event_path.relative_to(target_root)
        stem = event_path.name.replace("_bass_event.npy", "")
        tonal_path = input_root / rel.parent / f"{stem}_tonal.npy"
        _rewrite_sparse_event(event_path, tonal_path)
        n += 1
    if n:
        print(f"[compact] dense float grid → note list: {n}", flush=True)
    return n


def _song_already_built(input_root: Path, target_root: Path, song_id: str) -> bool:
    """既存曲はスキップ（bass_event と cond が1組以上ある）。"""
    in_dir = input_root / song_id
    tg_dir = target_root / song_id
    if not in_dir.is_dir() or not tg_dir.is_dir():
        return False
    for event in tg_dir.glob("*_bass_event.npy"):
        if event.name.endswith(".writing.npy"):
            continue
        stem = event.name.replace("_bass_event.npy", "")
        if (in_dir / f"{stem}_bass_cond.npy").is_file() or (in_dir / f"{stem}_cond.npy").is_file():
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
    prefer_programs: frozenset[int] | None = None,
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
    bass = _pick_bass_instrument(midi, prefer_programs=prefer_programs)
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
        packed = pack_bass_events(target)
        in_dir = input_root / song_id
        tg_dir = target_root / song_id
        in_dir.mkdir(parents=True, exist_ok=True)
        tg_dir.mkdir(parents=True, exist_ok=True)
        stem = f"bar{start:04d}"
        tonal_path = in_dir / f"{stem}_tonal.npy"
        event_path = tg_dir / f"{stem}_bass_event.npy"
        if event_path.is_file():
            head = np.load(event_path)
            is_dense = getattr(head, "ndim", 0) == 3
            del head
            if is_dense:
                _rewrite_sparse_event(event_path, tonal_path)
            elif tonal_path.is_file():
                tonal_path.unlink(missing_ok=True)
            saved += 1
            stats["n_patches"] += 1
            continue
        np.save(in_dir / f"{stem}_cond.npy", np.float32(bpm_to_unit(bpm)))
        np.save(in_dir / f"{stem}_genre.npy", genre_vec)
        np.save(in_dir / f"{stem}_technique.npy", technique_vec)
        np.save(in_dir / f"{stem}_bass_cond.npy", cond_vec)  # genre+technique 10-dim
        try:
            np.save(event_path, packed)
        except OSError as exc:
            raise OSError(
                f"ディスク不足などで保存失敗: {event_path} ({exc}). "
                "不要データを消すか max-songs を下げて再実行。"
            ) from exc
        tonal_path.unlink(missing_ok=True)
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


def _quota_caps(
    max_songs: int,
    *,
    cap_fretless: int | None,
    cap_slap: int | None,
    cap_common: int | None,
) -> dict[str, int]:
    """文どおり 7:2:1 → fretless / slap / finger·pick。他枠へ振り替えない。"""
    if cap_fretless is None and cap_slap is None and cap_common is None:
        n_f = int(round(max_songs * 0.7))
        n_s = int(round(max_songs * 0.2))
        n_c = int(max_songs) - n_f - n_s  # 端数は 1割側
        return {"fretless": n_f, "slap": n_s, "common": n_c}
    n_f = int(cap_fretless if cap_fretless is not None else int(round(max_songs * 0.7)))
    n_s = int(cap_slap if cap_slap is not None else int(round(max_songs * 0.2)))
    n_c = int(
        cap_common
        if cap_common is not None
        else max(0, int(max_songs) - n_f - n_s)
    )
    if n_f + n_s + n_c <= 0:
        raise ValueError("quota caps sum must be > 0")
    return {"fretless": n_f, "slap": n_s, "common": n_c}


def collect_and_build(
    pairs_dir: Path,
    *,
    max_songs: int | None = None,
    keep_midi: bool = False,
    shard_indices: list[int] | None = None,
    cap_fretless: int | None = None,
    cap_slap: int | None = None,
    cap_common: int | None = None,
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

    _compact_existing_dense(input_root, target_root)
    existing_ids = _load_existing_raw_ids(input_root, target_root)
    fail_path = pairs_dir / "gate_fail_ids.txt"
    fail_ids = _load_fail_ids(fail_path)
    print(
        f"[resume] existing_songs={len(existing_ids)} "
        f"known_fails={len(fail_ids)} (MIDI 再取得しない)",
        flush=True,
    )

    if max_songs is not None:
        caps = _quota_caps(
            max_songs,
            cap_fretless=cap_fretless,
            cap_slap=cap_slap,
            cap_common=cap_common,
        )
        phases: list[tuple[str, frozenset[int], str]] = [
            ("fretless_35", BASS_PROG_FRETLESS, "fretless"),
            ("slap_36_37", BASS_PROG_SLAP, "slap"),
            ("common_33_34", BASS_PROG_COMMON, "common"),
        ]
    else:
        caps = {"fretless": 10**9, "slap": 10**9, "common": 10**9}
        phases = [("all_33_37", frozenset(BASS_PROGRAMS), "all")]

    bucket_ok = {"fretless": 0, "slap": 0, "common": 0, "all": 0}

    stats: dict = {
        "mode": "bass_event_lakh",
        "max_songs": max_songs,
        "quota": {
            "caps": caps if max_songs else None,
            "note": "7:2:1 fretless/slap/finger-pick; max=10000 → 7000/2000/1000",
        },
        "phases": [name for name, _, _ in phases],
        "meta_candidates": 0,
        "parsed_ok": 0,
        "gated_ok": int(len(existing_ids)),
        "gated_by_bucket": dict(bucket_ok),
        "skipped_existing": int(len(existing_ids)),
        "skipped_fail": 0,
        "n_patches": 0,
        "gate_fail": Counter(),
        "keep_midi": bool(keep_midi),
        "shards_midi_fetched": 0,
        "shards_midi_skipped": 0,
        "shard_indices": list(shard_indices),
    }

    for phase_name, allow_progs, bucket in phases:
        if bucket != "all" and bucket_ok[bucket] >= caps[bucket]:
            print(f"=== skip phase {phase_name} (cap {caps[bucket]} filled)", flush=True)
            continue
        print(
            f"=== phase {phase_name} allow={sorted(allow_progs)} "
            f"bucket={bucket_ok.get(bucket, 0)}"
            + (f"/{caps[bucket]}" if max_songs is not None and bucket != "all" else "")
            + f" total_gated={stats['gated_ok']}",
            flush=True,
        )
        for si, path in shards:
            if bucket != "all" and bucket_ok[bucket] >= caps[bucket]:
                break
            if max_songs is not None and stats["gated_ok"] >= max_songs:
                break
            print(f"shard {si}/7 meta [{phase_name}] ...", flush=True)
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
                if not any(p in allow_progs for p in inst_list):
                    continue
                stats["meta_candidates"] += 1
                if id_ in existing_ids:
                    continue
                if id_ in fail_ids:
                    stats["skipped_fail"] += 1
                    continue
                need_idx.append(i)

            if not need_idx:
                stats["shards_midi_skipped"] += 1
                print(f"shard {si}/7 midi SKIP [{phase_name}] (新規0)", flush=True)
                continue

            print(
                f"shard {si}/7 midi load [{phase_name}] need={len(need_idx)} ...",
                flush=True,
            )
            stats["shards_midi_fetched"] += 1
            midi_table = pq.read_table(
                f"hf://{path}",
                columns=["midi"],
                filesystem=fs,
            )
            midis = midi_table["midi"].to_pylist()
            del midi_table
            print(
                f"shard {si}/7 midi loaded [{phase_name}], process {len(need_idx)}",
                flush=True,
            )

            new_ok = 0
            for n, i in enumerate(need_idx):
                if bucket != "all" and bucket_ok[bucket] >= caps[bucket]:
                    break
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
                    prefer_programs=allow_progs,
                )
                if status == "ok":
                    existing_ids.add(id_)
                    new_ok += 1
                    bucket_ok[bucket] = bucket_ok.get(bucket, 0) + 1
                else:
                    # 今の枠で落ちても、後続枠の prog があれば再試行
                    inst_here = [int(x) for x in (insts[i] or [])]
                    later: set[int] = set()
                    if bucket == "fretless":
                        later = set(BASS_PROG_SLAP | BASS_PROG_COMMON)
                    elif bucket == "slap":
                        later = set(BASS_PROG_COMMON)
                    can_retry = bool(later) and any(p in later for p in inst_here)
                    if not can_retry:
                        fail_ids.add(id_)
                        _append_fail_id(fail_path, id_)
                if n == 0 or (n + 1) % 25 == 0 or (n + 1) == len(need_idx):
                    print(
                        f"  shard{si}[{phase_name}] {n+1}/{len(need_idx)} "
                        f"new_ok={new_ok} bucket={bucket_ok.get(bucket, 0)} "
                        f"gated={stats['gated_ok']} fail_total={len(fail_ids)} "
                        f"last={status}",
                        flush=True,
                    )
            del midis

    stats["gated_by_bucket"] = {k: int(v) for k, v in bucket_ok.items() if v or k != "all"}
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
    p.add_argument(
        "--cap-fretless",
        type=int,
        default=None,
        help="fretless(35) 絶対枠（省略時は max_songs×7割）",
    )
    p.add_argument(
        "--cap-slap",
        type=int,
        default=None,
        help="slap(36–37) 絶対枠（省略時は max_songs×2割）",
    )
    p.add_argument(
        "--cap-common",
        type=int,
        default=None,
        help="finger/pick(33–34) 絶対枠（省略時は max_songs×1割）",
    )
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
            cap_fretless=args.cap_fretless,
            cap_slap=args.cap_slap,
            cap_common=args.cap_common,
        )
    zip_path = args.zip_out or (args.pairs_dir.parent / "bass_event_lakh.zip")
    zip_pairs(args.pairs_dir, zip_path)


if __name__ == "__main__":
    main()
