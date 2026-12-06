"""MIDI ドラムから time_feel 4値を計算する。

合意（ログ）:
  straight_8 / straight_16 / swing / half
  style→BEAT_TYPES 12箱には落とさない。
  パターンの幅は z（CVAE）が担う。
"""

from __future__ import annotations

from collections import Counter

import numpy as np
import pretty_midi as pm

# 確定 4値（順序=one-hot index）
TIME_FEEL_TYPES: tuple[str, ...] = (
    "straight_8",
    "straight_16",
    "swing",
    "half",
)
TIME_FEEL_DIM: int = len(TIME_FEEL_TYPES)  # 4
_FEEL_IDX: dict[str, int] = {n: i for i, n in enumerate(TIME_FEEL_TYPES)}

_KICK = {35, 36}
_SNARE = {37, 38, 39, 40}
_HH = {22, 42, 44, 46}

# 旧 BEAT_TYPES / song_form 名 → 4値（推論互換）
_LEGACY_BEAT_TO_FEEL: dict[str, str] = {
    "eight_basic": "straight_8",
    "four_floor": "straight_8",
    "ballad_sparse": "straight_8",
    "tresillo": "straight_8",
    "reggae": "straight_8",
    "metal_double": "straight_16",
    "sixteen_basic": "straight_16",
    "sixteen_funk": "straight_16",
    "disco": "straight_16",
    "shuffle_eight": "swing",
    "halftime_shuffle": "half",
    "halftime": "half",
    # すでに 4値名ならそのまま
    "straight_8": "straight_8",
    "straight_16": "straight_16",
    "swing": "swing",
    "half": "half",
}


def time_feel_to_id(name: str) -> int:
    feel = _LEGACY_BEAT_TO_FEEL.get(str(name), "straight_8")
    if feel not in _FEEL_IDX:
        feel = "straight_8"
    return int(_FEEL_IDX[feel])


def make_time_feel_onehot_map(
    feel_id: int,
    *,
    height: int,
    width: int,
) -> np.ndarray:
    """(4,H,W) one-hot 定数マップ。"""
    out = np.zeros((TIME_FEEL_DIM, height, width), dtype=np.float32)
    idx = int(feel_id)
    if not (0 <= idx < TIME_FEEL_DIM):
        raise ValueError(f"time_feel id out of range: {feel_id}")
    out[idx] = 1.0
    return out


def _drum_notes(midi: pm.PrettyMIDI) -> list[pm.Note]:
    notes: list[pm.Note] = []
    insts = [i for i in midi.instruments if i.is_drum and i.notes]
    if not insts:
        insts = [i for i in midi.instruments if i.notes]
    for inst in insts:
        notes.extend(inst.notes)
    return notes


def _phase_in_beat(t: float, bpm: float) -> float:
    beat = 60.0 / max(float(bpm), 1e-6)
    return float((t / beat) % 1.0)


def _beat_index(t: float, bpm: float) -> int:
    beat = 60.0 / max(float(bpm), 1e-6)
    return int(np.floor(t / beat))


def infer_time_feel_from_midi(
    midi: pm.PrettyMIDI,
    *,
    bpm: float,
    t0: float = 0.0,
    t1: float | None = None,
) -> str:
    """区間 [t0,t1) → TIME_FEEL_TYPES のいずれか。"""
    if t1 is None:
        t1 = float(midi.get_end_time())
    bpm = float(bpm) if bpm > 0 else 120.0
    beat = 60.0 / bpm
    notes = [n for n in _drum_notes(midi) if t0 <= float(n.start) < t1]
    if len(notes) < 4:
        return "straight_8"

    snares = [n for n in notes if int(n.pitch) in _SNARE]
    hats = [n for n in notes if int(n.pitch) in _HH]
    grid = hats if len(hats) >= 4 else notes

    phases = [_phase_in_beat(float(n.start) - t0, bpm) for n in grid]
    n_ph = max(len(phases), 1)

    def near(p: float, c: float, tol: float = 0.08) -> bool:
        return abs(p - c) < tol or abs(p - c - 1.0) < tol

    frac16 = sum(1 for p in phases if near(p, 0.25) or near(p, 0.75)) / n_ph
    frac8_off = sum(1 for p in phases if near(p, 0.5, 0.10)) / n_ph
    is_sixteen = frac16 >= 0.18 and frac16 >= frac8_off * 0.6

    swing = False
    if not is_sixteen:
        off_phases = [p for p in phases if 0.40 < p < 0.80]
        if len(off_phases) >= 3:
            med = float(np.median(off_phases))
            if 0.58 <= med <= 0.78:
                swing = True

    half = False
    if len(snares) >= 2:
        sn_beats = [(_beat_index(float(n.start) - t0, bpm) % 4) for n in snares]
        c = Counter(sn_beats)
        on_3 = c.get(2, 0)
        on_24 = c.get(1, 0) + c.get(3, 0)
        if on_3 >= on_24 and on_3 >= 2:
            half = True

    # 優先: half > swing > 16 > 8（合意の4値のみ）
    if half:
        return "half"
    if swing:
        return "swing"
    if is_sixteen:
        return "straight_16"
    return "straight_8"


def infer_time_feel_for_patch(
    midi: pm.PrettyMIDI,
    *,
    bpm: float,
    start_slot: int,
    n_slots: int,
) -> str:
    sps = (60.0 / float(bpm)) / 4.0
    t0 = float(start_slot) * sps
    t1 = float(start_slot + n_slots) * sps
    name = infer_time_feel_from_midi(midi, bpm=bpm, t0=t0, t1=t1)
    if name not in _FEEL_IDX:
        return "straight_8"
    return name
