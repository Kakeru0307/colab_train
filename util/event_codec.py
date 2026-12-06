"""スロット・イベント ↔ (C,T,P) テンソル／MIDIノート。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pretty_midi as pm

from makeData.event_schema import (
    BASS_DELTA_CH,
    BASS_DUR_CH,
    BASS_DUR_MAX_TICKS,
    BASS_EVENT_CHANNELS,
    BASS_ONSET_CH,
    BASS_PITCH_MAX,
    BASS_PITCH_MIN,
    BASS_VEL_CH,
    DELTA_T_MAX,
    DELTA_T_MIN,
    DRUM_DELTA_CH,
    DRUM_EVENT_CHANNELS,
    DRUM_FIXED_DURATION_TICKS,
    DRUM_KIT_24_PITCHES,
    DRUM_K_PITCHES,
    DRUM_ONSET_CH,
    DRUM_VEL_CH,
    N_DRUM_KIT,
    PATCH_SLOTS,
    SLOTS_PER_BAR,
    clamp_delta_t,
    delta_t_to_unit,
    map_gm_to_kit24,
    map_roland_to_k,
    unit_to_delta_t,
)


@dataclass(frozen=True)
class DrumHit:
    slot: int
    k: int
    delta_t: float
    velocity: float  # 0-1


@dataclass(frozen=True)
class BassNote:
    slot: int
    pitch: int
    delta_t: float
    velocity: float  # 0-1
    duration_ticks: int


def _seconds_per_slot(bpm: float) -> float:
    # 16th note at bpm
    return (60.0 / float(bpm)) / 4.0


def drum_hits_from_pretty_midi(
    midi: pm.PrettyMIDI,
    *,
    bpm: float,
    start_slot: int = 0,
    n_slots: int = PATCH_SLOTS,
) -> list[DrumHit]:
    """GMD MIDI → DrumHit（Roland map）。"""
    sps = _seconds_per_slot(bpm)
    t0 = float(start_slot) * sps
    t1 = float(start_slot + n_slots) * sps
    hits: list[DrumHit] = []
    for inst in midi.instruments:
        if not inst.is_drum and inst.program != 0:
            # GMD は channel 10; pretty_midi は is_drum True が多い
            pass
        notes = inst.notes
        for n in notes:
            if n.start < t0 or n.start >= t1:
                continue
            k = map_roland_to_k(int(n.pitch))
            if k is None:
                continue
            rel = (float(n.start) - t0) / sps
            slot_local = int(np.floor(rel + 1e-8))
            if slot_local < 0 or slot_local >= n_slots:
                continue
            dt = clamp_delta_t(rel - float(slot_local))
            vel = float(np.clip(n.velocity / 127.0, 0.0, 1.0))
            hits.append(
                DrumHit(
                    slot=start_slot + slot_local,
                    k=k,
                    delta_t=dt,
                    velocity=vel,
                )
            )
    return hits


def encode_drum_hits(
    hits: list[DrumHit],
    *,
    start_slot: int = 0,
    n_slots: int = PATCH_SLOTS,
) -> np.ndarray:
    """→ (3, T, 128) float32。旧 event 表現（互換用）。"""
    out = np.zeros((DRUM_EVENT_CHANNELS, n_slots, 128), dtype=np.float32)
    for h in hits:
        s = int(h.slot) - int(start_slot)
        if s < 0 or s >= n_slots:
            continue
        pitch = int(DRUM_K_PITCHES[h.k])
        # 同一 (slot,k) は後勝ち（vel 大きい方を残す）
        if out[DRUM_ONSET_CH, s, pitch] > 0 and out[DRUM_VEL_CH, s, pitch] >= h.velocity:
            continue
        out[DRUM_ONSET_CH, s, pitch] = 1.0
        out[DRUM_DELTA_CH, s, pitch] = delta_t_to_unit(h.delta_t)
        out[DRUM_VEL_CH, s, pitch] = float(h.velocity)
    return out


def encode_drum_kit24(
    midi: pm.PrettyMIDI,
    *,
    bpm: float,
    start_slot: int = 0,
    n_slots: int = PATCH_SLOTS,
) -> tuple[np.ndarray, int]:
    """→ ((24,T,128) float32 vel/onset, n_hits)。合意の kit 24ch 表現。"""
    sps = _seconds_per_slot(bpm)
    t0 = float(start_slot) * sps
    t1 = float(start_slot + n_slots) * sps
    out = np.zeros((N_DRUM_KIT, n_slots, 128), dtype=np.float32)
    n_hits = 0
    drum_insts = [inst for inst in midi.instruments if inst.is_drum and inst.notes]
    if not drum_insts:
        # GMD 一部は is_drum 未設定 → 全ノートを GM kit マップで拾う
        drum_insts = [inst for inst in midi.instruments if inst.notes]
    for inst in drum_insts:
        for n in inst.notes:
            if n.start < t0 or n.start >= t1:
                continue
            kit = map_gm_to_kit24(int(n.pitch))
            if kit is None:
                continue
            rel = (float(n.start) - t0) / sps
            s = int(np.floor(rel))
            if s < 0 or s >= n_slots:
                continue
            vel = float(np.clip(n.velocity / 127.0, 0.0, 1.0))
            # 幅方向は 0 列に集約（U-Net 空間サイズは 128 維持）
            if out[kit, s, 0] >= vel:
                continue
            out[kit, s, 0] = vel
            n_hits += 1
    return out, n_hits


def pack_drum_kit24(tensor: np.ndarray) -> np.ndarray:
    """(24,T,128) → (N,3) float32。列は kit, slot, vel。

    ヒットは幅0列に集約されている前提。vel はテンソル上の float32 をそのまま。
    """
    arr = np.asarray(tensor, dtype=np.float32)
    if arr.ndim != 3 or int(arr.shape[0]) != N_DRUM_KIT:
        raise ValueError(f"drum kit must be ({N_DRUM_KIT},T,128), got {arr.shape}")
    kits, slots = np.nonzero(arr[:, :, 0] > 0.0)
    packed = np.empty((int(kits.shape[0]), 3), dtype=np.float32)
    if kits.shape[0] == 0:
        return packed
    packed[:, 0] = kits.astype(np.float32)
    packed[:, 1] = slots.astype(np.float32)
    packed[:, 2] = arr[kits, slots, 0]
    return packed


def unpack_drum_kit24(
    packed: np.ndarray,
    *,
    n_slots: int = PATCH_SLOTS,
) -> np.ndarray:
    """(N,3) → (24,T,128) float32。vel は幅0列へ。"""
    arr = np.asarray(packed, dtype=np.float32)
    out = np.zeros((N_DRUM_KIT, int(n_slots), 128), dtype=np.float32)
    if arr.size == 0:
        return out
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError(f"drum kit notes must be (N,3), got {arr.shape}")
    kits = arr[:, 0].astype(np.int32)
    slots = arr[:, 1].astype(np.int32)
    ok = (
        (kits >= 0)
        & (kits < N_DRUM_KIT)
        & (slots >= 0)
        & (slots < int(n_slots))
    )
    kits = kits[ok]
    slots = slots[ok]
    vels = arr[ok, 2]
    out[kits, slots, 0] = vels
    return out


def drum_kit_to_tensor(arr: np.ndarray) -> np.ndarray:
    """保存形を学習テンソル (24,T,128) float32 にする。密な旧ファイルも読む。"""
    raw = np.asarray(arr)
    if raw.ndim == 3 and int(raw.shape[0]) == N_DRUM_KIT:
        return raw.astype(np.float32, copy=False)
    if raw.ndim == 2 and int(raw.shape[1]) == 3:
        return unpack_drum_kit24(raw)
    raise ValueError(f"unexpected drum kit shape {raw.shape}")


def kit24_to_drum_roll(
    kit: np.ndarray,
    *,
    onset_th: float = 0.35,
) -> tuple[np.ndarray, np.ndarray]:
    """(24,T,W) → (T,128) drum grid + velocity。1 ドラムロール用。"""
    arr = np.asarray(kit, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr[:, :, np.newaxis]
    n_ch, t_len, _ = arr.shape
    drum = np.zeros((t_len, 128), dtype=np.int32)
    vel = np.zeros((t_len, 128), dtype=np.float32)
    for ch in range(min(n_ch, N_DRUM_KIT)):
        pitch = int(DRUM_KIT_24_PITCHES[ch])
        # チャンネル内の max（幅方向）
        score = arr[ch].max(axis=-1)
        for s in range(t_len):
            v = float(score[s])
            if v < float(onset_th):
                continue
            drum[s, pitch] = 1
            vel[s, pitch] = v
    return drum, vel


def _local_max_mask(score: np.ndarray) -> np.ndarray:
    """1D スコアの狭義局所最大。絶対しきい値は使わない。"""
    s = np.asarray(score, dtype=np.float32).reshape(-1)
    t = int(s.shape[0])
    mask = np.zeros(t, dtype=bool)
    if t == 0:
        return mask
    if t == 1:
        mask[0] = True
        return mask
    if s[0] > s[1]:
        mask[0] = True
    if s[t - 1] > s[t - 2]:
        mask[t - 1] = True
    for i in range(1, t - 1):
        if s[i] > s[i - 1] and s[i] > s[i + 1]:
            mask[i] = True
    return mask


# 小節(=16 slot)あたりの上限。値しきい値ではなく密度の構造制約。
_DRUM_MAX_HITS_PER_BAR: dict[int, int] = {
    0: 4,  # kick
    1: 4,  # snare
    2: 8,  # chh
    3: 4,  # ohh
    4: 2,
    5: 2,
    6: 2,
    7: 2,  # crash
    8: 4,  # ride
}


def decode_drum_tensor(
    tensor: np.ndarray,
    *,
    force_delta_zero: bool = True,
) -> list[DrumHit]:
    """(3,T,P) → hits。

    イベント化は各 k の時間方向局所最大のみ（onset_th なし）。
    既定では Δt=0（16分スロット位置）。
    """
    arr = np.asarray(tensor, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[0] < 3:
        raise ValueError(f"expected (3,T,P), got {arr.shape}")
    _, t_len, _ = arr.shape
    hits: list[DrumHit] = []
    for k, pitch in enumerate(DRUM_K_PITCHES):
        score = arr[DRUM_ONSET_CH, :, int(pitch)]
        peaks = _local_max_mask(score)
        # 小節ごとにスコア上位だけ残す
        max_per_bar = int(_DRUM_MAX_HITS_PER_BAR.get(k, 4))
        keep = np.zeros(t_len, dtype=bool)
        for bar0 in range(0, t_len, SLOTS_PER_BAR):
            bar1 = min(t_len, bar0 + SLOTS_PER_BAR)
            idx = np.where(peaks[bar0:bar1])[0] + bar0
            if idx.size == 0:
                continue
            if idx.size > max_per_bar:
                order = np.argsort(score[idx])[::-1][:max_per_bar]
                idx = idx[order]
            keep[idx] = True
        for s in np.where(keep)[0]:
            s = int(s)
            if force_delta_zero:
                dt = 0.0
            else:
                dt = unit_to_delta_t(float(arr[DRUM_DELTA_CH, s, pitch]))
            hits.append(
                DrumHit(
                    slot=s,
                    k=k,
                    delta_t=dt,
                    velocity=float(np.clip(arr[DRUM_VEL_CH, s, pitch], 0.0, 1.0)),
                )
            )
    hits.sort(key=lambda h: (h.slot, h.k))
    return hits


def drum_hits_to_pretty_midi(
    hits: list[DrumHit],
    *,
    bpm: float,
) -> pm.PrettyMIDI:
    sps = _seconds_per_slot(bpm)
    midi = pm.PrettyMIDI(initial_tempo=bpm)
    inst = pm.Instrument(program=0, is_drum=True, name="Drums")
    for h in hits:
        start = (float(h.slot) + float(h.delta_t)) * sps
        dur_ticks = int(DRUM_FIXED_DURATION_TICKS.get(h.k, 1))
        end = start + dur_ticks * sps
        inst.notes.append(
            pm.Note(
                velocity=int(np.clip(round(h.velocity * 127.0), 1, 127)),
                pitch=int(DRUM_K_PITCHES[h.k]),
                start=float(start),
                end=float(max(end, start + 1e-3)),
            )
        )
    midi.instruments.append(inst)
    return midi


def bass_notes_from_instrument(
    inst: pm.Instrument,
    *,
    bpm: float,
    start_slot: int = 0,
    n_slots: int = PATCH_SLOTS,
) -> list[BassNote]:
    sps = _seconds_per_slot(bpm)
    t0 = float(start_slot) * sps
    t1 = float(start_slot + n_slots) * sps
    notes: list[BassNote] = []
    for n in inst.notes:
        if n.start < t0 or n.start >= t1:
            continue
        pitch = int(n.pitch)
        if pitch < BASS_PITCH_MIN - 5 or pitch > BASS_PITCH_MAX + 5:
            continue
        pitch = int(np.clip(pitch, BASS_PITCH_MIN, BASS_PITCH_MAX))
        rel = (float(n.start) - t0) / sps
        slot_local = int(np.floor(rel + 1e-8))
        if slot_local < 0 or slot_local >= n_slots:
            continue
        dt = clamp_delta_t(rel - float(slot_local))
        dur_ticks = int(
            np.clip(round((float(n.end) - float(n.start)) / sps), 1, BASS_DUR_MAX_TICKS)
        )
        notes.append(
            BassNote(
                slot=start_slot + slot_local,
                pitch=pitch,
                delta_t=dt,
                velocity=float(np.clip(n.velocity / 127.0, 0.0, 1.0)),
                duration_ticks=dur_ticks,
            )
        )
    return notes


def encode_bass_notes(
    notes: list[BassNote],
    *,
    start_slot: int = 0,
    n_slots: int = PATCH_SLOTS,
) -> np.ndarray:
    """→ (4,T,128)。スロット単音。"""
    out = np.zeros((BASS_EVENT_CHANNELS, n_slots, 128), dtype=np.float32)
    for n in notes:
        s = int(n.slot) - int(start_slot)
        if s < 0 or s >= n_slots:
            continue
        p = int(n.pitch)
        if out[BASS_ONSET_CH, s, p] > 0 and out[BASS_VEL_CH, s, p] >= n.velocity:
            continue
        if out[BASS_ONSET_CH, s].any():
            out[:, s, :] = 0.0
        out[BASS_ONSET_CH, s, p] = 1.0
        out[BASS_DELTA_CH, s, p] = delta_t_to_unit(n.delta_t)
        out[BASS_DUR_CH, s, p] = float(n.duration_ticks) / float(BASS_DUR_MAX_TICKS)
        out[BASS_VEL_CH, s, p] = float(n.velocity)
    return out


def pack_bass_events(tensor: np.ndarray) -> np.ndarray:
    """(4,T,128) → (N,5) float32。列は slot, pitch, delta, dur, vel。

    onset が立っているマスだけ残す。delta / dur / vel はテンソル上の float32 をそのままコピーする。
    """
    arr = np.asarray(tensor, dtype=np.float32)
    ss, pp = np.nonzero(arr[BASS_ONSET_CH] > 0.5)
    packed = np.empty((int(ss.shape[0]), 5), dtype=np.float32)
    if ss.shape[0] == 0:
        return packed
    packed[:, 0] = ss.astype(np.float32)
    packed[:, 1] = pp.astype(np.float32)
    packed[:, 2] = arr[BASS_DELTA_CH, ss, pp]
    packed[:, 3] = arr[BASS_DUR_CH, ss, pp]
    packed[:, 4] = arr[BASS_VEL_CH, ss, pp]
    return packed


def unpack_bass_events(
    packed: np.ndarray,
    *,
    n_slots: int = PATCH_SLOTS,
) -> np.ndarray:
    """(N,5) → (4,T,128) float32。onset は 1、残り3列は保存値のまま。"""
    arr = np.asarray(packed, dtype=np.float32)
    out = np.zeros((BASS_EVENT_CHANNELS, int(n_slots), 128), dtype=np.float32)
    if arr.size == 0:
        return out
    if arr.ndim != 2 or arr.shape[1] != 5:
        raise ValueError(f"bass event notes must be (N,5), got {arr.shape}")
    slots = arr[:, 0].astype(np.int32)
    pitches = arr[:, 1].astype(np.int32)
    ok = (slots >= 0) & (slots < int(n_slots)) & (pitches >= 0) & (pitches < 128)
    slots = slots[ok]
    pitches = pitches[ok]
    kept = arr[ok]
    out[BASS_ONSET_CH, slots, pitches] = np.float32(1.0)
    out[BASS_DELTA_CH, slots, pitches] = kept[:, 2]
    out[BASS_DUR_CH, slots, pitches] = kept[:, 3]
    out[BASS_VEL_CH, slots, pitches] = kept[:, 4]
    return out


def bass_event_to_tensor(arr: np.ndarray) -> np.ndarray:
    """保存形を学習テンソル (4,T,128) float32 にする。密な旧ファイルも読む。"""
    raw = np.asarray(arr)
    if raw.ndim == 3 and int(raw.shape[0]) == BASS_EVENT_CHANNELS:
        return raw.astype(np.float32, copy=False)
    if raw.ndim == 2 and int(raw.shape[1]) == 5:
        return unpack_bass_events(raw)
    raise ValueError(f"unexpected bass event shape {raw.shape}")


def root_skeleton_tonal(notes_enc: np.ndarray) -> np.ndarray:
    """target onset から拍頭ルート骨格（cat4=bass）を作る。"""
    tonal = np.zeros((11, PATCH_SLOTS, 128), dtype=np.float32)
    cat = 4  # bass category
    onset = notes_enc[0]
    for s in range(0, PATCH_SLOTS, 4):
        window = onset[s : s + 4]
        if not window.any():
            continue
        flat = np.argwhere(window > 0.5)
        if len(flat) == 0:
            continue
        p = int(flat[0][1])
        tonal[cat, s, p] = 1.0
    return tonal


def decode_bass_tensor(
    tensor: np.ndarray,
    *,
    onset_th: float = 0.5,
) -> list[BassNote]:
    arr = np.asarray(tensor, dtype=np.float32)
    _, t_len, _ = arr.shape
    notes: list[BassNote] = []
    for s in range(t_len):
        for p in range(BASS_PITCH_MIN, BASS_PITCH_MAX + 1):
            if arr[BASS_ONSET_CH, s, p] < onset_th:
                continue
            dur = int(
                np.clip(
                    round(float(arr[BASS_DUR_CH, s, p]) * BASS_DUR_MAX_TICKS),
                    1,
                    BASS_DUR_MAX_TICKS,
                )
            )
            notes.append(
                BassNote(
                    slot=s,
                    pitch=p,
                    delta_t=unit_to_delta_t(float(arr[BASS_DELTA_CH, s, p])),
                    velocity=float(np.clip(arr[BASS_VEL_CH, s, p], 0.0, 1.0)),
                    duration_ticks=dur,
                )
            )
            break
    return notes
