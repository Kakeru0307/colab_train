"""target/input muspy → lead pairs ディレクトリへ保存（power mask はゼロ可）。"""

from __future__ import annotations

import tempfile
from pathlib import Path

import muspy
import numpy as np

from lead_data.quality import LeadQualityParams, is_clear_lead_patch
from util.density_cond import bpm_to_unit
from util.midi_to_patch import PATCH_TICKS, MidiPatch, TICKS_PER_BAR, midi_to_patches


def _music_to_patches(music: muspy.Music, tmp_midi: Path) -> list[MidiPatch]:
    muspy.write_midi(tmp_midi, music)
    return midi_to_patches(tmp_midi)


def _velocity_map_for_bar(music: muspy.Music, bar_index: int) -> np.ndarray:
    """onset セルに velocity/127 を置いた (1, T, P) float32。"""
    vel = np.zeros((1, PATCH_TICKS, 128), dtype=np.float32)
    start_tick = int(bar_index) * TICKS_PER_BAR
    end_tick = start_tick + PATCH_TICKS
    for track in music.tracks:
        if track.is_drum:
            continue
        for note in track.notes:
            on = int(note.time)
            if on < start_tick or on >= end_tick:
                continue
            pitch = int(note.pitch)
            if pitch < 0 or pitch >= 128:
                continue
            w = on - start_tick
            v = float(getattr(note, "velocity", 80) or 80) / 127.0
            vel[0, w, pitch] = max(vel[0, w, pitch], v)
    return vel


def save_lead_pair_song(
    pairs_dir: Path,
    song_id: str,
    *,
    input_music: muspy.Music,
    target_music: muspy.Music,
    bpm: float,
    min_onsets: int = 4,
    zero_power_mask: bool = True,
    section_id: int | None = None,
    quality: LeadQualityParams | None = None,
    save_velocity: bool = False,
    key_pc: int | None = None,
) -> int:
    """1曲分を保存。発音がはっきりしたパッチだけ残す。保存数を返す。

    section_id を渡すと input 側に ``*_section.npy``（スカラー int）を書く。
    save_velocity=True のとき target 側に ``*_vel.npy``（1,T,P）を書く（Stage2）。
    key_pc を渡すと input 側に ``*_key.npy``（0–11）を書く。
    """
    base = quality or LeadQualityParams()
    params = LeadQualityParams(
        min_onsets=int(min_onsets),
        min_onset_ratio=base.min_onset_ratio,
        max_fill=base.max_fill,
        min_fill=base.min_fill,
        min_active_ticks=base.min_active_ticks,
    )

    input_root = pairs_dir / "input" / song_id
    target_root = pairs_dir / "target" / song_id
    input_root.mkdir(parents=True, exist_ok=True)
    target_root.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_in = Path(tmp) / "in.mid"
        tmp_tg = Path(tmp) / "tg.mid"
        inp_patches = _music_to_patches(input_music, tmp_in)
        tgt_patches = _music_to_patches(target_music, tmp_tg)

    saved = 0
    for inp, tgt in zip(inp_patches, tgt_patches):
        if not is_clear_lead_patch(tgt, params):
            continue
        stem = f"bar{tgt.bar_index:04d}"
        np.save(input_root / f"{stem}_tonal.npy", inp.tonal_chw.astype(np.uint8, copy=False))
        np.save(target_root / f"{stem}_tonal.npy", tgt.tonal_chw.astype(np.uint8, copy=False))
        np.save(input_root / f"{stem}_cond.npy", np.float32(bpm_to_unit(bpm)))
        if zero_power_mask:
            np.save(
                input_root / f"{stem}_power.npy",
                np.zeros((PATCH_TICKS, 128), dtype=np.uint8),
            )
        if section_id is not None:
            np.save(input_root / f"{stem}_section.npy", np.int32(section_id))
        if key_pc is not None:
            np.save(input_root / f"{stem}_key.npy", np.int32(int(key_pc) % 12))
        if save_velocity:
            np.save(
                target_root / f"{stem}_vel.npy",
                _velocity_map_for_bar(target_music, tgt.bar_index),
            )
        saved += 1
    return saved
