"""Bass/Drum スロット・イベントスキーマ（学習の正）。

イベントがあるスロットだけ鳴る。時刻は t_real = slot + Δt。
推論のイベント化に onset_th（絶対しきい値）を構造として置かない。
Drum の d は学習せず部品定数。Bass の d は学習する。
"""

from __future__ import annotations

from typing import Final

# 時間: resolution=4 → 1 slot = 16分音符 1 つ（既存 PATCH と一致）
SLOT_TICKS: Final[int] = 1
PATCH_BARS: Final[int] = 8
SLOTS_PER_BAR: Final[int] = 16
PATCH_SLOTS: Final[int] = PATCH_BARS * SLOTS_PER_BAR  # 128

# Δt はスロット半幅にクリップ（スロット単位、±0.5）
DELTA_T_MIN: Final[float] = -0.5
DELTA_T_MAX: Final[float] = 0.5

# --- Drum: Magenta Groove paper 9 class（Roland→canonical GM pitch）---
# k index → canonical MIDI pitch
DRUM_K_NAMES: Final[tuple[str, ...]] = (
    "kick",
    "snare",
    "chh",
    "ohh",
    "low_tom",
    "mid_tom",
    "high_tom",
    "crash",
    "ride",
)
DRUM_K_PITCHES: Final[tuple[int, ...]] = (
    36,  # kick
    38,  # snare
    42,  # closed hh
    46,  # open hh
    43,  # low/floor tom
    47,  # mid tom
    50,  # high tom
    49,  # crash
    51,  # ride
)
N_DRUM_K: Final[int] = len(DRUM_K_PITCHES)

# Roland TD-11 pitch → k index（Magenta ROLAND_DRUM_PITCH_CLASSES）
ROLAND_PITCH_TO_K: Final[dict[int, int]] = {}
_ROLAND_CLASSES: tuple[tuple[int, ...], ...] = (
    (36,),  # kick
    (38, 37, 40),  # snare
    (42, 22, 44),  # chh (+ pedal)
    (46, 26),  # ohh
    (43, 58),  # low tom
    (47, 45),  # mid tom
    (50, 48),  # high tom
    (49, 52, 55, 57),  # crash
    (51, 53, 59),  # ride
)
for _k, _pitches in enumerate(_ROLAND_CLASSES):
    for _p in _pitches:
        ROLAND_PITCH_TO_K[int(_p)] = int(_k)

# Drum d（tick）: 学習しない。部品固定
DRUM_FIXED_DURATION_TICKS: Final[dict[int, int]] = {
    0: 1,  # kick
    1: 1,  # snare
    2: 1,  # chh
    3: 4,  # ohh 長め
    4: 1,
    5: 1,
    6: 1,
    7: 6,  # crash
    8: 4,  # ride
}

# U-Net ターゲット: (3, T, P)
# ch0=onset(0/1), ch1=(Δt+0.5), ch2=vel/127 — 非ゼロは DRUM_K_PITCHES 列のみ
DRUM_EVENT_CHANNELS: Final[int] = 3
DRUM_ONSET_CH: Final[int] = 0
DRUM_DELTA_CH: Final[int] = 1
DRUM_VEL_CH: Final[int] = 2

# --- Bass ---
BASS_PITCH_MIN: Final[int] = 28
BASS_PITCH_MAX: Final[int] = 55
# 33=finger, 34=pick, 35=fretless, 36/37=slap
BASS_PROGRAMS: Final[frozenset[int]] = frozenset({33, 34, 35, 36, 37})
# technique one-hot index (0=finger,1=pick,2=fretless,3=slap)
BASS_PROG_TO_TECHNIQUE: Final[dict[int, int]] = {33: 0, 34: 1, 35: 2, 36: 3, 37: 3}
BASS_N_TECHNIQUE: Final[int] = 4
# combined cond dim: genre(6) + technique(4)
BASS_COND_DIM: Final[int] = 10
BASS_EVENT_CHANNELS: Final[int] = 4  # onset, delta_unit, dur_norm, vel_norm
BASS_ONSET_CH: Final[int] = 0
BASS_DELTA_CH: Final[int] = 1
BASS_DUR_CH: Final[int] = 2
BASS_VEL_CH: Final[int] = 3
BASS_DUR_MAX_TICKS: Final[int] = 32  # dur_norm = dur/max

# 品質ゲート
BASS_MIN_NOTES: Final[int] = 8
BASS_MAX_POLY_FRAC: Final[float] = 0.05  # 同時発音フレーム比率上限
BASS_MIN_VEL_UNIQUE: Final[int] = 4
BASS_IN_RANGE_FRAC: Final[float] = 0.85


def clamp_delta_t(dt: float) -> float:
    return float(max(DELTA_T_MIN, min(DELTA_T_MAX, dt)))


def delta_t_to_unit(dt: float) -> float:
    return float(clamp_delta_t(dt) - DELTA_T_MIN) / float(DELTA_T_MAX - DELTA_T_MIN)


def unit_to_delta_t(u: float) -> float:
    return float(DELTA_T_MIN + float(u) * (DELTA_T_MAX - DELTA_T_MIN))


def map_roland_to_k(pitch: int) -> int | None:
    return ROLAND_PITCH_TO_K.get(int(pitch))
