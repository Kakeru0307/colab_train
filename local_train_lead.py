"""Lead CVAE を家のローカル GPU で学習する入口。

前提:
  - cwd = colab_train
  - kenkyuu/venv の CUDA torch
  - pairs は data_local/pairs/lead（または --pairs-dir）

例:
  ..\\kenkyuu\\venv\\Scripts\\python.exe local_train_lead.py --overfit-single
  ..\\kenkyuu\\venv\\Scripts\\python.exe local_train_lead.py --epochs 20 --batch-size 1
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
DEFAULT_PAIRS = REPO / "data_local" / "pairs" / "lead"
DEFAULT_CKPT = REPO / "data_local" / "checkpoints" / "lead_dur_vel"


def _check_torch() -> None:
    try:
        import torch
    except ImportError as exc:
        raise SystemExit("torch がありません。kenkyuu/venv を使ってください。") from exc
    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        mem = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        print(f"CUDA OK: {name}  VRAM≈{mem:.1f} GiB")
    else:
        print("警告: CUDA なし → CPU 学習になります", file=sys.stderr)


def main() -> None:
    p = argparse.ArgumentParser(description="Local lead CVAE training")
    p.add_argument("--pairs-dir", type=Path, default=DEFAULT_PAIRS)
    p.add_argument("--checkpoint-dir", type=Path, default=DEFAULT_CKPT)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument(
        "--batch-size",
        type=int,
        default=4,
        help="5050 8GB なら 4 前後が現実的（1 だと 6万件で極端に遅い）",
    )
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--interval-loss-weight", type=float, default=0.05)
    p.add_argument(
        "--vel-loss-weight",
        type=float,
        default=0.0,
        help="Stage1=0 / Stage2>0（GS・EGDB の *_vel.npy のみ）",
    )
    p.add_argument(
        "--onset-head-loss-weight",
        type=float,
        default=1.0,
        help="発音ヘッド（しきい値切り廃止用）",
    )
    p.add_argument(
        "--dur-head-loss-weight",
        type=float,
        default=0.5,
        help="長さヘッド",
    )
    p.add_argument(
        "--freeze-backbone",
        action="store_true",
        help="Stage2 本体凍結。新 head だけ学習",
    )
    p.add_argument(
        "--train-genre-proj-only",
        action="store_true",
        help="既存 ckpt 凍結 + genre_proj のみ学習（仕様のリード genre 付け）",
    )
    p.add_argument("--overfit-single", action="store_true")
    p.add_argument("--resume", type=Path, default=None)
    p.add_argument("--require-power-cond", action="store_true")
    p.add_argument(
        "--no-genre-cond",
        action="store_true",
        help="genre_proj を切る（既定は ON）",
    )
    p.add_argument("--require-genre-cond", action="store_true")
    p.add_argument("--genre-dim", type=int, default=6)
    args = p.parse_args()

    _check_torch()
    if not args.pairs_dir.is_dir():
        raise SystemExit(f"pairs がありません: {args.pairs_dir}")

    cmd = [
        sys.executable,
        str(ROOT / "train.py"),
        "--pairs-dir",
        str(args.pairs_dir),
        "--checkpoint-dir",
        str(args.checkpoint_dir),
        "--epochs",
        str(args.epochs),
        "--batch-size",
        str(args.batch_size),
        "--lr",
        str(args.lr),
        "--cvae",
        "--use-film",
        "--interval-loss-weight",
        str(args.interval_loss_weight),
        "--vel-loss-weight",
        str(args.vel_loss_weight),
        "--onset-head-loss-weight",
        str(args.onset_head_loss_weight),
        "--dur-head-loss-weight",
        str(args.dur_head_loss_weight),
        "--aux-loss-weight",
        "0.1",
    ]
    if args.freeze_backbone:
        cmd.append("--freeze-backbone")
    if args.train_genre_proj_only:
        cmd.append("--train-genre-proj-only")
    if args.overfit_single:
        cmd.append("--overfit-single")
    if args.resume is not None:
        cmd.extend(["--resume", str(args.resume)])
    if args.require_power_cond:
        cmd.append("--require-power-cond")
    if not args.no_genre_cond:
        cmd.append("--genre-cond")
        cmd.extend(["--genre-dim", str(args.genre_dim)])
    if args.require_genre_cond:
        cmd.append("--require-genre-cond")
    # genre_proj だけのときは head 損失を切る（本体は凍結なので不要）
    if args.train_genre_proj_only:
        # 上で入れた head 損失を 0 に差し替え
        def _set_flag(flag: str, val: str) -> None:
            if flag in cmd:
                i = cmd.index(flag)
                cmd[i + 1] = val

        _set_flag("--onset-head-loss-weight", "0.0")
        _set_flag("--dur-head-loss-weight", "0.0")
        _set_flag("--interval-loss-weight", "0.0")
        _set_flag("--aux-loss-weight", "0.0")

    print("cmd:", " ".join(cmd))
    raise SystemExit(subprocess.call(cmd, cwd=str(ROOT)))


if __name__ == "__main__":
    main()
