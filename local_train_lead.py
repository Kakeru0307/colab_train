"""Lead CVAE を家のローカル GPU で学習する入口。

前提:
  - cwd = colab_train
  - kenkyuu/venv の CUDA torch
  - pairs は data_local/pairs/lead（または --pairs-dir）

例（全体再学習・途中を Drive 用ミラーへ）:
  ..\\kenkyuu\\venv\\Scripts\\python.exe -u local_train_lead.py `
    --epochs 10 --batch-size 4 `
    --resume ..\\data_local\\checkpoints\\lead_keep_chorder\\lead_keep_chorder_cvae_last.pt `
    --mirror-ckpt-dir ..\\data_local\\drive_upload\\lead_keep_chorder

Colab 再開時は Drive の progress.json / last.pt を --resume / --start-epoch に使う。
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
DEFAULT_PAIRS = REPO / "data_local" / "pairs" / "lead"
DEFAULT_CKPT = REPO / "data_local" / "checkpoints" / "lead_keep_chorder"
DEFAULT_MIRROR = REPO / "data_local" / "drive_upload" / "lead_keep_chorder"
DEFAULT_RESUME = DEFAULT_CKPT / "lead_keep_chorder_cvae_last.pt"


def _check_torch() -> None:
    try:
        import torch
    except ImportError as exc:
        raise SystemExit("torch がありません。kenkyuu/venv を使ってください。") from exc
    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        mem = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        print(f"CUDA OK: {name}  VRAM≈{mem:.1f} GiB", flush=True)
    else:
        print("警告: CUDA なし → CPU 学習になります", file=sys.stderr, flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description="Local lead CVAE training")
    p.add_argument("--pairs-dir", type=Path, default=DEFAULT_PAIRS)
    p.add_argument("--checkpoint-dir", type=Path, default=DEFAULT_CKPT)
    p.add_argument(
        "--mirror-ckpt-dir",
        type=Path,
        default=DEFAULT_MIRROR,
        help="各 epoch 末にコピー（Drive アップロード用）。空文字で無効",
    )
    p.add_argument("--epochs", type=int, default=10, help="追加で回す epoch 数")
    p.add_argument(
        "--batch-size",
        type=int,
        default=4,
        help="5050 8GB なら 4 前後が現実的",
    )
    p.add_argument(
        "--num-workers",
        type=int,
        default=4,
        help="DataLoader 先読みプロセス数（Windows 可。不安定なら 0）",
    )
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--interval-loss-weight", type=float, default=0.05)
    p.add_argument("--vel-loss-weight", type=float, default=0.0)
    p.add_argument("--onset-head-loss-weight", type=float, default=1.0)
    p.add_argument("--dur-head-loss-weight", type=float, default=0.5)
    p.add_argument("--freeze-backbone", action="store_true")
    p.add_argument(
        "--train-genre-proj-only",
        action="store_true",
        help="既存 ckpt 凍結 + genre_proj のみ（全体再学習時は付けない）",
    )
    p.add_argument("--overfit-single", action="store_true")
    p.add_argument(
        "--resume",
        type=Path,
        default=DEFAULT_RESUME if DEFAULT_RESUME.is_file() else None,
    )
    p.add_argument(
        "--start-epoch",
        type=int,
        default=None,
        help="通算 epoch 上書き。省略時は resume ckpt の epochs を使う",
    )
    p.add_argument("--require-power-cond", action="store_true")
    p.add_argument("--no-genre-cond", action="store_true")
    p.add_argument("--require-genre-cond", action="store_true")
    p.add_argument("--genre-dim", type=int, default=6)
    p.add_argument(
        "--no-mirror",
        action="store_true",
        help="Drive 用ミラーを書かない",
    )
    args = p.parse_args()

    _check_torch()
    if not args.pairs_dir.is_dir():
        raise SystemExit(f"pairs がありません: {args.pairs_dir}")

    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    mirror = None if args.no_mirror else args.mirror_ckpt_dir
    if mirror is not None:
        mirror.mkdir(parents=True, exist_ok=True)

    cmd = [
        sys.executable,
        "-u",
        str(ROOT / "train.py"),
        "--pairs-dir",
        str(args.pairs_dir),
        "--checkpoint-dir",
        str(args.checkpoint_dir),
        "--epochs",
        str(args.epochs),
        "--batch-size",
        str(args.batch_size),
        "--num-workers",
        str(args.num_workers),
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
    if args.start_epoch is not None:
        cmd.extend(["--start-epoch", str(args.start_epoch)])
    if mirror is not None:
        cmd.extend(["--mirror-ckpt-dir", str(mirror)])
    if args.require_power_cond:
        cmd.append("--require-power-cond")
    if not args.no_genre_cond:
        cmd.append("--genre-cond")
        cmd.extend(["--genre-dim", str(args.genre_dim)])
    if args.require_genre_cond:
        cmd.append("--require-genre-cond")
    if args.train_genre_proj_only:

        def _set_flag(flag: str, val: str) -> None:
            if flag in cmd:
                i = cmd.index(flag)
                cmd[i + 1] = val

        _set_flag("--onset-head-loss-weight", "0.0")
        _set_flag("--dur-head-loss-weight", "0.0")
        _set_flag("--interval-loss-weight", "0.0")
        _set_flag("--aux-loss-weight", "0.0")

    print("+", " ".join(cmd), flush=True)
    raise SystemExit(subprocess.call(cmd))


if __name__ == "__main__":
    main()
