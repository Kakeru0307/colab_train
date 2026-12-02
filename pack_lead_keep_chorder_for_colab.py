"""ローカル keep_chorder lead を Colab 用に固める。

- pairs zip → data_local/lead_keep_chorder_pairs.zip（Drive へ手動アップロード）
- ckpt コピー → colab_train/checkpoints/lead_keep_chorder/（git push 用）

使い方（cwd=colab_train、学習停止後推奨）:
  ..\\kenkyuu\\venv\\Scripts\\python.exe -u pack_lead_keep_chorder_for_colab.py
  ..\\kenkyuu\\venv\\Scripts\\python.exe -u pack_lead_keep_chorder_for_colab.py --skip-zip
"""

from __future__ import annotations

import argparse
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
PAIRS = REPO / "data_local" / "pairs" / "lead"
CKPT_SRC = (
    REPO
    / "data_local"
    / "checkpoints"
    / "lead_keep_chorder"
    / "lead_keep_chorder_cvae_last.pt"
)
CKPT_DST_DIR = ROOT / "checkpoints" / "lead_keep_chorder"
ZIP_OUT = REPO / "data_local" / "lead_keep_chorder_pairs.zip"


def _copy_ckpt() -> Path:
    if not CKPT_SRC.is_file():
        raise SystemExit(f"ckpt なし: {CKPT_SRC}")
    CKPT_DST_DIR.mkdir(parents=True, exist_ok=True)
    dst = CKPT_DST_DIR / CKPT_SRC.name
    shutil.copy2(CKPT_SRC, dst)
    mb = dst.stat().st_size / (1024 * 1024)
    print(f"ckpt → {dst} ({mb:.1f} MB)", flush=True)
    return dst


def _zip_pairs() -> Path:
    if not PAIRS.is_dir():
        raise SystemExit(f"pairs なし: {PAIRS}")
    if ZIP_OUT.exists():
        ZIP_OUT.unlink()
    print(f"zip 作成中 → {ZIP_OUT}", flush=True)
    n = 0
    with zipfile.ZipFile(
        ZIP_OUT,
        "w",
        compression=zipfile.ZIP_DEFLATED,
        compresslevel=1,
    ) as zf:
        for path in PAIRS.rglob("*"):
            if not path.is_file():
                continue
            arc = Path("lead") / path.relative_to(PAIRS)
            zf.write(path, arcname=str(arc).replace("\\", "/"))
            n += 1
            if n % 5000 == 0:
                print(f"  … {n} files", flush=True)
    mb = ZIP_OUT.stat().st_size / (1024 * 1024)
    print(f"zip 完了: {ZIP_OUT} files={n} ({mb:.1f} MB)", flush=True)
    print("次: Drive の MyDrive/colab_train_lead_pairs/ にアップロード", flush=True)
    return ZIP_OUT


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--skip-zip", action="store_true")
    p.add_argument("--skip-ckpt", action="store_true")
    args = p.parse_args()
    if not args.skip_ckpt:
        _copy_ckpt()
    if not args.skip_zip:
        _zip_pairs()
    print("done", flush=True)


if __name__ == "__main__":
    main()
