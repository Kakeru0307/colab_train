"""Bass スロット・イベント学習（in=12 → out=4 onset/delta/dur/vel）。"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch
from torch import nn, optim

from dataset_bass_event import get_bass_event_dataloader
from makeData.event_schema import (
    BASS_DELTA_CH,
    BASS_DUR_CH,
    BASS_ONSET_CH,
    BASS_VEL_CH,
)
from model import build_cvae, build_unet

SCRIPT_DIR = Path(__file__).resolve().parent


def _loss(pred: torch.Tensor, target: torch.Tensor, *, pos_weight: float) -> torch.Tensor:
    onset_t = target[:, BASS_ONSET_CH : BASS_ONSET_CH + 1]
    onset_p = pred[:, BASS_ONSET_CH : BASS_ONSET_CH + 1]
    pw = torch.tensor([pos_weight], device=pred.device)
    bce = nn.functional.binary_cross_entropy_with_logits(onset_p, onset_t, pos_weight=pw)
    mask = onset_t > 0.5
    if mask.any():
        d = (
            torch.sigmoid(pred[:, BASS_DELTA_CH : BASS_DELTA_CH + 1])
            - target[:, BASS_DELTA_CH : BASS_DELTA_CH + 1]
        ).abs()
        dur = (
            torch.sigmoid(pred[:, BASS_DUR_CH : BASS_DUR_CH + 1])
            - target[:, BASS_DUR_CH : BASS_DUR_CH + 1]
        ).abs()
        v = (
            torch.sigmoid(pred[:, BASS_VEL_CH : BASS_VEL_CH + 1])
            - target[:, BASS_VEL_CH : BASS_VEL_CH + 1]
        ).abs()
        m = mask
        l1 = (d[m].mean() + dur[m].mean() + v[m].mean()) / 3.0
    else:
        l1 = pred.new_zeros(())
    return bce + l1


def _save(
    path: Path,
    *,
    model: nn.Module,
    in_ch: int,
    out_ch: int,
    cvae: bool,
    epochs: int,
    latent_dim: int,
    genre_dim: int = 10,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "in_channels": in_ch,
            "out_channels": out_ch,
            "model_type": "cvae" if cvae else "unet",
            "role": "bass_event",
            "epochs": int(epochs),
            "latent_dim": latent_dim,
            "genre_dim": int(genre_dim),
        },
        path,
    )


def train(
    pairs_dir: Path,
    checkpoint_dir: Path,
    *,
    epochs: int = 20,
    start_epoch: int = 0,
    batch_size: int = 4,
    lr: float = 1e-3,
    pos_weight: float = 20.0,
    cvae: bool = True,
    latent_dim: int = 16,
    resume: Path | None = None,
    mirror_ckpt_dir: Path | None = None,
) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    if mirror_ckpt_dir is not None:
        mirror_ckpt_dir.mkdir(parents=True, exist_ok=True)

    loader = get_bass_event_dataloader(
        pairs_dir / "input",
        pairs_dir / "target",
        batch_size=batch_size,
        shuffle=True,
    )
    _batch0 = next(iter(loader))
    x0, y0 = _batch0[0], _batch0[1]
    in_ch, out_ch = int(x0.shape[1]), int(y0.shape[1])
    print(
        f"device={device} in={in_ch} out={out_ch} "
        f"batches={len(loader)} n={len(loader.dataset)} "
        f"start_epoch={start_epoch} +{epochs}"
    )

    if cvae:
        model = build_cvae(
            in_channels=in_ch, out_channels=out_ch, latent_dim=latent_dim,
            use_film=True, genre_dim=10,  # genre(6)+technique(4)
        ).to(device)
    else:
        model = build_unet(in_channels=in_ch, out_channels=out_ch).to(device)

    if resume is not None and Path(resume).is_file():
        ckpt = torch.load(resume, map_location=device, weights_only=False)
        state = ckpt.get("model_state_dict", ckpt)
        missing, unexpected = model.load_state_dict(state, strict=False)
        print(
            f"resume {resume} epochs_in_ckpt={ckpt.get('epochs')} "
            f"missing={len(missing)} unexpected={len(unexpected)}"
        )

    opt = optim.Adam(model.parameters(), lr=lr)
    last_path = checkpoint_dir / "bass_event_cvae_last.pt"

    for i in range(1, epochs + 1):
        epoch = start_epoch + i
        model.train()
        total = 0.0
        for batch in loader:
            x, y = batch[0].to(device), batch[1].to(device)
            cond = batch[2].to(device) if len(batch) > 2 else None
            opt.zero_grad(set_to_none=True)
            if cvae:
                out = model(x, y, genre=cond)
                if isinstance(out, tuple):
                    logits, mu, logvar = out[0], out[1], out[2]
                    kl = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
                    loss = _loss(logits, y, pos_weight=pos_weight) + 0.1 * kl
                else:
                    loss = _loss(out, y, pos_weight=pos_weight)
            else:
                logits = model(x)
                loss = _loss(logits, y, pos_weight=pos_weight)
            loss.backward()
            opt.step()
            total += float(loss.item())
        avg = total / max(1, len(loader))
        print(f"epoch {epoch}/{start_epoch + epochs} loss={avg:.4f}")

        _save(
            last_path,
            model=model,
            in_ch=in_ch,
            out_ch=out_ch,
            cvae=cvae,
            epochs=epoch,
            latent_dim=latent_dim,
            genre_dim=10,
        )
        ep_path = checkpoint_dir / f"bass_event_cvae_ep{epoch:02d}.pt"
        shutil.copy2(last_path, ep_path)
        print(f"saved {ep_path}")

        if mirror_ckpt_dir is not None:
            for src in (last_path, ep_path):
                dst = mirror_ckpt_dir / src.name
                shutil.copy2(src, dst)
            prog = {
                "completed_epochs": int(epoch),
                "loss": float(avg),
                "role": "bass_event",
            }
            (mirror_ckpt_dir / "progress.json").write_text(
                json.dumps(prog, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            print(f"mirrored → {mirror_ckpt_dir} (epoch={epoch})")

    print(f"saved {last_path}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--pairs-dir",
        type=Path,
        default=Path(r"c:\Users\kake0\github\研究\data_local\pairs\bass_event_lakh"),
    )
    p.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=Path(r"c:\Users\kake0\github\研究\data_local\checkpoints\bass_event"),
    )
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--start-epoch", type=int, default=0)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--pos-weight", type=float, default=20.0)
    p.add_argument("--no-cvae", action="store_true")
    p.add_argument("--resume", type=Path, default=None)
    p.add_argument("--mirror-ckpt-dir", type=Path, default=None)
    args = p.parse_args()
    train(
        args.pairs_dir,
        args.checkpoint_dir,
        epochs=args.epochs,
        start_epoch=args.start_epoch,
        batch_size=args.batch_size,
        lr=args.lr,
        pos_weight=args.pos_weight,
        cvae=not args.no_cvae,
        resume=args.resume,
        mirror_ckpt_dir=args.mirror_ckpt_dir,
    )


if __name__ == "__main__":
    main()
