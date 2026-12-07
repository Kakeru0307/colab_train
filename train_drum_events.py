"""Drum kit24 学習（in=18 tonal+bpm+time_feel4+density+fill → out=24 + genre_proj）。

KL は anneal 維持（合意）。旧 event3 / in14 / in26(feel12) とは非互換。
幅は z（CVAE）。
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch
from torch import nn, optim

from dataset_drum_event import get_drum_event_dataloader
from model import build_cvae, build_unet

SCRIPT_DIR = Path(__file__).resolve().parent


def kl_divergence(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    per_sample = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1)
    return per_sample.mean()


def kl_weight(epoch: int, *, beta: float, anneal_epochs: int) -> float:
    if anneal_epochs <= 0:
        return float(beta)
    return float(beta) * min(1.0, float(epoch) / float(anneal_epochs))


def _loss(pred: torch.Tensor, target: torch.Tensor, *, pos_weight: float) -> torch.Tensor:
    # pred/target: (B,24,T,P) — target は vel[0,1]、onset は >0
    onset_t = (target > 0).float()
    pw = torch.tensor([pos_weight], device=pred.device)
    bce = nn.functional.binary_cross_entropy_with_logits(pred, onset_t, pos_weight=pw)
    mask = onset_t > 0.5
    if mask.any():
        l1 = (torch.sigmoid(pred)[mask] - target[mask]).abs().mean()
    else:
        l1 = pred.new_zeros(())
    return bce + 0.5 * l1


def _save(
    path: Path,
    *,
    model: nn.Module,
    in_ch: int,
    out_ch: int,
    cvae: bool,
    epochs: int,
    latent_dim: int,
    genre_dim: int = 6,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "in_channels": in_ch,
            "out_channels": out_ch,
            # 学習は use_film=True。推論側は cvae_film で読む。
            "model_type": ("cvae_film" if cvae else "unet"),
            "role": "drum_kit",
            "epochs": int(epochs),
            "latent_dim": latent_dim,
            "genre_dim": int(genre_dim),
            "repr": "kit24",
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
    beta: float = 1.0,
    kl_anneal_epochs: int = 10,
    resume: Path | None = None,
    mirror_ckpt_dir: Path | None = None,
    num_workers: int = 4,
) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    if mirror_ckpt_dir is not None:
        mirror_ckpt_dir.mkdir(parents=True, exist_ok=True)

    loader = get_drum_event_dataloader(
        pairs_dir / "input",
        pairs_dir / "target",
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
    )
    _batch0 = next(iter(loader))
    x0, y0 = _batch0[0], _batch0[1]
    in_ch, out_ch = int(x0.shape[1]), int(y0.shape[1])
    print(
        f"device={device} in={in_ch} out={out_ch} "
        f"batches={len(loader)} n={len(loader.dataset)} "
        f"num_workers={num_workers} "
        f"start_epoch={start_epoch} +{epochs} "
        f"beta={beta} kl_anneal={kl_anneal_epochs}"
    )
    if in_ch != 18 or out_ch != 24:
        print(
            f"警告: 期待 in=18 out=24 ですが in={in_ch} out={out_ch} "
            "（kit24 + time_feel4 再生成を確認）"
        )

    if cvae:
        model = build_cvae(
            in_channels=in_ch,
            out_channels=out_ch,
            latent_dim=latent_dim,
            use_film=True,
            genre_dim=6,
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
    last_path = checkpoint_dir / "drum_kit_cvae_last.pt"

    for i in range(1, epochs + 1):
        epoch = start_epoch + i
        model.train()
        total = 0.0
        kw = kl_weight(epoch, beta=beta, anneal_epochs=kl_anneal_epochs)
        for batch in loader:
            x, y = batch[0].to(device), batch[1].to(device)
            genre = batch[2].to(device) if len(batch) > 2 else None
            opt.zero_grad(set_to_none=True)
            if cvae:
                out = model(x, y, genre=genre)
                if isinstance(out, tuple):
                    logits, mu, logvar = out[0], out[1], out[2]
                    loss = _loss(logits, y, pos_weight=pos_weight) + kw * kl_divergence(
                        mu, logvar
                    )
                else:
                    loss = _loss(out, y, pos_weight=pos_weight)
            else:
                logits = model(x)
                loss = _loss(logits, y, pos_weight=pos_weight)
            loss.backward()
            opt.step()
            total += float(loss.item())
        avg = total / max(1, len(loader))
        print(f"epoch {epoch}/{start_epoch + epochs} loss={avg:.4f} kl_w={kw:.4f}")

        _save(
            last_path,
            model=model,
            in_ch=in_ch,
            out_ch=out_ch,
            cvae=cvae,
            epochs=epoch,
            latent_dim=latent_dim,
            genre_dim=6,
        )
        ep_path = checkpoint_dir / f"drum_kit_cvae_ep{epoch:02d}.pt"
        shutil.copy2(last_path, ep_path)
        print(f"saved {ep_path}")

        if mirror_ckpt_dir is not None:
            for src in (last_path, ep_path):
                dst = mirror_ckpt_dir / src.name
                shutil.copy2(src, dst)
            prog = {
                "completed_epochs": int(epoch),
                "loss": float(avg),
                "kl_weight": float(kw),
                "role": "drum_kit",
            }
            (mirror_ckpt_dir / "progress.json").write_text(
                json.dumps(prog, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--pairs-dir", type=Path, required=True)
    p.add_argument("--checkpoint-dir", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--start-epoch", type=int, default=0)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument(
        "--num-workers",
        type=int,
        default=4,
        help="DataLoader workers（Windows 可。不安定なら 0）",
    )
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--pos-weight", type=float, default=20.0)
    p.add_argument("--latent-dim", type=int, default=16)
    p.add_argument("--beta", type=float, default=1.0)
    p.add_argument("--kl-anneal-epochs", type=int, default=10)
    p.add_argument("--resume", type=Path, default=None)
    p.add_argument("--mirror-ckpt-dir", type=Path, default=None)
    p.add_argument("--no-cvae", action="store_true")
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
        latent_dim=args.latent_dim,
        beta=args.beta,
        kl_anneal_epochs=args.kl_anneal_epochs,
        resume=args.resume,
        mirror_ckpt_dir=args.mirror_ckpt_dir,
        num_workers=args.num_workers,
    )


if __name__ == "__main__":
    main()
