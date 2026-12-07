"""smp U-Net の学習スクリプト。"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import optim
from torch.cuda.amp import GradScaler, autocast

from util.checkpoint_paths import part_ckpt_path, role_from_checkpoint_dir
from dataset import PatchPairDataset, SinglePatchDataset, get_dataloader
from model import DEFAULT_LATENT_DIM, FiLMCVAEUNet, build_cvae, build_unet
from util.program_utils import GUITAR_PROGRAM

SCRIPT_DIR = Path(__file__).resolve().parent
GUITAR_CATEGORY = GUITAR_PROGRAM // 8


def interval_leap_loss(
    outputs: torch.Tensor,
    targets: torch.Tensor,
    *,
    category: int = GUITAR_CATEGORY,
) -> torch.Tensor:
    """連続 onset イベント間の |Δpitch| を target に近づける。

    隣接 tick ではなく、target 上で onset がある時刻だけを時系列として並べ、
    その隣接イベント間の跳躍を比較する（sparse onset でも勾配が流れる）。
    outputs/targets: (B, C, T, P) 正規化ピアノロール。
    """
    pred = outputs[:, category]  # (B,T,P)
    tgt = targets[:, category]
    b, t, p = pred.shape
    if t < 2:
        return pred.new_zeros(())
    pitch_idx = torch.arange(p, device=outputs.device, dtype=pred.dtype).view(1, 1, p)
    # normalized onset ≈ 0.5; sustain ≈ 1.0
    tgt_onset = ((tgt >= 0.25) & (tgt < 0.75)).float()
    has = tgt_onset.sum(dim=-1) > 0  # (B,T)
    tgt_mass = tgt_onset.sum(dim=-1).clamp_min(1e-6)
    tgt_pitch = (tgt_onset * pitch_idx).sum(dim=-1) / tgt_mass
    pred_w = torch.softmax(pred * 8.0, dim=-1)
    pred_pitch = (pred_w * pitch_idx).sum(dim=-1)

    total = pred.new_zeros(())
    count = 0
    for bi in range(b):
        idx = torch.nonzero(has[bi], as_tuple=False).squeeze(-1)
        if idx.numel() < 2:
            continue
        tp = tgt_pitch[bi, idx]
        pp = pred_pitch[bi, idx]
        d_tgt = (tp[1:] - tp[:-1]).abs()
        d_pred = (pp[1:] - pp[:-1]).abs()
        total = total + (d_pred - d_tgt).pow(2).sum()
        count += int(d_tgt.numel())
    if count == 0:
        return pred.new_zeros(())
    return total / float(count)


def velocity_masked_l1(
    vel_pred: torch.Tensor,
    vel_tgt: torch.Tensor,
    vel_mask: torch.Tensor,
) -> torch.Tensor:
    """GS/EGDB など vel 教師があるセルだけ L1。mask 全ゼロなら 0。

    vel_pred/tgt/mask: (B, 1, T, P) または broadcast 可。mask∈{0,1}。
    """
    weight = vel_mask.float()
    denom = weight.sum().clamp_min(1.0)
    return (weight * (vel_pred - vel_tgt).abs()).sum() / denom


def onset_duration_targets_from_pianoroll(
    targets: torch.Tensor,
    *,
    max_dur_ticks: int = 32,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """正規化ピアノロールから発音・長さ教師を作る。

    targets: (B, C, T, P) — onset≈0.5 / sustain≈1.0 / 無音=0
    戻り値:
      onset_tgt (B,1,T,P)  … いずれかの ch で onset
      dur_tgt   (B,1,T,P)  … onset セルに長さ/max_dur（他は0）
      onset_mask(B,1,T,P)  … onset セル=1
    """
    from model import DUR_HEAD_MAX_TICKS

    max_d = int(max_dur_ticks) if max_dur_ticks > 0 else int(DUR_HEAD_MAX_TICKS)
    onset_any = (targets == 0.5).any(dim=1)  # (B,T,P)
    active_any = (targets > 0).any(dim=1)
    bsz, t_len, _p = onset_any.shape
    dur = targets.new_zeros(onset_any.shape)
    # 時間方向だけ走査（pitch はバッチ）
    for t in range(t_len):
        on = onset_any[:, t]
        if not bool(on.any()):
            continue
        length = torch.ones((bsz, _p), device=targets.device, dtype=targets.dtype)
        alive = on.clone()
        for dt in range(1, max_d):
            nt = t + dt
            if nt >= t_len:
                break
            cont = active_any[:, nt] & ~onset_any[:, nt] & alive
            if not bool(cont.any()):
                break
            length = length + cont.float()
            alive = cont
        dur[:, t] = torch.where(on, length.clamp(max=float(max_d)) / float(max_d), dur[:, t])
    onset_tgt = onset_any.unsqueeze(1).float()
    return onset_tgt, dur.unsqueeze(1), onset_tgt.clone()


def weighted_mse_loss(
    outputs: torch.Tensor,
    targets: torch.Tensor,
    *,
    pos_weight: float = 10.0,
    onset_weight: float = 1.0,
    midbar_onset_bonus: float = 1.0,
    ticks_per_bar: int = 16,
) -> torch.Tensor:
    """音符セル（非ゼロ）に重みを付けて、無音ばかり予測するのを防ぐ。

    pos_weight: 無音以外セル全般の重み（既存）
    onset_weight: onset(正規化値0.5)セルへの追加倍率 — >1 でストローク再現を強化
    midbar_onset_bonus: 小節頭以外の onset への追加倍率 — >1 で中拍打鍵を強化
    デフォルトはすべて 1.0 で既存動作と同一。出力レンジは raw 回帰値のまま変えない。
    """
    onset_mask = targets == 0.5  # 正規化後の値1（打ち込み onset）
    weights = torch.ones_like(targets)
    weights[targets > 0] = pos_weight
    if onset_weight != 1.0:
        weights[onset_mask] *= onset_weight
    if midbar_onset_bonus != 1.0:
        time_idx = torch.arange(targets.shape[-2], device=targets.device)
        midbar = (time_idx % ticks_per_bar != 0).view(1, 1, -1, 1).expand_as(onset_mask)
        weights[onset_mask & midbar] *= midbar_onset_bonus
    return (weights * (outputs - targets) ** 2).mean()


def kl_divergence(
    mu: torch.Tensor,
    logvar: torch.Tensor,
    *,
    free_bits: float = 0.0,
) -> torch.Tensor:
    """q(z|x,y) と標準正規 N(0, I) の KL ダイバージェンス（バッチ平均）。

    free_bits > 0 のとき、各潜在次元の KL が free_bits を下回らないよう clamp する。
    これにより decoder が z を完全に無視して posterior collapse するのを防ぐ。
    """
    # (B, latent_dim)
    kl_per_dim = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp())
    if free_bits > 0.0:
        kl_per_dim = torch.clamp(kl_per_dim, min=free_bits)
    return kl_per_dim.mean()


def kl_weight(epoch: int, *, beta: float, anneal_epochs: int) -> float:
    """β を 0 から beta まで線形に増やす（posterior collapse 回避）。"""
    if anneal_epochs <= 0:
        return beta
    return beta * min(1.0, epoch / anneal_epochs)


def apply_time_mask(x: torch.Tensor, mask_ratio: float) -> torch.Tensor:
    """骨格を時間軸方向にランダムマスクしてデコーダへ渡す。

    各時刻を独立に確率 mask_ratio でゼロ化する。
    エンコーダは常に完全な x を見るので、z に何を隠したかが押し込まれる。
    """
    b, _c, t, _p = x.shape
    keep = (torch.rand(b, 1, t, 1, device=x.device) > mask_ratio).float()
    return x * keep


def resolve_pair_dirs(
    data_dir: Path | None,
    pairs_dir: Path | None,
) -> tuple[Path, Path | None]:
    if pairs_dir is not None:
        input_dir = pairs_dir / "input"
        target_dir = pairs_dir / "target"
        if not input_dir.is_dir():
            raise FileNotFoundError(f"input ディレクトリがありません: {input_dir}")
        if not target_dir.is_dir():
            raise FileNotFoundError(f"target ディレクトリがありません: {target_dir}")
        return input_dir, target_dir

    if data_dir is None:
        raise ValueError("--data-dir または --pairs-dir を指定してください")

    return data_dir, None


def train(
    data_dir: Path | None,
    checkpoint_dir: Path,
    *,
    pairs_dir: Path | None = None,
    epochs: int = 50,
    batch_size: int = 4,
    lr: float = 1e-4,
    overfit_single: bool = False,
    encoder_weights: str | None = None,
    pos_weight: float = 10.0,
    onset_weight: float = 1.0,
    midbar_onset_bonus: float = 1.0,
    resume: Path | None = None,
    start_epoch: int | None = None,
    mirror_ckpt_dir: Path | None = None,
    cvae: bool = False,
    latent_dim: int = DEFAULT_LATENT_DIM,
    beta: float = 1.0,
    kl_anneal_epochs: int = 10,
    free_bits: float = 0.0,
    require_power_cond: bool = False,
    section_cond: bool = False,
    require_section_cond: bool = False,
    require_groove_cond: bool = False,
    genre_cond: bool = False,
    require_genre_cond: bool = False,
    genre_dim: int = 6,
    mask_ratio: float = 0.0,
    use_film: bool = False,
    aux_loss_weight: float = 0.0,
    interval_loss_weight: float = 0.0,
    vel_loss_weight: float = 0.0,
    onset_head_loss_weight: float = 0.0,
    dur_head_loss_weight: float = 0.0,
    freeze_backbone: bool = False,
    train_genre_proj_only: bool = False,
    use_amp: bool = False,
    cache_dataset: bool = False,
    num_workers: int | None = None,
) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # FiLM/AdaIN + AMP(fp16) は重みが NaN 化しやすい。既定は OFF。
    if use_amp and device.type != "cuda":
        print("警告: --amp は CUDA 以外では無効化します")
        use_amp = False
    if use_amp:
        torch.backends.cudnn.benchmark = True
        print("AMP: ON（AdaIN/FiLM では NaN リスクあり）")
    else:
        print("AMP: OFF（fp32）")
    scaler = GradScaler(enabled=use_amp)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    input_dir, target_dir = resolve_pair_dirs(data_dir, pairs_dir)

    if overfit_single:
        patch_files = sorted(input_dir.rglob("*_tonal.npy"))
        if not patch_files:
            raise FileNotFoundError(f"パッチが見つかりません: {input_dir}")
        dataset = SinglePatchDataset(patch_files[0], length=32)
    else:
        dataset = PatchPairDataset(
            input_dir,
            target_dir,
            require_power_cond=require_power_cond,
            section_cond=section_cond,
            require_section_cond=require_section_cond,
            require_groove_cond=require_groove_cond,
            genre_cond=genre_cond,
            require_genre_cond=require_genre_cond,
            genre_dim=genre_dim,
            cache=cache_dataset,
            load_velocity=vel_loss_weight > 0,
        )
    print(f"学習パッチ数: {len(dataset)}")
    sample = dataset[0]
    sample_input = sample[0]
    input_channels = int(sample_input.shape[0])
    print(f"入力チャンネル数: {input_channels}")
    use_genre = bool(genre_cond or require_genre_cond) and use_film and cvae
    gdim = int(genre_dim) if use_genre else 0
    if use_genre:
        print(f"genre_proj: dim={gdim}")

    import sys as _sys

    # Windows でも workers>0 は可（spawn）。未指定時は win=2 / 他=2。
    if num_workers is None:
        nw = 2
    else:
        nw = max(0, int(num_workers))
    if _sys.platform == "win32" and nw > 0:
        print(f"DataLoader num_workers={nw} (Windows spawn)", flush=True)
    else:
        print(f"DataLoader num_workers={nw}", flush=True)
    dataloader = get_dataloader(
        dataset, batch_size=batch_size, shuffle=True, num_workers=nw
    )
    if cvae:
        model = build_cvae(
            in_channels=input_channels,
            out_channels=11,
            latent_dim=latent_dim,
            encoder_weights=encoder_weights,
            use_film=use_film,
            genre_dim=gdim,
        ).to(device)
        print(f"モデル: {'FiLMCVAEUNet' if use_film else 'CVAEUNet'}")
    else:
        model = build_unet(
            in_channels=input_channels,
            encoder_weights=encoder_weights,
        ).to(device)
    completed_epochs = 0
    if resume is not None:
        checkpoint = torch.load(resume, map_location=device, weights_only=False)
        state = checkpoint["model_state_dict"]
        nan_tensors = sum(
            1
            for v in state.values()
            if torch.is_tensor(v) and bool(torch.isnan(v.float()).any())
        )
        if nan_tensors:
            raise ValueError(
                f"resume 先に NaN 重みが含まれます（{nan_tensors} tensors）: {resume}\n"
                "壊れた ckpt から継続しても直りません。--resume なしで新規学習してください。"
            )
        missing, unexpected = model.load_state_dict(state, strict=False)
        if missing:
            print(f"再開: 欠落キー {len(missing)} 個（新規 head 等は初期値）")
        if unexpected:
            print(f"再開: 未使用キー {len(unexpected)} 個")
        try:
            completed_epochs = int(checkpoint.get("epochs", 0) or 0)
        except (TypeError, ValueError):
            completed_epochs = 0
        print(f"再開: {resume} から重みを読み込み（ckpt epochs={completed_epochs}）")
    if start_epoch is not None:
        completed_epochs = max(0, int(start_epoch))
        print(f"通算 epoch 開始位置を上書き: start_epoch={completed_epochs}")

    train_params = list(model.parameters())
    if train_genre_proj_only:
        # 既存 lead は凍結。genre_proj だけ学習（仕様どおり）
        if not getattr(model, "genre_proj", None):
            raise RuntimeError("train_genre_proj_only だが genre_proj がありません（--genre-cond 必須）")
        for name, param in model.named_parameters():
            param.requires_grad = name.startswith("genre_proj")
        train_params = [p for p in model.parameters() if p.requires_grad]
        n_train = sum(p.numel() for p in train_params)
        n_all = sum(p.numel() for p in model.parameters())
        print(f"train_genre_proj_only: 学習パラメータ {n_train}/{n_all}")
        if not train_params:
            raise RuntimeError("genre_proj が学習不可です")
    elif freeze_backbone:
        # 既存 Stage2 本体は凍結。新規 head だけ短時間で足す。
        head_names = ("onset_head", "dur_head", "vel_head", "genre_proj")
        for name, param in model.named_parameters():
            param.requires_grad = any(name.startswith(h) for h in head_names)
        train_params = [p for p in model.parameters() if p.requires_grad]
        n_train = sum(p.numel() for p in train_params)
        n_all = sum(p.numel() for p in model.parameters())
        print(f"freeze_backbone: 学習パラメータ {n_train}/{n_all}")
        if not train_params:
            raise RuntimeError("freeze_backbone だが学習可能な head がありません")
    optimizer = optim.AdamW(train_params, lr=lr)

    has_density_head = cvae and use_film and hasattr(model, "density_head")
    has_vel_head = cvae and use_film and hasattr(model, "vel_head")
    has_onset_head = cvae and use_film and hasattr(model, "onset_head")
    has_dur_head = cvae and use_film and hasattr(model, "dur_head")
    if vel_loss_weight > 0 and not has_vel_head:
        print("警告: --vel-loss-weight>0 だが vel_head がありません（FiLM CVAE が必要）")
    if onset_head_loss_weight > 0 and not has_onset_head:
        print("警告: --onset-head-loss-weight>0 だが onset_head がありません")
    if dur_head_loss_weight > 0 and not has_dur_head:
        print("警告: --dur-head-loss-weight>0 だが dur_head がありません")

    if epochs <= 0:
        print(f"追加 epochs={epochs} → 学習スキップ（通算={completed_epochs}）")
        return

    print(
        f"学習ループ: 追加 {epochs} epoch（通算 {completed_epochs + 1}.."
        f"{completed_epochs + epochs}）",
        flush=True,
    )
    for epoch in range(1, epochs + 1):
        total_epoch = completed_epochs + epoch
        model.train()
        total_loss = 0.0
        total_recon = 0.0
        total_kl = 0.0
        total_aux = 0.0
        total_interval = 0.0
        total_vel = 0.0
        total_onset_h = 0.0
        total_dur_h = 0.0
        # KL anneal は「このラン内の相対 epoch」ではなく通算を使う
        beta_t = kl_weight(total_epoch, beta=beta, anneal_epochs=kl_anneal_epochs)
        n_batches = len(dataloader)
        log_every = max(1, min(500, n_batches // 10))
        for step, batch in enumerate(dataloader, start=1):
            vel_tgt = vel_mask = genre = None
            if len(batch) == 5:
                inputs, targets, vel_tgt, vel_mask, genre = batch
            elif len(batch) == 4:
                inputs, targets, vel_tgt, vel_mask = batch
            elif len(batch) == 3:
                inputs, targets, genre = batch
            else:
                inputs, targets = batch
            inputs = inputs.to(device)
            targets = targets.to(device)
            if vel_tgt is not None:
                vel_tgt = vel_tgt.to(device)
                vel_mask = vel_mask.to(device)
            if genre is not None:
                genre = genre.to(device)

            optimizer.zero_grad(set_to_none=True)
            with autocast(enabled=use_amp):
                if cvae:
                    x_dec = apply_time_mask(inputs, mask_ratio) if mask_ratio > 0 else None
                    if use_genre:
                        outputs, mu, logvar = model(
                            inputs, targets, x_dec=x_dec, genre=genre
                        )
                    else:
                        outputs, mu, logvar = model(inputs, targets, x_dec=x_dec)
                    recon = weighted_mse_loss(
                        outputs, targets,
                        pos_weight=pos_weight,
                        onset_weight=onset_weight,
                        midbar_onset_bonus=midbar_onset_bonus,
                    )
                    kl = kl_divergence(mu, logvar, free_bits=free_bits)
                    loss = recon + beta_t * kl
                    total_recon += recon.item()
                    total_kl += kl.item()

                    # 補助損失: z（mu）からノート密度を予測させる
                    # z が音楽的な変化量を符号化する動機を与える
                    if has_density_head and aux_loss_weight > 0:
                        density_pred = model.density_head(mu).squeeze(1)
                        actual_density = (targets > 0).float().mean(dim=(1, 2, 3))
                        aux = F.mse_loss(density_pred, actual_density)
                        loss = loss + aux_loss_weight * aux
                        total_aux += aux.item()
                else:
                    outputs = model(inputs)
                    loss = weighted_mse_loss(
                        outputs, targets,
                        pos_weight=pos_weight,
                        onset_weight=onset_weight,
                        midbar_onset_bonus=midbar_onset_bonus,
                    )
                if interval_loss_weight > 0:
                    iloss = interval_leap_loss(outputs, targets)
                    loss = loss + float(interval_loss_weight) * iloss
                    total_interval += float(iloss.item())
                if (
                    vel_loss_weight > 0
                    and has_vel_head
                    and vel_tgt is not None
                    and vel_mask is not None
                ):
                    vel_pred = model.vel_head(outputs)
                    vloss = velocity_masked_l1(vel_pred, vel_tgt, vel_mask)
                    loss = loss + float(vel_loss_weight) * vloss
                    total_vel += float(vloss.item())
                if (
                    (onset_head_loss_weight > 0 or dur_head_loss_weight > 0)
                    and has_onset_head
                    and has_dur_head
                ):
                    onset_tgt, dur_tgt, onset_mask = onset_duration_targets_from_pianoroll(
                        targets
                    )
                    if onset_head_loss_weight > 0:
                        onset_pred = model.onset_head(outputs)
                        # 疎な onset 向けに pos_weight 付き BCE
                        pos = float(onset_tgt.sum().clamp_min(1.0))
                        neg = float((1.0 - onset_tgt).sum().clamp_min(1.0))
                        bce_pw = torch.tensor([neg / pos], device=outputs.device)
                        oloss = F.binary_cross_entropy(
                            onset_pred, onset_tgt, weight=None, reduction="none"
                        )
                        # pos 側を強調
                        oloss = (
                            oloss * (1.0 + (bce_pw.view(1, 1, 1, 1) - 1.0) * onset_tgt)
                        ).mean()
                        loss = loss + float(onset_head_loss_weight) * oloss
                        total_onset_h += float(oloss.item())
                    if dur_head_loss_weight > 0:
                        dur_pred = model.dur_head(outputs)
                        dloss = velocity_masked_l1(dur_pred, dur_tgt, onset_mask)
                        loss = loss + float(dur_head_loss_weight) * dloss
                        total_dur_h += float(dloss.item())
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total_loss += loss.item()
            if step == 1 or step % log_every == 0 or step == n_batches:
                print(
                    f"epoch {total_epoch} (+{epoch}/{epochs})  step {step}/{n_batches}  "
                    f"loss={total_loss / step:.6f}  recon={total_recon / max(1, step):.6f}",
                    flush=True,
                )

        n = n_batches
        avg_loss = total_loss / n
        iv_str = (
            f"  interval={total_interval / n:.6f}"
            if interval_loss_weight > 0
            else ""
        )
        vel_str = (
            f"  vel={total_vel / n:.6f}" if vel_loss_weight > 0 else ""
        )
        onset_str = (
            f"  onset_h={total_onset_h / n:.6f}" if onset_head_loss_weight > 0 else ""
        )
        dur_str = (
            f"  dur_h={total_dur_h / n:.6f}" if dur_head_loss_weight > 0 else ""
        )
        if cvae:
            aux_str = f"  aux={total_aux / n:.6f}" if has_density_head and aux_loss_weight > 0 else ""
            print(
                f"epoch {total_epoch} (+{epoch}/{epochs})  loss={avg_loss:.6f}  "
                f"recon={total_recon / n:.6f}  kl={total_kl / n:.6f}  beta={beta_t:.3f}"
                + aux_str
                + iv_str
                + vel_str
                + onset_str
                + dur_str,
                flush=True,
            )
        else:
            print(
                f"epoch {total_epoch} (+{epoch}/{epochs})  loss={avg_loss:.6f}"
                f"{iv_str}{vel_str}",
                flush=True,
            )

        # 各 epoch 末に保存（長時間学習の途中落ち対策）。epochs は通算。
        role = role_from_checkpoint_dir(checkpoint_dir)
        ckpt_path = part_ckpt_path(role, checkpoint_dir, cvae=cvae)
        payload = {
            "model_state_dict": model.state_dict(),
            "epochs": total_epoch,
            "lr": lr,
            "model_type": ("cvae_film" if use_film else "cvae") if cvae else "unet",
            "in_channels": input_channels,
            "out_channels": 11,
            "role": role,
        }
        if cvae:
            payload["latent_dim"] = latent_dim
        if use_genre:
            payload["genre_dim"] = gdim
        torch.save(payload, ckpt_path)
        print(f"チェックポイント保存: {ckpt_path} (epochs={total_epoch})", flush=True)
        if mirror_ckpt_dir is not None:
            import json
            import shutil

            mirror_ckpt_dir = Path(mirror_ckpt_dir)
            mirror_ckpt_dir.mkdir(parents=True, exist_ok=True)
            mirror_path = mirror_ckpt_dir / ckpt_path.name
            shutil.copy2(ckpt_path, mirror_path)
            progress = {
                "completed_epochs": total_epoch,
                "ckpt": ckpt_path.name,
                "local_ckpt": str(ckpt_path),
                "mirror_ckpt": str(mirror_path),
            }
            (mirror_ckpt_dir / "progress.json").write_text(
                json.dumps(progress, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            print(
                f"Drive/mirror 保存: {mirror_path}  progress={total_epoch}",
                flush=True,
            )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="単一フォルダ学習（input=target）",
    )
    parser.add_argument(
        "--pairs-dir",
        type=Path,
        default=None,
        help="prepare_dataset.py で作った pairs ルート（input/ と target/）",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=SCRIPT_DIR / "checkpoints",
    )
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument(
        "--num-workers",
        type=int,
        default=None,
        help="DataLoader workers。未指定時 2。Windows でも可。0 で単糸",
    )
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument(
        "--overfit-single",
        action="store_true",
        help="1 パッチで過学習テスト",
    )
    parser.add_argument("--pos-weight", type=float, default=10.0)
    parser.add_argument(
        "--onset-weight",
        type=float,
        default=1.0,
        help="onset セルへの追加重み倍率（デフォルト 1.0 = 無効）",
    )
    parser.add_argument(
        "--midbar-onset-bonus",
        type=float,
        default=1.0,
        help="小節頭以外の onset への追加重み倍率（デフォルト 1.0 = 無効）",
    )
    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="既存チェックポイントから重みを読み込んで学習を継続する",
    )
    parser.add_argument(
        "--start-epoch",
        type=int,
        default=None,
        help=(
            "通算で完了済みの epoch 数を上書き（保存される epochs はこの値から加算）。"
            "Colab 切断後に ckpt 内の epochs がラン内カウンタのままのとき補正用"
        ),
    )
    parser.add_argument(
        "--mirror-ckpt-dir",
        type=Path,
        default=None,
        help="各 epoch 末に last.pt と progress.json をここへコピー（Drive パス可）",
    )
    parser.add_argument(
        "--encoder-weights",
        type=str,
        default=None,
        help="例: imagenet（ネットワーク接続が必要）",
    )
    parser.add_argument(
        "--require-power-cond",
        action="store_true",
        help="全inputに*_power.npyを必須化（13ch lead学習用）",
    )
    parser.add_argument(
        "--section-cond",
        action="store_true",
        help="section one-hot 7ch を連結（無いペアはゼロ、20ch lead用）",
    )
    parser.add_argument(
        "--require-section-cond",
        action="store_true",
        help="全inputに*_section.npyを必須化",
    )
    parser.add_argument(
        "--require-groove-cond",
        action="store_true",
        help="backing 用: *_groove.npy 必須（7stroke+arp one-hot → in=20）",
    )
    parser.add_argument(
        "--genre-cond",
        action="store_true",
        help="lead: *_genre.npy（MUSIC_AXES）を genre_proj に渡す",
    )
    parser.add_argument(
        "--require-genre-cond",
        action="store_true",
        help="全 input に *_genre.npy を必須化",
    )
    parser.add_argument(
        "--genre-dim",
        type=int,
        default=6,
        help="genre_vec 次元（MUSIC_AXES=6）",
    )
    parser.add_argument(
        "--cvae",
        action="store_true",
        help="確率的生成（条件付きVAE）で学習する。同じ入力から多様な出力を得る",
    )
    parser.add_argument(
        "--latent-dim",
        type=int,
        default=DEFAULT_LATENT_DIM,
        help="CVAE の潜在次元数",
    )
    parser.add_argument(
        "--beta",
        type=float,
        default=1.0,
        help="CVAE の KL 項の重み（大きいほど多様・小さいほど再構成優先）",
    )
    parser.add_argument(
        "--kl-anneal-epochs",
        type=int,
        default=20,
        help="KL 圧力を 0 から徐々に増やす epoch 数。長いほど崩壊しにくい（デフォルト 20）",
    )
    parser.add_argument(
        "--free-bits",
        type=float,
        default=0.0,
        help=(
            "z の各次元が持つべき最低情報量（KL の下限）。"
            "0.5 程度で z を無視した崩壊を防げる。0 で無効（従来動作）"
        ),
    )
    parser.add_argument(
        "--mask-ratio",
        type=float,
        default=0.0,
        help="骨格の時間軸マスク率（0.0=なし, 0.5=半分隠す）。z を活性化して多様フレーズを促す",
    )
    parser.add_argument(
        "--use-film",
        action="store_true",
        help="FiLMCVAEUNet を使用する。z を全デコーダ層に注入して posterior collapse を防ぐ",
    )
    parser.add_argument(
        "--aux-loss-weight",
        type=float,
        default=0.1,
        help=(
            "補助損失（z → ノート密度予測）の重み。"
            "0 で無効。0.1 程度で z への勾配経路を補強できる（FiLMCVAEUNet のみ有効）"
        ),
    )
    parser.add_argument(
        "--interval-loss-weight",
        type=float,
        default=0.0,
        help="連続 onset の |Δpitch| を target に近づける損失の重み（0 で無効）",
    )
    parser.add_argument(
        "--vel-loss-weight",
        type=float,
        default=0.0,
        help="強弱 L1（*_vel.npy があるパッチのみ）。Stage1=0 / Stage2>0",
    )
    parser.add_argument(
        "--onset-head-loss-weight",
        type=float,
        default=0.0,
        help="発音ヘッド BCE（ピアノロール onset から教師）。0 で無効",
    )
    parser.add_argument(
        "--dur-head-loss-weight",
        type=float,
        default=0.0,
        help="長さヘッド L1（onset セルのみ）。0 で無効",
    )
    parser.add_argument(
        "--freeze-backbone",
        action="store_true",
        help="本体凍結。onset/dur/vel/genre_proj だけ学習（短時間追加用）",
    )
    parser.add_argument(
        "--train-genre-proj-only",
        action="store_true",
        help="既存 ckpt を凍結し genre_proj だけ学習（lead ジャンル条件付け用）",
    )
    parser.add_argument(
        "--amp",
        action="store_true",
        help="CUDA AMP(fp16) を使う。AdaIN/FiLM では NaN 化しやすいので既定 OFF",
    )
    parser.add_argument(
        "--cache-dataset",
        action="store_true",
        help="全パッチを起動時に RAM へ載せる（大規模 pairs では Colab 切断の原因になりやすい）",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="互換用。既定で cache OFF。指定時も cache OFF（明示）",
    )
    args = parser.parse_args()

    data_dir = args.data_dir
    if data_dir is None and args.pairs_dir is None:
        data_dir = (
            SCRIPT_DIR / "stash" / "data_legacy" / "patches" / "test1"
        )

    train(
        data_dir,
        args.checkpoint_dir,
        pairs_dir=args.pairs_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        overfit_single=args.overfit_single,
        encoder_weights=args.encoder_weights,
        pos_weight=args.pos_weight,
        onset_weight=args.onset_weight,
        midbar_onset_bonus=args.midbar_onset_bonus,
        resume=args.resume,
        start_epoch=args.start_epoch,
        mirror_ckpt_dir=args.mirror_ckpt_dir,
        cvae=args.cvae,
        latent_dim=args.latent_dim,
        beta=args.beta,
        kl_anneal_epochs=args.kl_anneal_epochs,
        free_bits=args.free_bits,
        require_power_cond=args.require_power_cond,
        section_cond=args.section_cond,
        require_section_cond=args.require_section_cond,
        require_groove_cond=args.require_groove_cond,
        genre_cond=bool(args.genre_cond or args.require_genre_cond),
        require_genre_cond=args.require_genre_cond,
        genre_dim=args.genre_dim,
        mask_ratio=args.mask_ratio,
        use_film=args.use_film,
        aux_loss_weight=args.aux_loss_weight,
        interval_loss_weight=args.interval_loss_weight,
        vel_loss_weight=args.vel_loss_weight,
        onset_head_loss_weight=args.onset_head_loss_weight,
        dur_head_loss_weight=args.dur_head_loss_weight,
        freeze_backbone=bool(args.freeze_backbone),
        train_genre_proj_only=bool(args.train_genre_proj_only),
        use_amp=args.amp,
        cache_dataset=bool(args.cache_dataset) and not bool(args.no_cache),
        num_workers=args.num_workers,
    )


if __name__ == "__main__":
    main()
