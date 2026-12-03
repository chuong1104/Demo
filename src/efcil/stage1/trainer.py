from __future__ import annotations

from pathlib import Path
from typing import Any

from ..utils import atomic_torch_save, autocast_ctx
from .losses import anti_collapse_loss, build_distiller, kd_loss


def train_stage1_task(
    model,
    old_model,
    train_loader,
    task_classes: list[int],
    cfg: dict[str, Any],
    task_idx_1based: int,
    ckpt_dir: Path,
    device: str = "cuda",
) -> dict[str, Any]:
    """Stage I – Representation Learning (Eq. 2): L_rep = L_CE + lambda_KD * L_KD + L_AC.
    Hỗ trợ tự động resume theo từng epoch nếu phiên Colab bị ngắt.
    """
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    s1 = cfg["stage1"]
    hw = cfg.get("hardware", {})
    precision = hw.get("precision", "fp32") if device.startswith("cuda") else "fp32"
    epochs = int(s1["epochs_first_task"] if task_idx_1based == 1 else s1["epochs_incremental"])
    lr = float(s1["lr"])
    backbone_lr = s1.get("backbone_lr", None)
    wd = float(s1.get("weight_decay", 5e-4))
    momentum = float(s1.get("momentum", 0.9))
    lam_kd = float(s1.get("lambda_kd", 10.0))
    lam_ac = float(s1.get("lambda_ac", 10.0))
    opt_name = str(s1.get("optimizer", "sgd")).lower()
    sched_name = str(s1.get("scheduler", "multistep")).lower()

    # Ánh xạ nhãn toàn cục của Task hiện tại sang 0..|C_t|-1 cho CrossEntropy head tạm thời
    cls_to_local = {int(c): i for i, c in enumerate(task_classes)}
    head = nn.Linear(model.proj_dim, len(task_classes)).to(device)
    distiller = build_distiller(model.proj_dim).to(device) if task_idx_1based > 1 else None

    model.to(device)
    if old_model is not None:
        old_model.to(device)
        old_model.eval()
        for p in old_model.parameters():
            p.requires_grad_(False)

    head_and_dist_params = list(head.parameters()) + (list(distiller.parameters()) if distiller is not None else [])
    if backbone_lr is not None and hasattr(model, "backbone") and hasattr(model, "projector"):
        backbone_params = list(model.backbone.parameters())
        proj_params = list(model.projector.parameters())
        param_groups = [
            {"params": backbone_params, "lr": float(backbone_lr)},
            {"params": proj_params + head_and_dist_params, "lr": lr},
        ]
        params = backbone_params + proj_params + head_and_dist_params
    else:
        params = list(model.parameters()) + head_and_dist_params
        param_groups = [{"params": params, "lr": lr}]

    if opt_name == "adamw":
        optimizer = torch.optim.AdamW(param_groups, lr=lr, weight_decay=wd)
    else:
        optimizer = torch.optim.SGD(param_groups, lr=lr, momentum=momentum, weight_decay=wd)

    if sched_name == "multistep":
        milestones = [int(m) for m in s1.get("milestones", [60, 120, 180])]
        lr_gamma = float(s1.get("lr_gamma", 0.1))
        scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=milestones, gamma=lr_gamma)
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    use_scaler = precision == "fp16" and device.startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    start_epoch = 0
    history: list[dict[str, float]] = []
    resume_file = ckpt_dir / "stage1_last.pt"
    if resume_file.exists():
        saved = torch.load(resume_file, map_location=device, weights_only=False)
        model.load_state_dict(saved["model"])
        head.load_state_dict(saved["head"])
        if distiller is not None and saved.get("distiller") is not None:
            distiller.load_state_dict(saved["distiller"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        start_epoch = int(saved["epoch"]) + 1
        history = list(saved.get("history", []))
        print(f"[Task {task_idx_1based}] Resume Stage I từ epoch {start_epoch + 1}/{epochs}")

    for epoch in range(start_epoch, epochs):
        model.train()
        head.train()
        if distiller is not None:
            distiller.train()

        total_loss, total_ce, total_kd, total_ac, n_batches = 0.0, 0.0, 0.0, 0.0, 0
        for x, y_global in train_loader:
            x = x.to(device, non_blocking=True)
            y_local = torch.tensor(
                [cls_to_local[int(c)] for c in y_global.tolist()],
                dtype=torch.long,
                device=device,
            )

            with autocast_ctx(precision):
                _, z = model(x)
                logits = head(z)
                l_ce = F.cross_entropy(logits, y_local)
                if task_idx_1based > 1 and old_model is not None and distiller is not None:
                    with torch.no_grad():
                        _, z_old = old_model(x)
                    l_kd = kd_loss(distiller, z, z_old)
                else:
                    l_kd = l_ce.new_tensor(0.0)

            # Anti-collapse chạy bên ngoài vùng autocast (Cholesky float32)
            l_ac = anti_collapse_loss(z) if lam_ac > 0 else l_ce.new_tensor(0.0)
            loss = l_ce + lam_kd * l_kd + lam_ac * l_ac

            optimizer.zero_grad(set_to_none=True)
            if use_scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(params, max_norm=5.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, max_norm=5.0)
                optimizer.step()

            total_loss += float(loss.item())
            total_ce += float(l_ce.item())
            total_kd += float(l_kd.item())
            total_ac += float(l_ac.item())
            n_batches += 1

        scheduler.step()
        denom = max(1, n_batches)
        ep_stat = {
            "epoch": epoch + 1,
            "loss": round(total_loss / denom, 5),
            "ce": round(total_ce / denom, 5),
            "kd": round(total_kd / denom, 5),
            "ac": round(total_ac / denom, 5),
        }
        history.append(ep_stat)
        if (epoch + 1) % max(1, epochs // 5) == 0 or (epoch + 1) == epochs:
            print(
                f"[Task {task_idx_1based}][Epoch {epoch + 1:03d}/{epochs:03d}] "
                f"loss={ep_stat['loss']:.4f} (ce={ep_stat['ce']:.4f}, kd={ep_stat['kd']:.4f}, ac={ep_stat['ac']:.4f})"
            )

        atomic_torch_save(
            {
                "epoch": epoch,
                "model": model.state_dict(),
                "head": head.state_dict(),
                "distiller": distiller.state_dict() if distiller is not None else None,
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "history": history,
            },
            resume_file,
        )

    if resume_file.exists():
        resume_file.unlink()

    model.eval()
    return {"epochs": epochs, "history": history}

