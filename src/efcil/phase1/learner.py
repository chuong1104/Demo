from __future__ import annotations

import copy
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from efcil.models.efcil_net import build_efcil_net
from efcil.stage1.losses import anti_collapse_loss, build_distiller, kd_loss
from efcil.stage2.transport import estimate_transport
from efcil.stats.gaussian import compute_new_class_stats, concat_stats, transport_old_stats
from efcil.utils import atomic_torch_save, autocast_ctx, seed_everything
from .data import TaskDataset, loader, normalize


class Cancelled(RuntimeError):
    pass


def check_cancel(event):
    if event.is_set():
        raise Cancelled("Đã hủy tại điểm an toàn; giữ nguyên checkpoint đã commit")


def new_model():
    return build_efcil_net(pretrained=False, cifar_stem=True)


def freeze(model):
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


@torch.no_grad()
def features(model, dataset, cfg, cancel):
    hs, zs, ys = [], [], []
    model.eval()
    for x, y in loader(dataset, cfg):
        check_cancel(cancel)
        h, z = model(normalize(x.to(cfg["device"])))
        hs.append(h.float().cpu().numpy())
        zs.append(z.float().cpu().numpy())
        ys.append(y.numpy())
    if not hs:
        raise ValueError("Empty feature dataset")
    return np.concatenate(hs), np.concatenate(zs), np.concatenate(ys)


def representation(previous, task, cfg, task_index, workdir, cancel, progress):
    """Only current TaskData enters this function; resumable at epoch boundaries."""
    seed = int(cfg["seed"]) + task_index * 1000
    seed_everything(seed)
    device = cfg["device"]
    model = copy.deepcopy(previous) if previous is not None else new_model()
    model.to(device).train()
    for p in model.parameters():
        p.requires_grad_(True)
    teacher = freeze(copy.deepcopy(previous).to(device)) if previous is not None else None
    head = nn.Linear(64, len(task.classes)).to(device)
    distiller = build_distiller(64).to(device) if teacher is not None else None
    params = list(model.parameters()) + list(head.parameters())
    if distiller is not None:
        params += list(distiller.parameters())
    opt = torch.optim.SGD(params, lr=cfg["lr"], momentum=0.9,
                          weight_decay=cfg["weight_decay"])
    epochs = int(cfg["epochs_first"] if previous is None else cfg["epochs_next"])
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, max(epochs, 1))
    scaler = torch.amp.GradScaler("cuda", enabled=device.startswith("cuda") and cfg["precision"] == "fp16")
    resume_path = workdir / "epoch.pt"
    start, history = 0, []
    if resume_path.exists():
        state = torch.load(resume_path, map_location=device, weights_only=True)
        model.load_state_dict(state["model"])
        head.load_state_dict(state["head"])
        if distiller is not None:
            distiller.load_state_dict(state["distiller"])
        opt.load_state_dict(state["optimizer"])
        schedule.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        start, history = state["epoch"], state["history"]
    for epoch in range(start, epochs):
        # Epoch seed fixes shuffle, augmentation and dropout after a Colab reconnect.
        seed_everything(seed + epoch)
        model.train()
        sums, n = np.zeros(4), 0
        started = time.monotonic()
        for x, global_y in loader(task.train, cfg, True, seed + epoch):
            check_cancel(cancel)
            if not set(global_y.tolist()) <= set(task.classes):
                raise ValueError("Current-task isolation violated")
            y = torch.tensor([task.classes.index(int(c)) for c in global_y], device=device)
            x = normalize(x.to(device))
            opt.zero_grad(set_to_none=True)
            with autocast_ctx(cfg["precision"] if device.startswith("cuda") else "fp32"):
                _, z = model(x)
                ce = F.cross_entropy(head(z), y)
                if teacher is not None:
                    with torch.no_grad():
                        _, old_z = teacher(x)
                    kd = kd_loss(distiller, z, old_z)
                else:
                    kd = ce.new_zeros(())
            ac = anti_collapse_loss(z)
            loss = ce + cfg["lambda_kd"] * kd + cfg["lambda_ac"] * ac
            if not torch.isfinite(loss):
                raise FloatingPointError("Loss không finite; task chưa được commit")
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 5.0, error_if_nonfinite=True)
            scaler.step(opt)
            scaler.update()
            sums += np.array([loss.item(), ce.item(), kd.item(), ac.item()]) * len(y)
            n += len(y)
        schedule.step()
        row = dict(zip(["total", "ce", "kd", "ac"], (sums / n).tolist()))
        row.update(task=task_index, epoch=epoch + 1, lr=opt.param_groups[0]["lr"],
                   elapsed_sec=time.monotonic() - started)
        history.append(row)
        atomic_torch_save({"model": model.state_dict(), "head": head.state_dict(),
                           "distiller": distiller.state_dict() if distiller else None,
                           "optimizer": opt.state_dict(), "scheduler": schedule.state_dict(),
                           "scaler": scaler.state_dict(), "epoch": epoch + 1,
                           "history": history}, resume_path)
        progress(f"Task {task_index} · epoch {epoch + 1}/{epochs} · loss {row['total']:.4f}")
    return freeze(model), teacher, history


def identity_fit(x, y, vx, vy, grid):
    if len(x) == 0 or len(vx) == 0 or not grid or min(grid) <= 0:
        raise ValueError("Ridge requires real train/held-out pairs and positive lambdas")
    scores = []
    for lam in grid:
        phi = estimate_transport(x, y, lam)
        scores.append({"lambda": float(lam),
                       "val_residual": float(np.mean((vx @ phi - vy)**2))})
    # Fixed tie break: first element of the persisted grid.
    lam = min(scores, key=lambda s: s["val_residual"])["lambda"]
    return lam, scores


def adversarial_pairs(old, new, pixels, zo, bank, cfg, cancel):
    """Optimize RAW [0,1] pixels. No input/thumbnail is serialized."""
    device = cfg["device"]
    all_pairs = [[], [], [], []]
    summary = []
    mu = torch.as_tensor(bank.mu, dtype=torch.float32, device=device)
    for col, cid in enumerate(bank.class_ids):
        check_cancel(cancel)
        d = ((zo - bank.mu[col])**2).sum(1)
        ids = np.argsort(d)[:min(int(cfg["r"]), len(d))]
        accepted_count, before, after = 0, [], []
        traces = []
        for offset in range(0, len(ids), int(cfg["batch_size"])):
            check_cancel(cancel)
            idx = ids[offset:offset + int(cfg["batch_size"])]
            x = torch.stack([pixels[int(i)][0] for i in idx]).to(device)
            batch_trace = []
            for _ in range(int(cfg["K"])):
                check_cancel(cancel)
                x = x.detach().requires_grad_(True)
                _, z = old(normalize(x))
                objective = ((z - mu[col])**2).sum(1)
                batch_trace.append(float(objective.detach().mean()))
                grad, = torch.autograd.grad(objective.sum(), x)
                norm = grad.flatten(1).norm(dim=1).clamp_min(1e-12)[:, None, None, None]
                x = (x - float(cfg["eta"]) * grad / norm).detach().clamp(0, 1)
            with torch.no_grad():
                ho, za = old(normalize(x))
                hn, zn = new(normalize(x))
                distances = ((za[:, None] - mu[None])**2).sum(2)
                accepted = distances.argmin(1) == col
                accepted_count += int(accepted.sum())
                before.extend(d[idx].tolist())
                after.extend(distances[:, col].cpu().tolist())
                batch_trace.append(float(distances[:, col].mean()))
                traces.append(batch_trace)
                for target, values in zip(all_pairs, [ho, za, hn, zn]):
                    target.append(values[accepted].cpu().numpy())
            del x
        summary.append({"target_class": cid, "n_candidates": len(ids),
                        "n_accepted": accepted_count, "mean_distance_before": float(np.mean(before)),
                        "mean_distance_after": float(np.mean(after)),
                        "loss_trace": np.mean(traces, axis=0).tolist()})
    return [np.concatenate(p) for p in all_pairs], summary


def adapt(old, new, task, banks, cfg, cancel, progress):
    pixels = TaskDataset(task.train.images, task.train.labels)
    hn, zn, y = features(new, pixels, cfg, cancel)
    fresh = compute_new_class_stats(hn, zn, y, task.classes)
    diagnostics, matrices = {}, {}
    if old is None:
        return {m: copy.deepcopy(fresh) for m in banks}, diagnostics, matrices
    progress("Stage II · real pairs và held-out validation (không dùng test)")
    ho, zo, _ = features(old, pixels, cfg, cancel)
    vho, vzo, _ = features(old, task.val, cfg, cancel)
    vhn, vzn, _ = features(new, task.val, cfg, cancel)
    lh, sh = identity_fit(ho, hn, vho, vhn, cfg["lambda_grid"])
    lz, sz = identity_fit(zo, zn, vzo, vzn, cfg["lambda_grid"])
    real = [np.concatenate([a, b]) for a, b in zip([ho, zo, hn, zn], [vho, vzo, vhn, vzn])]
    result = {}
    for method, bank in banks.items():
        check_cancel(cancel)
        if method == "no_adapt":
            result[method] = concat_stats(bank, fresh)
            continue
        pairs = real
        summary = []
        if method == "ours_adv":
            progress("Stage II · adversarial pixels và NCM acceptance")
            adv, summary = adversarial_pairs(old, new, pixels, zo, bank, cfg, cancel)
            pairs = [np.concatenate([a, b]) for a, b in zip(real, adv)]
        ph = estimate_transport(pairs[0], pairs[2], lh)
        pz = estimate_transport(pairs[1], pairs[3], lz)
        updated = transport_old_stats(bank, ph, pz, new.P, new.b)
        result[method] = concat_stats(updated, fresh)
        matrices[method] = {"phi_h": ph, "phi_z": pz}
        diagnostics[method] = {
            "lambda_h": lh, "lambda_z": lz, "scores_h": sh, "scores_z": sz,
            "n_real": len(real[0]), "n_adv": len(pairs[0]) - len(real[0]),
            "identity_h": float(np.linalg.norm(ph - np.eye(512))),
            "identity_z": float(np.linalg.norm(pz - np.eye(64))),
            "condition_h": float(np.linalg.cond(pairs[0].astype(np.float64).T @ pairs[0].astype(np.float64) + lh * np.eye(512))),
            "condition_z": float(np.linalg.cond(pairs[1].astype(np.float64).T @ pairs[1].astype(np.float64) + lz * np.eye(64))),
            "residual_before": float(np.mean((real[1] - real[3])**2)),
            "residual_after": float(np.mean((real[1] @ pz - real[3])**2)),
            "adversarial": summary,
        }
    return result, diagnostics, matrices


class GaussianClassifier:
    """Cached correlation Cholesky; raw bank remains untouched."""

    def __init__(self, bank, gamma):
        self.ids = np.asarray(bank.class_ids)
        self.mu = bank.mu.astype(np.float64).copy()
        self.mu /= np.maximum(np.linalg.norm(self.mu, axis=1, keepdims=True), 1e-12)
        self.factors, self.jitter = [], []
        for raw in bank.Sigma:
            cov = raw.astype(np.float64).copy()
            cov += gamma * max(np.trace(cov) / len(cov), 1e-12) * np.eye(len(cov))
            scale = np.sqrt(np.maximum(np.diag(cov), 1e-12))
            corr = cov / np.outer(scale, scale)
            corr = (corr + corr.T) / 2
            for jitter in (0., 1e-10, 1e-8, 1e-6, 1e-4, 1e-2):
                try:
                    factor = np.linalg.cholesky(corr + jitter * np.eye(len(corr)))
                    break
                except np.linalg.LinAlgError:
                    continue
            else:
                raise ValueError("Correlation matrix is not PSD")
            self.factors.append(factor)
            self.jitter.append(jitter)

    def predict(self, z, k=5):
        z = np.asarray(z, dtype=np.float64)
        z = z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-12)
        distances = []
        for mu, factor in zip(self.mu, self.factors):
            whitened = np.linalg.solve(factor, (z - mu).T)
            distances.append((whitened**2).sum(0))
        d = np.stack(distances, 1)
        order = np.argsort(d, axis=1)[:, :min(k, len(self.ids))]
        return self.ids[order], np.take_along_axis(d, order, axis=1)


def validate_banks(banks):
    for bank in banks.values():
        if len(set(bank.class_ids)) != len(bank.class_ids):
            raise ValueError("Duplicate bank class ID")
        for a in (bank.m, bank.mu, bank.Sigma):
            if not np.isfinite(a).all():
                raise FloatingPointError("Non-finite Gaussian bank")
        if np.linalg.eigvalsh(bank.Sigma).min() < -1e-5:
            raise ValueError("Covariance failed PSD check")


def stats_bytes(bank):
    return sum(a.nbytes for a in (bank.m, bank.mu, bank.Sigma))
