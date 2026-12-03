from __future__ import annotations


def prototype_adversarial_attack(
    old_model,
    x_init,
    target_mu,
    eta: float,
    K: int,
):
    """Eq.(7) & Eq.(8): Prototype-directed normalized gradient descent trên ảnh đầu vào.
    - old_model: mô hình z^{t-1} ĐÃ ĐÓNG BĂNG (eval, requires_grad=False)
    - x_init: [B, 3, H, W] ảnh ứng viên khởi tạo
    - target_mu: [B, S] prototype mục tiêu μ_c^{t-1}
    - eta: step size
    - K: số bước cập nhật
    Trả về: (x_adv [B, 3, H, W], loss_trace [B, K+1] tính cả trước và sau K bước)
    """
    import torch

    old_model.eval()
    for p in old_model.parameters():
        p.requires_grad_(False)

    x = x_init.clone().detach()
    tgt = target_mu.detach().float().to(x.device)
    traces = []

    for _ in range(int(K)):
        x.requires_grad_(True)
        _, z = old_model(x)
        loss_per_sample = ((z.float() - tgt) ** 2).sum(dim=1)  # [B]
        traces.append(loss_per_sample.detach().cpu())
        (grad,) = torch.autograd.grad(loss_per_sample.sum(), x)
        gnorm = grad.flatten(1).norm(p=2, dim=1).clamp_min(1e-12).view(-1, 1, 1, 1)
        x = (x - float(eta) * (grad / gnorm)).detach()

    with torch.no_grad():
        _, z_end = old_model(x)
        final_loss = ((z_end.float() - tgt) ** 2).sum(dim=1).cpu()
        traces.append(final_loss)

    loss_trace = torch.stack(traces, dim=1).numpy()  # [B, K+1]
    return x, loss_trace

