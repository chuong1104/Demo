from __future__ import annotations

import numpy as np
import plotly.graph_objects as go

from .service import METHODS, read_json


def empty(title):
    fig = go.Figure()
    fig.update_layout(title=title, template="plotly_white")
    fig.add_annotation(text="Chưa có dữ liệu", x=0.5, y=0.5, showarrow=False)
    return fig


def line(title, series, ylabel):
    fig = go.Figure()
    for name, x, y in series:
        name = {"ours": "Có hiệu chỉnh thống kê", "ours_adv": "Hiệu chỉnh + ảnh đối kháng",
                "no_adapt": "Không hiệu chỉnh thống kê", "old_acc": "Lớp đã học trước đó",
                "new_acc": "Lớp vừa học"}.get(name, name)
        fig.add_trace(go.Scatter(name=name, x=x, y=y, mode="lines+markers", connectgaps=False))
    fig.update_layout(title=title, xaxis_title="Task / epoch", yaxis_title=ylabel,
                      template="plotly_white")
    return fig if series else empty(title)


def ellipse(fig, mean, covariance, name, color):
    values, vectors = np.linalg.eigh(covariance)
    theta = np.linspace(0, 2 * np.pi, 80)
    ring = np.stack([np.cos(theta), np.sin(theta)])
    points = np.asarray(mean)[:, None] + vectors @ np.diag(np.sqrt(np.maximum(values, 0) * 5.991)) @ ring
    fig.add_trace(go.Scatter(x=points[0], y=points[1], name=name + " · ellipse 95%",
                             mode="lines", line=dict(color=color), opacity=0.65))


def all_plots(service, feature_class=None):
    names = ["Độ chính xác qua các lượt học (%)", "Lớp cũ và lớp mới (%)", "Mức quên (điểm phần trăm)", "Task accuracy matrix (%)",
             "Confusion · counts", "Per-class accuracy (%)", "Loss", "PCA · shared basis",
             "Covariance · stale / transported / delta", "Mean drift (L2)", "Lambda validation MSE",
             "Adversarial acceptance", "Gaussian memory (MiB / method)", "Timing (seconds)",
             "Eigenvalues"]
    figs = [empty(n) for n in names]
    records = service.evaluations()
    if not records:
        return figs
    task_ids = [r["task"] for r in records]
    figs[0] = line(names[0], [(m, task_ids, [r["methods"][m]["accuracy"] for r in records])
                             for m in METHODS], "%")
    figs[1] = line(names[1], [(kind, task_ids, [r["methods"]["ours"][kind] for r in records])
                             for kind in ("old_acc", "new_acc")], "%")
    figs[2] = line(names[2], [(m, task_ids, [r["methods"][m]["forgetting"] for r in records])
                             for m in METHODS], "percentage points")
    latest = records[-1]["task"]
    matrix = [[*r["methods"]["ours"]["task_accuracy"],
               *([None] * (latest - r["task"]))] for r in records]
    figs[3] = go.Figure(go.Heatmap(z=matrix, x=list(range(1, latest + 1)), y=task_ids,
                                  colorbar=dict(title="%")))
    figs[3].update_layout(title=names[3], xaxis_title="Evaluation task", yaxis_title="Checkpoint")
    artifact = service.path / "evaluator_artifacts" / f"task_{latest:03d}"
    confusion = read_json(artifact / "confusion.json")["ours"]
    bank = service.load_banks(latest)["ours"]
    labels = [service.data.names[c] for c in bank.class_ids]
    figs[4] = go.Figure(go.Heatmap(z=confusion, x=labels, y=labels))
    figs[4].update_layout(title=names[4], xaxis_title="Predicted", yaxis_title="True")
    counts = np.asarray(confusion)
    totals = counts.sum(1)
    acc = np.divide(counts.diagonal() * 100., totals, out=np.full(len(totals), np.nan), where=totals > 0)
    figs[5] = go.Figure(go.Bar(x=labels, y=acc))
    figs[5].update_layout(title=names[5], yaxis_title="%")
    histories, details = [], []
    for t in range(1, latest + 1):
        d = read_json(service.checkpoint(t)[0] / "details.json")
        details.append(d)
        histories.extend(d["epochs"])
    figs[6] = line(names[6], [(key, list(range(1, len(histories) + 1)), [h[key] for h in histories])
                             for key in ("total", "ce", "kd", "ac")], "Loss")
    feature = read_json(artifact / "features.json")
    figs[7] = go.Figure()
    palette = ["#2563eb", "#059669", "#dc2626", "#9333ea", "#d97706"]
    selected = feature["classes"][:5]
    for entry, color in zip(selected, palette):
        name = service.data.names[entry["class_id"]]
        points = np.asarray(entry["points"])
        figs[7].add_trace(go.Scatter(x=points[:, 0], y=points[:, 1], name=name + " · test",
                                     mode="markers", marker=dict(color=color, size=4)))
        ellipse(figs[7], entry["mean"], entry["covariance_2d"], name, color)
        if "stale_mean" in entry:
            stale, current = entry["stale_mean"], entry["mean"]
            ellipse(figs[7], stale, entry["stale_covariance_2d"], name + " · stale", "#94a3b8")
            figs[7].add_annotation(x=current[0], y=current[1], ax=stale[0], ay=stale[1],
                                   axref="x", ayref="y", showarrow=True, arrowcolor=color)
    figs[7].update_layout(title=f"PCA · {feature['basis_id']} · Gaussian 2D 95% assumption",
                          xaxis_title="PC1", yaxis_title="PC2", template="plotly_white")
    candidates = feature["classes"]
    chosen = next((e for e in candidates if str(e["class_id"]) == str(feature_class)),
                  next((e for e in candidates if "stale_covariance" in e), candidates[0]))
    from plotly.subplots import make_subplots
    figs[8] = make_subplots(rows=1, cols=3, subplot_titles=["Stale", "Transported", "Delta"])
    current = np.asarray(chosen["covariance"])
    stale = np.asarray(chosen.get("stale_covariance", chosen["covariance"]))
    bound = max(float(abs(stale).max()), float(abs(current).max()), 1e-12)
    for col, values in enumerate([stale, current, current - stale], 1):
        figs[8].add_trace(go.Heatmap(z=values, zmin=-bound, zmax=bound, colorscale="RdBu",
                                     showscale=col == 3), row=1, col=col)
    figs[8].update_layout(title=f"Raw covariance · {service.data.names[chosen['class_id']]} · "
                          + ("first task: no stale statistics" if "stale_covariance" not in chosen else "shared color scale"))
    figs[9] = go.Figure()
    for key in ("stale_mean_error", "mean_error"):
        figs[9].add_trace(go.Bar(name=key, x=[e["class_id"] for e in candidates],
                                 y=[e.get(key) for e in candidates]))
    figs[9].update_layout(title=names[9], xaxis_title="Class ID", yaxis_title="L2 vs test empirical mean")
    diag = details[-1]["diagnostics"]
    curves = []
    for method, d in diag.items():
        for space in ("h", "z"):
            scores = d[f"scores_{space}"]
            curves.append((method + " · " + space, [s["lambda"] for s in scores],
                           [s["val_residual"] for s in scores]))
    if curves:
        figs[10] = line(names[10], curves, "Held-out real MSE")
        figs[10].update_xaxes(type="log", title="Lambda")
    adv = diag.get("ours_adv", {}).get("adversarial", [])
    if adv:
        figs[11] = go.Figure()
        for key in ("accepted", "rejected"):
            figs[11].add_trace(go.Bar(name=key, x=[a["target_class"] for a in adv],
                                      y=[a["n_accepted"] if key == "accepted" else
                                         a["n_candidates"] - a["n_accepted"] for a in adv]))
        figs[11].update_layout(title=names[11], barmode="stack", xaxis_title="Old class ID",
                               yaxis_title="Current-task candidates")
    figs[12] = line(names[12], [(m, list(range(1, latest + 1)),
                                [d["stats_bytes"][m] / 1024**2 for d in details]) for m in METHODS], "MiB")
    figs[13] = go.Figure()
    for stage in ("stage1", "stage2"):
        figs[13].add_trace(go.Bar(name=stage, x=list(range(1, latest + 1)),
                                  y=[d["timing"][stage] for d in details]))
    figs[13].add_trace(go.Bar(name="evaluation", x=task_ids, y=[r["evaluation_sec"] for r in records]))
    figs[13].update_layout(title=names[13], barmode="stack", xaxis_title="Task", yaxis_title="seconds")
    figs[14] = line(names[14], [("raw projected covariance", list(range(64)), chosen["eigenvalues"])], "eigenvalue")
    for fig in figs:
        fig.update_layout(template="plotly_white")
        fig.add_annotation(text=f"{service.run_id} · v{latest:03d}", xref="paper", yref="paper",
                           x=1, y=1.12, showarrow=False, font=dict(size=10))
    return figs
