"""Figures for OVERFITTING_REPORT.md from runs/overfit/*.json (diag_overfit.py, ckpt_table.py, train_curve.py).

    python g1_4d/ckpt_table.py && python g1_4d/fig_overfit.py        -> runs/figures/overfit/*.png, *.pdf
"""
import json
import os

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R, OUT = f"{ROOT}/runs/overfit", f"{ROOT}/runs/figures/overfit"
MODELS = (("12D v3", "v3", "h12v3"), ("12D v4", "v4", "h12v4"), ("14D v4", "14d", "h14v4"))
COL = {"12D v3": "#257de0", "12D v4": "#f47230", "14D v4": "#00b894"}        # one colour per model, everywhere
MARK = {"12D v3": "o", "12D v4": "s", "14D v4": "D"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
BINS = ["0-64", "64-128", "128-256", "256-384", "384-512"]
plt.rcParams.update({"font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "text.color": INK, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
                     "grid.linewidth": 0.8, "axes.axisbelow": True, "axes.titlesize": 10, "axes.titleweight": "bold",
                     "axes.titlelocation": "left", "legend.frameon": False, "pdf.fonttype": 42, "figure.dpi": 150})


def load(f):
    p = f"{R}/{f}.json"
    return json.load(open(p)) if os.path.exists(p) else None


def line(ax, x, y, m, label=None, lo=None, hi=None, ls="-", hollow=False):
    c = COL[m]
    ax.plot(x, y, ls=ls, lw=2, color=c, marker=MARK[m], ms=7, mec="white" if not hollow else c, mew=1.2,
            mfc=c if not hollow else "white", label=label or m, solid_capstyle="round", zorder=3)
    if lo is not None:
        ax.vlines(x, lo, hi, color=c, lw=1.2, alpha=0.6, zorder=2)


def steps_axis(ax):
    ax.set_xticks([40, 80, 120, 160, 200])
    ax.set_xlabel("training steps (thousand)")
    ax.grid(axis="x", visible=False)


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(f"{OUT}/{name}.png", dpi=200, bbox_inches="tight")
    fig.savefig(f"{OUT}/{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


def wilson(k, n, z=1.96):
    p = k / n
    c, h = (p + z * z / 2 / n) / (1 + z * z / n), z * np.sqrt(p * (1 - p) / n + z * z / 4 / n / n) / (1 + z * z / n)
    return c - h, c + h


def fig_success():
    tr, tab = load("train_curves"), load("ckpt_table")["tests"]
    fig, ax = plt.subplots(1, 2, figsize=(7.6, 2.9), gridspec_kw=dict(wspace=0.3))
    for m, k, _ in MODELS:
        c = [r for r in tr[k] if r["ksteps"] >= 30]
        ax[0].plot([r["ksteps"] - 5 for r in c], [r["loss"] * 1e3 for r in c], lw=2, color=COL[m], label=m, solid_capstyle="round")
        xs = sorted({t["steps"] for t in tab if t["model"] == m})
        g = [(sum(t["good"] for t in tab if t["model"] == m and t["steps"] == x), sum(t["n"] for t in tab if t["model"] == m and t["steps"] == x)) for x in xs]
        ci = np.array([wilson(*v) for v in g]) * 100
        dx = {"12D v3": -2, "12D v4": 0, "14D v4": 2}[m]
        line(ax[1], np.array(xs) + dx, [100 * a / n for a, n in g], m, lo=ci[:, 0], hi=ci[:, 1])
    ax[0].set(title="Training loss keeps falling", ylabel="training loss (x 1000)")
    ax[1].set(title="Success in the simulator falls", ylabel="good episodes (%)", ylim=(0, 85))
    for a in ax:
        steps_axis(a)
    ax[0].legend()
    save(fig, "1_loss_vs_success")


def rows():
    """Rows per model; gradient numbers = those of the averaged weights (<file>_gradema.json), the ones the planner uses."""
    out = {}
    for m, _, f in MODELS:
        if d := load(f):
            g = {r["step"]: r for r in (load(f + "_gradema") or dict(rows=[]))["rows"]}
            out[m] = [{**{k: v for k, v in r.items() if not k.startswith("cos_")},
                       **{k: v for k, v in g.get(r["step"], {}).items() if k.startswith("cos_")}} for r in d["rows"]]
    return out


def ks(q):
    return [round(r["step"] / 1000) for r in q]


def fig_gap(D):
    fig, ax = plt.subplots(1, len(D), figsize=(2.7 * len(D), 2.9), sharey=True, squeeze=False, gridspec_kw=dict(wspace=0.12))
    for a, (m, q) in zip(ax[0], D.items()):
        for k, lab, h, ls in (("train", "training episodes", False, "-"), ("new", "new episodes", True, "-")):
            y, s = np.array([r[f"loss_{k}"] for r in q]) * 1e3, np.array([r[f"loss_sem_{k}"] for r in q]) * 1.96e3
            line(a, ks(q), y, m, lab, y - s, y + s, ls, h)
        a.set_title(m)
        steps_axis(a)
        a.legend(loc="best", fontsize=8)
    ax[0][0].set_ylabel("denoising loss (x 1000)")
    save(fig, "2_train_vs_new_loss")


def fig_heat(D):
    from matplotlib.colors import LinearSegmentedColormap
    cm = LinearSegmentedColormap.from_list("b", ["#f3f8fe", "#9cc5f4", "#257de0", "#0d3b73"])
    fig, ax = plt.subplots(1, len(D), figsize=(2.8 * len(D), 2.7), sharey=True, squeeze=False, gridspec_kw=dict(wspace=0.1))
    Z = {m: np.array([[b / a for a, b in zip(r["loss_bins_train"], r["loss_bins_new"])] for r in q]).T for m, q in D.items()}
    hi = max(z.max() for z in Z.values())
    for a, (m, z) in zip(ax[0], Z.items()):
        im = a.imshow(z, cmap=cm, vmin=1, vmax=hi, aspect="auto")
        for i in range(z.shape[0]):
            for j in range(z.shape[1]):
                a.text(j, i, f"{z[i, j]:.2f}", ha="center", va="center", fontsize=8, color="white" if z[i, j] > 1 + 0.5 * (hi - 1) else INK)
        a.set_xticks(range(z.shape[1]), ks(D[m]))
        a.set_yticks(range(5), BINS)
        a.set(title=m, xlabel="training steps (thousand)")
        a.grid(False)
        a.set_xticks(np.arange(-0.5, z.shape[1]), minor=True)
        a.set_yticks(np.arange(-0.5, 5), minor=True)
        a.grid(which="minor", color="white", lw=2)
        a.tick_params(which="both", length=0)
    ax[0][0].set_ylabel("noise level (0 = last, finest step)")
    cb = fig.colorbar(im, ax=ax[0], fraction=0.02, pad=0.02)
    cb.set_label("loss on new / on training episodes")
    cb.outline.set_visible(False)
    save(fig, "3_gap_by_noise_level")


def fig_grad(D):
    """Cosine of the training and the new-episode gradient over the cosine that two samples of the same kind reach (removes
    the sampling noise of the windows). Tap against kick gradients are not drawn: no consistent result (OVERFITTING_REPORT.md, 6)."""
    fig, ax = plt.subplots(figsize=(4.2, 2.9))
    for m, v in D.items():
        if "cos_train_new" in v[0]:
            line(ax, ks(v), [r["cos_train_new"] / np.sqrt(r["cos_half_train"] * r["cos_half_new"]) for r in v], m)
    ax.axhline(1, color=INK2, lw=1.5, ls=(0, (4, 3)))
    ax.set(title="Training against new episodes", ylabel="agreement of the gradients", ylim=(0, 1.12))
    steps_axis(ax)
    ax.legend(fontsize=8, loc="lower left")
    save(fig, "4_gradient_agreement")


FIX = (("old", "14D v4", "h14v4", "#00b894", "D"), ("A", "A turned + moved", "h14v4aug", "#6a4ce2", "o"), ("B", "B lr decay, wd, dropout", "h14v4reg", "#f2a600", "s"),
       ("C", "C 2.3 x data", "h14v5", "#ec4647", "^"), ("D", "D = C + A + lr decay", "h14v5aug", "#257de0", "v"))


def fig_fixes():
    """Does removing the overfitting remove the drop? Gap per training (left) and good episodes at 80k and 200k (right)."""
    tab = load("ckpt_table")["new"]
    fig, ax = plt.subplots(1, 2, figsize=(8.6, 3.1), gridspec_kw=dict(wspace=0.28, width_ratios=(1.15, 1)))
    for i, (key, lab, f, c, mk) in enumerate(FIX):
        d = load(f)
        fine = lambda v: (v[0] + v[1] + 2 * v[2]) / 4  # noqa: E731
        ax[0].plot(ks(d["rows"]), [fine(r["loss_bins_new"]) / fine(r["loss_bins_train"]) for r in d["rows"]], lw=2, color=c, marker=mk, ms=7, mec="white", mew=1.2, label=lab)
        for s, dy, hollow in ((80, -0.14, True), (200, 0.14, False)):
            t = [r for r in tab if r["model"] == ("14D v4" if key == "old" else key) and r["steps"] == s]
            k, n = sum(r["good"] for r in t), sum(r["n"] for r in t)
            lo, hi = wilson(k, n)
            ax[1].hlines(i + dy, 100 * lo, 100 * hi, color=c, lw=1.6, alpha=0.6)
            ax[1].plot(100 * k / n, i + dy, mk, ms=8, color=c, mec=c if hollow else "white", mfc="white" if hollow else c, mew=1.4)
            ax[1].text(100 * hi + 1, i + dy, f"{100 * k / n:.0f}%  {s}k", va="center", fontsize=8, color=INK2)
    ax[0].axhline(1, color=INK2, lw=1.5, ls=(0, (4, 3)))
    ax[0].set(title="Overfitting in the fine details", ylabel="loss on new / on training episodes")
    steps_axis(ax[0])
    ax[0].legend(fontsize=8)
    ax[1].set_yticks(range(len(FIX)), [k[1] if k[0] == "old" else k[0] for k in FIX])
    ax[1].invert_yaxis()
    ax[1].set(title="Good episodes, 192 new layouts", xlabel="good episodes (%), 95% interval", xlim=(30, 80))
    ax[1].grid(axis="y", visible=False)
    save(fig, "7_fixes")


def fig_memory(D):
    fig, ax = plt.subplots(1, 3, figsize=(10.2, 2.9), gridspec_kw=dict(wspace=0.32))
    for m, q in D.items():
        line(ax[0], ks(q), [100 * r["redraw_exact_new"] for r in q], m, f"{m}, new", hollow=True)
        line(ax[0], ks(q), [100 * r["redraw_exact_train"] for r in q], m, f"{m}, training")
        line(ax[1], ks(q), [r["nn_rel_new"] for r in q], m)
        line(ax[2], ks(q), [100 * r["spread_new"] for r in q], m)
    ax[0].set(title="Exact path redrawn", ylabel="episodes redrawn within 10 cm (%)")
    ax[1].axhline(1, color=INK2, lw=1.5, ls=(0, (4, 3)))
    ax[1].set(title="Nearest training plan", ylabel="distance, generated / real new plan")
    ax[2].set(title="Variety of plans", ylabel="spread for one start and goal (cm)")
    for a in ax:
        steps_axis(a)
    ax[0].legend(fontsize=7, ncol=1)
    ax[1].legend(fontsize=8)
    save(fig, "5_memorisation")


def fig_stance(D):
    fig, ax = plt.subplots(1, 2, figsize=(7.6, 2.9), gridspec_kw=dict(wspace=0.3))
    for m, q in D.items():
        line(ax[0], ks(q), [100 * r["stance_err"] for r in q], m)
        line(ax[1], ks(q), [100 * r["plans_ok"] for r in q], m)
    ax[0].set(title="Where the robot stands at the first tap", ylabel="error of the planned place (cm)")
    ax[1].set(title="Plans without a fault", ylabel="plans that pass the checks (%)")
    for a in ax:
        steps_axis(a)
        a.set_ylim(bottom=0)
        a.legend(fontsize=8)
    save(fig, "6_plan_quality")


if __name__ == "__main__":
    fig_success()
    if load("h14v5aug"):
        fig_fixes()
    D = rows()
    if D:
        for f in (fig_gap, fig_heat, fig_grad, fig_memory, fig_stance):
            f(D)
