"""One plan of the diffusion, explained: the path from above, the overlapping parts, the stages and the piece that is used."""
import glob, os, pickle, sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.environ["G1_4D_ROOT"])
from g1_4d.features import touch_steps
C = {0: ("walk", "#1f77be"), 1: ("dribble", "#e09600"), 2: ("kick", "#c82882")}
INK, MUTED = "#222222", "#6b6b6b"
best = None
for f in sorted(glob.glob(sys.argv[1] + ".parts/*.pkl")):
    r = pickle.load(open(f, "rb")); s = r["_arrays"]["shadow"]
    for i, p in enumerate(s["plans"]):
        x = p["full10"]; st = x[:, 7:10].argmax(1); t = touch_steps(x[:, 2:4], x[:, :2])
        if int(p["n_comp"]) == 3 and 2 in st and i == 0 and r["good"]:
            print(r["ep_id"], i, len(t), np.round(np.array(t) / 10, 1), "used", p["skip"], len(r["_arrays"]["plan10"][i]), "plans", len(s["plans"]))
            if r["ep_id"] == int(sys.argv[3]): best = (len(t), r, s, i)
_, r, s, i = best; p = s["plans"][i]; x = p["full10"]; st = x[:, 7:10].argmax(1); n = len(x)
a, b = int(p["skip"]), int(p["skip"]) + len(r["_arrays"]["plan10"][i]); ts = touch_steps(x[:, 2:4], x[:, :2])
g = s["goal"][:2]; u = (g - x[0, 2:4]) / np.linalg.norm(g - x[0, 2:4]); R = np.array([[u[1], -u[0]], [u[0], u[1]]])
P, B, G = ((v - x[0, 2:4]) @ R.T for v in (x[:, :2], x[:, 2:4], g[None]))
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "text.color": INK, "axes.edgecolor": "#cccccc"})
fig, (ax, tx) = plt.subplots(1, 2, figsize=(15, 7), gridspec_kw=dict(width_ratios=[1, 1.75])); fig.subplots_adjust(left=.03, right=.985, top=.86, bottom=.07, wspace=.06)
for j in range(n - 1):
    al = 1.0 if a <= j < b - 1 else .35
    ax.plot(P[j:j + 2, 0], P[j:j + 2, 1], color=C[st[j]][1], lw=4, alpha=al, solid_capstyle="butt")
    ax.plot(B[j:j + 2, 0], B[j:j + 2, 1], color=MUTED, lw=1.6, alpha=al, ls="-")
ax.plot(*P[0], "o", color=INK, ms=9); ax.annotate("robot starts", P[0], xytext=(-10, 6), textcoords="offset points", ha="right")
ax.plot(*B[0], "o", mfc="white", mec=INK, ms=11, mew=2); ax.annotate("ball", B[0], xytext=(12, -4), textcoords="offset points")
ax.plot(*P[b - 1], "x", color=INK, ms=11, mew=2.5); ax.annotate("stop here,\nplan again", P[b - 1], xytext=(26, 0), textcoords="offset points", ha="left", va="center")
ax.plot(*G[0], "s", mfc="none", mec=INK, ms=14, mew=2); ax.annotate("goal", G[0], xytext=(14, -4), textcoords="offset points")
ax.set_aspect("equal"); ax.margins(.18); ax.set_xticks([]); ax.set_yticks([]); ax.set_title("The plan seen from above (grey line = ball)", loc="left", fontsize=12)
[v.set_visible(False) for v in ax.spines.values()]
T = n / 10
for k in range(3):
    y = 5.2 - .62 * k; tx.barh(y, 12.8, left=8 * k, height=.46, color="#e6eaef", edgecolor="#9aa5b1"); tx.text(8 * k + 6.4, y, f"part {k + 1}: 12.8 s", ha="center", va="center")
for k in (1, 2):
    tx.axvspan(8 * k, 8 * k + 4.8, ymin=.535, ymax=.93, color="#9aa5b1", alpha=.18, lw=0); tx.text(8 * k + 2.4, 5.62, "overlap 4.8 s", ha="center", fontsize=9.5, color=MUTED)
for j in range(n):
    tx.barh(2.75, .1, left=j / 10, height=.5, color=C[st[j]][1], lw=0)
e = np.r_[0, np.flatnonzero(np.diff(st)) + 1, n]
for q0, q1 in zip(e[:-1], e[1:]):
    if q1 - q0 > 14: tx.text((q0 + q1) / 20, 2.75, C[st[q0]][0], ha="center", va="center", color="white", fontweight="bold")
for j, t in enumerate(ts):
    tx.plot([t / 10], [2.33], "^", color=INK, ms=8); tx.text(t / 10, 2.0, f"touch {j + 1}", ha="center", fontsize=9.5)
tx.barh(1.2, (b - a) / 10, left=a / 10, height=.5, color="#2f4858"); tx.text((a + b) / 20, 1.2, f"used: {(b - a) / 10:.1f} s", ha="center", va="center", color="white", fontweight="bold")
tx.barh(1.2, (n - b) / 10, left=b / 10, height=.5, color="white", edgecolor="#9aa5b1", hatch="///"); tx.text((b + n) / 20, 1.2, f"thrown away: {(n - b) / 10:.1f} s", ha="center", va="center", bbox=dict(fc="white", ec="none", pad=2))
for y, t in ((5.95, "1. Three overlapping parts are drawn at the same time and joined"), (3.3, "2. The stage at every moment, also chosen by the diffusion"), (1.65, "3. Only the piece up to just after the first touch is used")):
    tx.text(0, y, t, fontsize=12)
tx.set_xlim(-.3, T + .3); tx.set_ylim(.7, 6.3); tx.set_yticks([]); tx.set_xlabel("time in the plan (s)"); [tx.spines[v].set_visible(False) for v in ("top", "right", "left")]
fig.suptitle("What the diffusion gives in one call", x=.03, ha="left", fontsize=16, fontweight="bold")
fig.savefig(sys.argv[2], dpi=110); print("saved", r["ep_id"], i, n, a, b)
