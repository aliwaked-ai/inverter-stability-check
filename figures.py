"""Draw the two figures of the note from results.csv and plane.npz.   Run: python figures.py"""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd

plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "savefig.dpi": 300})
OLD, NEW, MIX = "#C4501B", "#1F4E9E", "#7D9CCB"            # as usual, prepared, prepared on average only
STYLE = {"statistics, as usual": ("o--", OLD, "w"), "proof, as usual": ("s-", OLD, OLD), "statistics, prepared (mix)": ("^--", MIX, "w"),
         "statistics, prepared (corner)": ("o--", NEW, "w"), "proof, prepared": ("s-", NEW, NEW)}

# Figure 1: which states each check approves, on a strong and on a weak grid
p = np.load("plane.npz"); grid = lambda key: p[key].reshape(121, 191).astype(float); angle, loop = grid("angle"), grid("loop")
fig, axes = plt.subplots(2, 2, figsize=(3.5, 3.8), layout="constrained", sharex=True, sharey=True)
for row, kind, prepared in zip(axes, ("statistics", "proof"), ("prepared (corner)", "prepared (any of three)")):
    for ax, strength in zip(row, (4, 2)):
        ax.contourf(angle, loop, grid(f"{strength} safe"), [.5, 2], colors=[".86"])
        for how, colour, line in (("as usual", OLD, "--"), (prepared, NEW, "-")): ax.contour(angle, loop, grid(f"{strength} {kind}, {how}"), [.5], colors=[colour], linestyles=[line], linewidths=1.1)
        ax.set_title(f"{kind.capitalize()}, strength {strength}", fontsize=8)
    row[0].set_ylabel("Loop off by (Hz)")
for ax in axes[1]: ax.set(xlabel="Angle (degrees)", xticks=[-180, -90, 0, 90])
fig.legend([plt.Rectangle((0, 0), 1, 1, fc=".86"), plt.Line2D([], [], color=OLD, ls="--"), plt.Line2D([], [], color=NEW)], ["Safe", "Approved, as usual", "Approved, prepared"], loc="outside lower center", ncols=3, fontsize=7, columnspacing=1, handlelength=1.8)
fig.savefig("approved_states.png"); plt.close(fig)

# Figure 2: how far each guarantee holds when the grid is weaker than believed, or the control slower than usual
d = pd.read_csv("results.csv"); d["by"] = d.test.str.extract(r"(\d+)%")[0].fillna(0).astype(int)
fig, axes = plt.subplots(1, 2, figsize=(3.5, 2.8), layout="constrained", sharey=True)
for ax, case, label in zip(axes, ("than believed", "slower"), ("Grid weaker than\nbelieved by (%)", "Control slower\nthan usual by (%)")):
    x = d[d.test.str.endswith(case) | (d.test == "weaker grid")].groupby(["by", "check"]).missed.mean().unstack()
    for name, (mark, edge, face) in STYLE.items(): ax.plot(x.index, x[name], mark, color=edge, mfc=face, ms=4, lw=1, label=name.capitalize(), clip_on=False)
    ax.axhline(1, color=".4", lw=.8, ls=":"); ax.set(xlabel=label, xticks=x.index[::2])
axes[0].set(ylabel="Unsafe states that pass (%)", ylim=(0, 31)); handles, names = axes[0].get_legend_handles_labels()
fig.legend(handles, names, loc="outside lower center", ncols=2, fontsize=7, handlelength=2.2, columnspacing=1, labelspacing=.3); fig.savefig("how_far_it_holds.png"); plt.close(fig)
