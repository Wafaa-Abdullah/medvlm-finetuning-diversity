"""Cross-architecture summary figure (values from RESULTS_LEDGER.md, final nb 04 CSVs)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

MODELS = ["PaliGemma-3B", "Qwen2-VL-7B", "Llama-3.2-V-11B", "LLaVA-1.5-7B", "LLaVA-NeXT-7B", "Qwen3-VL-8B"]
# order per metric: zero-shot, response-only, full-sequence, full without stop token (None = not run)
DATA = {
    "Near-duplicate rate (%)": {
        "PaliGemma-3B": (17.0, 32.7, 41.0, None), "Qwen2-VL-7B": (32.0, 27.3, 30.3, None),
        "Llama-3.2-V-11B": (6.7, 20.7, 23.7, None), "LLaVA-1.5-7B": (53.7, 54.0, 53.3, 36.0),
        "LLaVA-NeXT-7B": (39.7, 47.3, None, 72.0), "Qwen3-VL-8B": (17.7, 22.7, None, None)},
    "Distinct-2": {
        "PaliGemma-3B": (.416, .258, .233, None), "Qwen2-VL-7B": (.306, .360, .328, None),
        "Llama-3.2-V-11B": (.333, .387, .372, None), "LLaVA-1.5-7B": (.208, .250, .231, .148),
        "LLaVA-NeXT-7B": (.310, .300, None, .103), "Qwen3-VL-8B": (.385, .349, None, None)},
    "Biomedical BERTScore": {
        "PaliGemma-3B": (.9074, .9249, .9242, None), "Qwen2-VL-7B": (.9282, .9278, .9280, None),
        "Llama-3.2-V-11B": (.9153, .9293, .9294, None), "LLaVA-1.5-7B": (.9194, .9248, .9236, .8957),
        "LLaVA-NeXT-7B": (.9151, .9252, None, .9050), "Qwen3-VL-8B": (.9253, .9274, None, None)},
}
REF = {"Near-duplicate rate (%)": 0.0, "Distinct-2": 0.763, "Biomedical BERTScore": None}
COND = [("Zero-shot", "#8a8a86", "o", "none"), ("SFT, response-only", "#2a78d6", "o", None),
        ("SFT, full-sequence", "#eb6834", "s", None), ("SFT, full, no stop token", "#1baf7a", "X", None)]
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e6e5df"

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": INK})
fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.3), sharey=True)
y = np.arange(len(MODELS))[::-1]
for ax, (metric, vals) in zip(axes, DATA.items()):
    for yi, m in zip(y, MODELS):
        v = vals[m]
        pts = [x for x in v if x is not None]
        ax.plot([min(pts), max(pts)], [yi, yi], color=GRID, lw=2, zorder=1, solid_capstyle="round")
        for (lab, col, mk, face), x in zip(COND, v):
            if x is None:
                continue
            ax.scatter(x, yi, s=46 if mk != "X" else 58, marker=mk, zorder=3,
                       facecolors="white" if face == "none" else col, edgecolors=col, linewidths=1.6)
    if REF[metric] is not None:
        ax.axvline(REF[metric], color=MUTED, lw=1, ls=(0, (3, 3)), zorder=0)
        ax.text(REF[metric], len(MODELS) - 0.45, " references", color=MUTED, fontsize=7, va="bottom",
                ha="left" if metric.startswith("Near") else "right")
    ax.set_title(metric, fontsize=9, color=INK, loc="left")
    ax.grid(axis="x", color=GRID, lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(-0.6, len(MODELS) - 0.1)
axes[0].set_yticks(y); axes[0].set_yticklabels(MODELS)
axes[1].set_xlim(0.08, 0.80)
handles = [plt.Line2D([], [], marker=mk, ls="", markersize=7 if mk != "X" else 8, markeredgewidth=1.6,
                      markerfacecolor="white" if face == "none" else col, markeredgecolor=col, label=lab)
           for lab, col, mk, face in COND]
fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=8, bbox_to_anchor=(0.55, -0.02))
fig.tight_layout(rect=(0, 0.08, 1, 1))
for ext in ("pdf", "png"):
    fig.savefig(f"/mnt/user-data/outputs/figs/fig_cross_arch.{ext}", dpi=200, bbox_inches="tight")
print("ok")
