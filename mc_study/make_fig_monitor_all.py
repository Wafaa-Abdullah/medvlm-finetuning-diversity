"""Monitor panel (all models); data: mc_study/monitor_all_s3407.json (from metrics/monitor__*.jsonl)."""
import json, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
MON = json.load(open("/mnt/user-data/outputs/mc_study/monitor_all_s3407.json"))
TITLES = {"paligemma3b": "PaliGemma-3B", "qwen2vl_7b": "Qwen2-VL-7B", "llama32v_11b": "Llama-3.2-V-11B",
          "llava15_7b": "LLaVA-1.5-7B", "llavanext_7b": "LLaVA-NeXT-7B"}
STY = {"sftresp": ("response-only", "#2a78d6", "o"), "sftfull": ("full-sequence", "#eb6834", "s"),
       "sftfull_noeos": ("full, no stop token", "#1baf7a", "X")}
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e6e5df"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED})
fig, axes = plt.subplots(2, 5, figsize=(10.5, 4.1), sharex=True, sharey="row")
for c, m in enumerate(TITLES):
    for r, key in enumerate(["exact_collapse_rate", "near_duplicate_rate"]):
        ax = axes[r, c]
        for st, (lab, col, mk) in STY.items():
            d = MON.get(f"{m}|{st}")
            if d:
                ax.plot(d["step"], d[key], marker=mk, ms=3.2, lw=1.4, color=col, label=lab)
        ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
        ax.set_ylim(-0.02, 0.62 if r else 0.36)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        if r == 0:
            ax.set_title(TITLES[m], fontsize=8.5, loc="left", color=INK)
        if c == 0:
            ax.set_ylabel("Exact-duplicate rate" if r == 0 else "Near-duplicate rate", color=INK)
        if r == 1:
            ax.set_xlabel("Optimizer step", color=INK)
h = [plt.Line2D([], [], color=col, marker=mk, lw=1.4, label=lab) for lab, col, mk in STY.values()]
fig.legend(handles=h, loc="lower center", ncol=3, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, -0.02))
fig.tight_layout(rect=(0, 0.06, 1, 1))
for ext in ("pdf", "png"):
    fig.savefig(f"/mnt/user-data/outputs/fig_monitor_all.{ext}", dpi=200, bbox_inches="tight")
print("ok")
