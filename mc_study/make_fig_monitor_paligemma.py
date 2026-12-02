import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# values transcribed from metrics/monitor__paligemma3b__{sft,sftfull}__s3407.jsonl
steps = [0,50,100,150,200,250,300,350,400,450,500,550,600,650,700,750,789]
R = dict(  # response-only (legacy stage 'sft')
 exact=[.3333,0,.06667,0,.03333,.03333,.03333,0,.03333,0,0,0,0,0,0,0,0],
 near=[.6,.20690,.33333,.2,.2,.23333,.13333,.1,.1,.13333,.2,.06667,.13333,.16667,.13333,.13333,.13333],
 d2=[.61111,.45098,.54178,.47758,.50296,.53604,.55582,.54106,.56555,.43340,.45743,.36979,.43061,.51096,.436,.43030,.43426],
 loss=[None,2.9322,2.7920,2.9153,2.5919,2.7749,2.6481,2.6101,2.5066,2.5767,2.4750,2.3788,2.3249,2.3299,2.3829,2.4252,2.4150])
F = dict(  # full-sequence
 exact=[.3333,.05882,.03333,.03333,.03333,.03333,.03333,.03333,.03333,.03333,.06667,0,.03333,0,0,0,0],
 near=[.6,.23529,.3,.2,.3,.1,.16667,.23333,.2,.16667,.33333,0,.23333,.2,.26667,.2,.2],
 d2=[.61111,.56303,.49401,.43629,.41124,.55556,.56555,.56020,.55362,.53351,.54354,.47191,.44628,.43103,.51429,.51245,.43667],
 loss=[None,1.8227,1.1288,1.0899,.8963,1.2009,1.0322,.9712,.8949,.9515,.9298,.9517,.8665,.8436,.7920,.8734,.9202])

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "font.family": "DejaVu Sans"})
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
for ax, D, title in [(axes[0], R, "(a) Response-only masking"), (axes[1], F, "(b) Full-sequence masking")]:
    ax.plot(steps, D["exact"], "o-", ms=3, lw=1.4, color="#c0392b", label="Exact-duplicate rate")
    ax.plot(steps, D["near"],  "s-", ms=3, lw=1.4, color="#2471a3", label="Near-duplicate rate")
    ax.plot(steps, D["d2"],    "^-", ms=3, lw=1.4, color="#1e8449", label="Distinct-2")
    ax.axvspan(-15, 25, color="0.92", zorder=0)
    ax.set_title(title, fontsize=9.5, loc="left")
    ax.set_xlabel("Optimizer step"); ax.set_xlim(-15, 805); ax.set_ylim(-0.02, 0.75)
    ax.grid(axis="y", color="0.9", lw=0.6)
    ax2 = ax.twinx(); ax2.spines["top"].set_visible(False)
    ax2.plot(steps[1:], D["loss"][1:], ls="--", lw=1.0, color="0.45", label="Training loss")
    ax2.set_ylim(0, 3.2)
    if ax is axes[1]: ax2.set_ylabel("Training loss", color="0.35")
    else: ax2.tick_params(right=False, labelright=False); ax2.spines["right"].set_visible(False)
axes[0].set_ylabel("Rate on 30-image monitor set")
for a in axes:
    a.text(5, .735, "step 0 = before training", fontsize=7, color="0.35", va="top")
h1, l1 = axes[0].get_legend_handles_labels()
from matplotlib.lines import Line2D
h1.append(Line2D([], [], ls="--", color="0.45")); l1.append("Training loss (right axis)")
fig.legend(h1, l1, loc="lower center", ncol=4, frameon=False, fontsize=8, bbox_to_anchor=(0.5, -0.02))
fig.tight_layout(rect=(0, 0.08, 1, 1))
fig.savefig("fig_monitor_paligemma.pdf"); fig.savefig("fig_monitor_paligemma.png", dpi=300)
print("ok")
