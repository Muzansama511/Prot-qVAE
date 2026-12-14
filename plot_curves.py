"""
Plot training and validation curves for one run from runs/<name>/log.jsonl.

Run:  python plot_curves.py full_K768        -> writes runs/full_K768/curves.png
Three panels (one y-axis each): local error, FAPE, held-out all-atom RMSD. Vertical lines mark the
end of the soft phase and each learning-rate halving. Training values are the running averages
logged during training (sampled codes); validation values use hard codes.

Index:
  main   read the log, draw the figure, save the PNG
"""
import json, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
BLUE, ORANGE, INK, MUTED = "#257de0", "#f47230", "#191919", "#666666"


def main():
    """Read runs/<name>/log.jsonl (name = argv[1]) and write runs/<name>/curves.png."""
    name = sys.argv[1]
    rows = [json.loads(l) for l in open(os.path.join(HERE, "runs", name, "log.jsonl"))]
    x = [r["step"] / 1000 for r in rows]
    soft_end = min([r["step"] for r in rows if r["mode"] == "st"], default=0) / 1000
    halvings = [rows[i - 1]["step"] / 1000 for i in range(1, len(rows)) if rows[i]["lr"] < rows[i - 1]["lr"] * 0.75]
    panels = [("Local error (Å)", "local_A", "train_local"), ("FAPE (Å, capped at 10)", "fape", "train_fape"),
              ("All-atom RMSD, validation (Å)", "rmsd_all", None)]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), facecolor="white")
    for ax, (title, vk, tk) in zip(axes, panels):
        if tk:
            ax.plot(x, [r[tk] for r in rows], color=ORANGE, lw=2, label="Training (running average)")
        ax.plot(x, [r[vk] for r in rows], color=BLUE, lw=2, label="Validation (99 held-out proteins)")
        ax.axvline(soft_end, color=MUTED, lw=1, ls=":")
        for h in halvings:
            ax.axvline(h, color=MUTED, lw=1, ls="--")
        top = ax.get_ylim()[1]
        ax.text(soft_end, top, " hard codes by here", color=MUTED, fontsize=8, va="top")
        for h in halvings:
            ax.text(h, top, " rate halved", color=MUTED, fontsize=8, va="top", rotation=90)
        ax.set_title(title, color=INK, fontsize=11, loc="left")
        ax.set_xlabel("Training step (thousands)", color=MUTED, fontsize=9)
        ax.grid(axis="y", color="#e6e6e6", lw=0.8); ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color("#cccccc")
        ax.tick_params(colors=MUTED, labelsize=9)
        if tk:
            ax.legend(frameon=False, fontsize=9, loc="lower left", labelcolor=INK)
    fig.suptitle(f"{name}: training and validation curves", color=INK, fontsize=13, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out = os.path.join(HERE, "runs", name, "curves.png")
    fig.savefig(out, dpi=140)
    print(out)


if __name__ == "__main__":
    main()
