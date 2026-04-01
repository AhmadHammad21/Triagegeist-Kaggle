"""
Generate 560x280 px cover image for Kaggle writeup submission.
Run: conda run -n rec_system python generate_cover.py
"""
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.patheffects as pe
import numpy as np

fig, ax = plt.subplots(figsize=(5.6, 2.8), dpi=100)
fig.patch.set_facecolor("#0D1117")
ax.set_facecolor("#0D1117")
ax.set_xlim(0, 10)
ax.set_ylim(0, 5)
ax.axis("off")

# ── Background gradient bar ────────────────────────────────────────────
grad = np.linspace(0, 1, 256).reshape(1, -1)
ax.imshow(grad, extent=[0, 10, 4.6, 5.0], aspect="auto",
          cmap="RdYlGn", alpha=0.85, zorder=1)

# ── Acuity level indicator dots ────────────────────────────────────────
colors = ["#d62728","#ff7f0e","#2ca02c","#1f77b4","#9467bd"]
labels = ["L1\nImmediate","L2\nEmergent","L3\nUrgent","L4\nSemi-urgent","L5\nNon-urgent"]
for i, (c, lbl) in enumerate(zip(colors, labels)):
    x = 1.0 + i * 2.0
    circ = plt.Circle((x, 3.8), 0.28, color=c, zorder=3)
    ax.add_patch(circ)
    ax.text(x, 3.8, str(i+1), ha="center", va="center",
            color="white", fontsize=9, fontweight="bold", zorder=4)
    ax.text(x, 3.25, lbl, ha="center", va="top",
            color="#AAAAAA", fontsize=5.5, zorder=4)

# ── Arrow flow line ─────────────────────────────────────────────────────
for i in range(4):
    ax.annotate("", xy=(1.0 + (i+1)*2.0 - 0.35, 3.8),
                xytext=(1.0 + i*2.0 + 0.35, 3.8),
                arrowprops=dict(arrowstyle="->", color="#555555", lw=1.2), zorder=2)

# ── Main title ─────────────────────────────────────────────────────────
ax.text(5.0, 2.7, "Triagegeist", ha="center", va="center",
        color="white", fontsize=22, fontweight="bold",
        path_effects=[pe.withStroke(linewidth=3, foreground="#0D1117")], zorder=5)

# ── Subtitle ───────────────────────────────────────────────────────────
ax.text(5.0, 2.15, "AI-Assisted Emergency Triage Acuity Prediction",
        ha="center", va="center", color="#88AACC", fontsize=8.5, zorder=5)

# ── Metrics strip ──────────────────────────────────────────────────────
metrics = [("Accuracy", "99.17%"), ("Macro F1", "98.53%"), ("QWK", "99.59%")]
for i, (lbl, val) in enumerate(metrics):
    x = 2.0 + i * 3.0
    rect = mpatches.FancyBboxPatch((x - 1.1, 0.6), 2.2, 0.95,
                                    boxstyle="round,pad=0.1",
                                    linewidth=1.2, edgecolor="#334466",
                                    facecolor="#161D2B", zorder=4)
    ax.add_patch(rect)
    ax.text(x, 1.22, val, ha="center", va="center",
            color="#4DAAFF", fontsize=11, fontweight="bold", zorder=5)
    ax.text(x, 0.82, lbl, ha="center", va="center",
            color="#778899", fontsize=6.5, zorder=5)

# ── Bottom tag ─────────────────────────────────────────────────────────
ax.text(5.0, 0.22, "LightGBM  ·  TF-IDF  ·  5-Fold CV  ·  Equity Audit  ·  80,000 Patients",
        ha="center", va="center", color="#445566", fontsize=6, zorder=5)

plt.tight_layout(pad=0)
plt.savefig("cover_image.png", dpi=100, bbox_inches="tight",
            facecolor=fig.get_facecolor())
print("Saved: cover_image.png  (560x280 px)")
plt.show()
