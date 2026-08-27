"""
Generates the corrected Figure 8: supervised ViT-B/16 vs SWAG-pretrained
ViT-B/16 across natural shift (ImageNet-A/R) and synthetic corruption
(ImageNet-C gaussian noise, severity 5).
"""

import matplotlib.pyplot as plt
import numpy as np

conditions = ["ImageNet-A\n(natural shift)", "ImageNet-R\n(natural shift)",
              "ImageNet-C noise\n(synthetic, sev. 5)"]
supervised = [9.41, 30.08, 35.7]
swag = [35.65, 57.14, 0.51]

x = np.arange(len(conditions))
width = 0.35

fig, ax = plt.subplots(figsize=(6.4, 4.2))
bars1 = ax.bar(x - width / 2, supervised, width, label="Supervised ViT-B/16",
               color="#4C72B0")
bars2 = ax.bar(x + width / 2, swag, width, label="SWAG ViT-B/16",
               color="#DD8452")

for bars in (bars1, bars2):
    for b in bars:
        h = b.get_height()
        ax.annotate(f"{h:.1f}%", xy=(b.get_x() + b.get_width() / 2, h),
                    xytext=(0, 3), textcoords="offset points",
                    ha="center", va="bottom", fontsize=9)

ax.set_ylabel("Top-1 accuracy (%)")
ax.set_title("Supervised vs. SWAG ViT-B/16: natural shift vs. synthetic noise")
ax.set_xticks(x)
ax.set_xticklabels(conditions)
ax.set_ylim(0, 68)
ax.legend(loc="upper right", frameon=False, bbox_to_anchor=(1.0, 0.98))
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.axvline(1.5, color="gray", linewidth=0.8, linestyle=":")
ax.text(0.75, 66, "natural shift", ha="center", fontsize=8, color="gray")
ax.text(2.0, 66, "synthetic shift", ha="center", fontsize=8, color="gray")

plt.tight_layout()
plt.savefig("fig8_swag_natural_vs_synthetic.pdf", bbox_inches="tight")
print("saved fig8_swag_natural_vs_synthetic.pdf")
