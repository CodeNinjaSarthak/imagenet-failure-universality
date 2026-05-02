"""Generate two new figures for v2:
fig9: histogram of "wrongness count" — how many of the 12 models got each sample wrong (baseline)
fig10: coverage-risk curves for the contrast models on each dataset
Also: a sample-level pairwise Jaccard heatmap on baseline (companion to fig3 left).
"""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
from itertools import combinations
from pathlib import Path

mpl.rcParams.update({
    "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 10,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "savefig.bbox": "tight", "savefig.dpi": 150,
    "figure.facecolor": "white", "axes.spines.top": False, "axes.spines.right": False,
})

D = np.load("/home/claude/parsed.npz")
OUT = Path("/mnt/user-data/outputs"); OUT.mkdir(exist_ok=True, parents=True)

MODELS = ['resnet50_v1','resnet50_v2','resnet101',
          'convnext_tiny','convnext_small',
          'efficientnet_b0','efficientnet_b4',
          'vit_b_16','vit_l_16','swin_t','maxvit_t','vit_b_16_swag']
DISPLAY = {'resnet50_v1':'RN50-V1','resnet50_v2':'RN50-V2','resnet101':'RN101',
           'convnext_tiny':'CNXt-T','convnext_small':'CNXt-S',
           'efficientnet_b0':'Eff-B0','efficientnet_b4':'Eff-B4',
           'vit_b_16':'ViT-B','vit_l_16':'ViT-L','swin_t':'Swin-T',
           'maxvit_t':'MaxViT-T','vit_b_16_swag':'ViT-B SWAG'}

# ============================================================
# fig9: histogram of wrongness count
# ============================================================
C = np.stack([D[f"psc__{m}"] for m in MODELS], axis=0)
W = 1 - C  # 1 = wrong
wrongness = W.sum(axis=0)  # per-sample: number of models that got it wrong, 0..12

fig, ax = plt.subplots(figsize=(7, 3.5))
counts, bins = np.histogram(wrongness, bins=np.arange(14)-0.5)
bars = ax.bar(np.arange(13), counts, color='#888888', edgecolor='black', linewidth=0.5)
# Highlight the universal-failure bin
bars[12].set_color('#c0392b')
bars[12].set_edgecolor('black')

ax.set_xlabel("Number of models (out of 12) that misclassify the image")
ax.set_ylabel("Number of validation images")
ax.set_title("Sample-level error overlap on clean ImageNet (N = 50,000 images)")
ax.set_xticks(np.arange(13))
# Log scale optional? counts span 0 to 30k. Linear is fine, but right tail invisible. Use log.
ax.set_yscale('log')
ax.set_ylim(0.5, max(counts)*2)
# annotate key bars
ax.annotate(f"{counts[0]:,}\ncorrect\nfor all 12",
            xy=(0, counts[0]), xytext=(0, counts[0]*1.15),
            ha='center', fontsize=8, color='#2c3e50')
ax.annotate(f"{counts[12]:,} ({counts[12]/50000*100:.1f}%)\nuniversal failures",
            xy=(12, counts[12]), xytext=(12, counts[12]*3),
            ha='center', fontsize=8, color='#c0392b', fontweight='bold')
ax.annotate(f"{counts[11]+counts[12]:,} on ≥11 models",
            xy=(11, counts[11]), xytext=(10.5, counts[11]*5),
            ha='center', fontsize=7, color='#555')

plt.savefig(OUT/"fig9_wrongness_histogram.pdf")
plt.close()
print("Saved fig9_wrongness_histogram.pdf")

# ============================================================
# fig10: coverage-risk curves for contrast pairs
# ============================================================
def coverage_risk_curve(corr, conf, n_pts=200):
    order = np.argsort(-conf)
    cs = np.linspace(0.01, 1.0, n_pts)
    n = len(corr)
    risks = np.array([1.0 - corr[order][:max(1,int(n*c))].mean() for c in cs])
    return cs, risks

contrast_models = ['resnet50_v1','resnet50_v2','vit_b_16','vit_b_16_swag']
datasets = ['baseline','imagenetv2','imagenet_a','imagenet_r']
ds_titles = {'baseline':'ImageNet','imagenetv2':'ImageNet-V2',
             'imagenet_a':'ImageNet-A','imagenet_r':'ImageNet-R'}
colors = {'resnet50_v1':'#1f77b4','resnet50_v2':'#ff7f0e',
          'vit_b_16':'#d62728','vit_b_16_swag':'#000000'}
linestyles = {'resnet50_v1':'-','resnet50_v2':'-','vit_b_16':'-','vit_b_16_swag':'-'}

fig, axes = plt.subplots(1, 4, figsize=(13, 3.2), sharey=False)
for j, ds in enumerate(datasets):
    ax = axes[j]
    for m in contrast_models:
        ck, nk = f"cp_corr__{ds}__{m}", f"cp_conf__{ds}__{m}"
        if ck not in D.files: continue
        cs, rs = coverage_risk_curve(D[ck], D[nk])
        lw = 2.2 if m == 'vit_b_16_swag' else 1.5
        ax.plot(cs, rs, color=colors[m], linestyle=linestyles[m],
                linewidth=lw, label=DISPLAY[m])
    ax.set_xlabel("coverage (fraction kept)")
    if j == 0: ax.set_ylabel("risk (error rate among kept)")
    ax.set_title(ds_titles[ds])
    ax.set_xlim(0, 1.0); ax.set_ylim(0, 1.0)
    ax.grid(alpha=0.25, linestyle=':')
    if j == 0: ax.legend(loc='upper left', fontsize=7, frameon=True)
plt.suptitle("Coverage–risk curves: confidence as a selective-prediction signal", y=1.04, fontsize=10)
plt.savefig(OUT/"fig10_coverage_risk.pdf")
plt.close()
print("Saved fig10_coverage_risk.pdf")

# ============================================================
# fig11 (companion): sample-level pairwise Jaccard heatmap (baseline)
# ============================================================
n = 12
J = np.zeros((n, n))
for i in range(n):
    for j in range(n):
        ei, ej = W[i].astype(bool), W[j].astype(bool)
        J[i,j] = (ei & ej).sum() / max(1,(ei | ej).sum())

fig, ax = plt.subplots(figsize=(5.5, 5))
im = ax.imshow(J, cmap='magma', vmin=J[~np.eye(n,dtype=bool)].min(), vmax=1.0)
ax.set_xticks(range(n)); ax.set_yticks(range(n))
ax.set_xticklabels([DISPLAY[m] for m in MODELS], rotation=60, ha='right', fontsize=7)
ax.set_yticklabels([DISPLAY[m] for m in MODELS], fontsize=7)
ax.set_title("Sample-level error-set Jaccard\n(clean ImageNet, N=50,000)", fontsize=10)
# annotate values
for i in range(n):
    for j in range(n):
        v = J[i,j]
        col = 'white' if v < 0.7 else 'black'
        ax.text(j, i, f"{v:.2f}", ha='center', va='center', color=col, fontsize=6)
plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label='Jaccard')
plt.savefig(OUT/"fig11_sample_jaccard.pdf")
plt.close()
print("Saved fig11_sample_jaccard.pdf")

# ============================================================
# Summary stats text file for the writeup
# ============================================================
stats = {
    "samples_universal_wrong": int(counts[12]),
    "frac_samples_universal_wrong": float(counts[12])/50000,
    "samples_universal_correct": int(counts[0]),
    "frac_samples_universal_correct": float(counts[0])/50000,
    "min_pairwise_jaccard_baseline": float(J[~np.eye(n,dtype=bool)].min()),
    "max_pairwise_jaccard_baseline": float(J[~np.eye(n,dtype=bool)].max()),
    "wrongness_distribution": {int(k):int(v) for k,v in zip(range(13), counts)},
}
import json
with open("/home/claude/v2_extra_stats.json","w") as f:
    json.dump(stats, f, indent=2)
print("\nKey distributional stats:")
for k,v in stats.items():
    if k != "wrongness_distribution":
        print(f"  {k}: {v}")
print("  wrongness distribution (k models wrong -> count):")
for k,v in stats["wrongness_distribution"].items():
    print(f"    {k:2d}: {v:>6,d}")
