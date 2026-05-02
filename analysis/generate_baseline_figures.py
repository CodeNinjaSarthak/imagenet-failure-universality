#!/usr/bin/env python
"""
make_figures.py — produces every figure for the report
=========================================================
Run this from the Robust_analysis/ directory (the parent of baseline/, imagenetv2/,
imagenet_a/, imagenet_r/). It writes PDFs to ./figures/.

Dependencies: numpy, pandas, matplotlib. No seaborn (intentional — keeps the figure
style minimal and reproducible).

Each figure is its own function. To regenerate just one, comment out the others at the
bottom or run the function directly.
"""
import glob
import json
import os

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

# ----------------------------------------------------------------------------
# Style — clean, monochrome-friendly, paper-ready
# ----------------------------------------------------------------------------
mpl.rcParams.update({
    'font.family': 'serif',
    'font.size': 9,
    'axes.linewidth': 0.6,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'xtick.major.size': 3,
    'ytick.major.size': 3,
    'xtick.major.width': 0.6,
    'ytick.major.width': 0.6,
    'legend.frameon': False,
    'figure.dpi': 110,
    'savefig.dpi': 200,
    'savefig.bbox': 'tight',
})

# ----------------------------------------------------------------------------
# Configuration — paths and model registry
# ----------------------------------------------------------------------------
ROOT = '.'                              # run from Robust_analysis/
OUT  = 'figures'
os.makedirs(OUT, exist_ok=True)

MODEL_DIRS = {
    # canonical_model_name -> {dataset: (subdir, file_prefix)}
    'resnet50_v1':     {'baseline': ('resnet50_v1', 'imagenet'),
                        'imagenetv2': ('resnet50', 'v2'),
                        'imagenet_a': ('resnet50', 'a'),
                        'imagenet_r': ('resnet50', 'r')},
    'resnet50_v2':     {'baseline': ('resnet50_v2', 'imagenet'),
                        'imagenetv2': ('resnet50_v2', 'v2'),
                        'imagenet_a': ('resnet50_v2', 'a'),
                        'imagenet_r': ('resnet50_v2', 'r')},
    'resnet101':       {'baseline': ('resnet101', 'imagenet'),
                        'imagenetv2': ('resnet101', 'v2'),
                        'imagenet_a': ('resnet101', 'a'),
                        'imagenet_r': ('resnet101', 'r')},
    'convnext_tiny':   {ds: ('convnext_tiny', p) for ds,p in
                        zip(['baseline','imagenetv2','imagenet_a','imagenet_r'],
                            ['imagenet','v2','a','r'])},
    'convnext_small':  {ds: ('convnext_small', p) for ds,p in
                        zip(['baseline','imagenetv2','imagenet_a','imagenet_r'],
                            ['imagenet','v2','a','r'])},
    'efficientnet_b0': {ds: ('efficientnet_b0', p) for ds,p in
                        zip(['baseline','imagenetv2','imagenet_a','imagenet_r'],
                            ['imagenet','v2','a','r'])},
    'efficientnet_b4': {ds: ('efficientnet_b4', p) for ds,p in
                        zip(['baseline','imagenetv2','imagenet_a','imagenet_r'],
                            ['imagenet','v2','a','r'])},
    'vit_b_16':        {ds: ('vit_b_16', p) for ds,p in
                        zip(['baseline','imagenetv2','imagenet_a','imagenet_r'],
                            ['imagenet','v2','a','r'])},
    'vit_l_16':        {ds: ('vit_l_16', p) for ds,p in
                        zip(['baseline','imagenetv2','imagenet_a','imagenet_r'],
                            ['imagenet','v2','a','r'])},
    'swin_t':          {ds: ('swin_t', p) for ds,p in
                        zip(['baseline','imagenetv2','imagenet_a','imagenet_r'],
                            ['imagenet','v2','a','r'])},
    'maxvit_t':        {ds: ('maxvit_t', p) for ds,p in
                        zip(['baseline','imagenetv2','imagenet_a','imagenet_r'],
                            ['imagenet','v2','a','r'])},
    'vit_b_16_swag':   {ds: ('vit_b_16_swag', p) for ds,p in
                        zip(['baseline','imagenetv2','imagenet_a','imagenet_r'],
                            ['imagenet','v2','a','r'])},
}

DATASETS = ['baseline', 'imagenetv2', 'imagenet_a', 'imagenet_r']
DATASET_LABELS = {'baseline': 'ImageNet', 'imagenetv2': 'ImageNet-V2',
                  'imagenet_a': 'ImageNet-A', 'imagenet_r': 'ImageNet-R'}

# Order models in tables/figures by family
MODEL_ORDER = ['resnet50_v1','resnet50_v2','resnet101',
               'convnext_tiny','convnext_small',
               'efficientnet_b0','efficientnet_b4',
               'vit_b_16','vit_l_16','swin_t','maxvit_t','vit_b_16_swag']

MODEL_LABELS = {
    'resnet50_v1':'RN50-V1','resnet50_v2':'RN50-V2','resnet101':'RN101',
    'convnext_tiny':'CNXt-T','convnext_small':'CNXt-S',
    'efficientnet_b0':'Eff-B0','efficientnet_b4':'Eff-B4',
    'vit_b_16':'ViT-B','vit_l_16':'ViT-L','swin_t':'Swin-T','maxvit_t':'MaxViT-T',
    'vit_b_16_swag':'ViT-B SWAG',
}

# Family colours
FAMILY_COLOR = {
    'resnet50_v1':'#444444','resnet50_v2':'#666666','resnet101':'#888888',
    'convnext_tiny':'#1f77b4','convnext_small':'#2c93cf',
    'efficientnet_b0':'#9467bd','efficientnet_b4':'#b794d4',
    'vit_b_16':'#d62728','vit_l_16':'#e85b5c','swin_t':'#2ca02c',
    'maxvit_t':'#ff7f0e','vit_b_16_swag':'#000000',
}

# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
def load_summary(model, ds):
    sub, prefix = MODEL_DIRS[model][ds]
    pattern = os.path.join(ROOT, ds, sub, f'{prefix}_summary_*.csv')
    files = glob.glob(pattern)
    if not files: return None
    return pd.read_csv(files[0]).iloc[0].to_dict()

def load_per_class_acc(model, ds):
    sub, prefix = MODEL_DIRS[model][ds]
    pattern = os.path.join(ROOT, ds, sub, f'{prefix}_per_class_accuracy_vector_*.npy')
    files = glob.glob(pattern)
    if not files: return None
    return np.load(files[0]).astype(float)

def load_calibration_bins(model, ds):
    sub, prefix = MODEL_DIRS[model][ds]
    pattern = os.path.join(ROOT, ds, sub, f'{prefix}_calibration_bins_*.csv')
    files = glob.glob(pattern)
    if not files: return None
    return pd.read_csv(files[0])

def load_bottom_classes(model, ds, pct=5):
    sub, prefix = MODEL_DIRS[model][ds]
    tag = f'bottom{pct}pct'
    pattern = os.path.join(ROOT, ds, sub, f'{prefix}_{tag}_classes_*.npy')
    files = glob.glob(pattern)
    if not files: return None
    return np.load(files[0])

def all_summaries():
    """Returns DataFrame: rows = (model, dataset)."""
    rows = []
    for m in MODEL_ORDER:
        for ds in DATASETS:
            s = load_summary(m, ds)
            if s is None: continue
            s['model'] = m; s['dataset'] = ds
            rows.append(s)
    return pd.DataFrame(rows)


# ============================================================================
# FIGURE 1: Accuracy retention bar chart
# ============================================================================
def fig_accuracy_retention():
    df = all_summaries()
    base = df[df.dataset=='baseline'].set_index('model')['top1_accuracy']
    fig, ax = plt.subplots(figsize=(8, 3.6))
    width = 0.22
    x = np.arange(len(MODEL_ORDER))
    for i, ds in enumerate(['imagenetv2','imagenet_r','imagenet_a']):
        sub = df[df.dataset==ds].set_index('model')['top1_accuracy']
        retention = sub.reindex(MODEL_ORDER) / base.reindex(MODEL_ORDER) * 100
        ax.bar(x + (i-1)*width, retention, width, label=DATASET_LABELS[ds],
               color={'imagenetv2':'#888','imagenet_r':'#bb6633','imagenet_a':'#cc3333'}[ds])
    ax.set_xticks(x)
    ax.set_xticklabels([MODEL_LABELS[m] for m in MODEL_ORDER], rotation=35, ha='right')
    ax.set_ylabel('accuracy retention vs. clean ImageNet (%)')
    ax.set_ylim(0, 100)
    ax.axhline(100, color='black', lw=0.4, ls='--')
    ax.legend(loc='upper left', ncol=3)
    fig.savefig(f'{OUT}/fig1_accuracy_retention.pdf')
    plt.close(fig)
    print('wrote fig1_accuracy_retention.pdf')


# ============================================================================
# FIGURE 2: Per-class accuracy CDF — clean ImageNet, all 12 models
# ============================================================================
def fig_perclass_cdf_clean():
    fig, ax = plt.subplots(figsize=(5.5, 3.5))
    for m in MODEL_ORDER:
        v = load_per_class_acc(m, 'baseline')
        if v is None: continue
        s = np.sort(v)
        ax.plot(s, np.linspace(0,1,len(s)), color=FAMILY_COLOR[m],
                lw=1.0, label=MODEL_LABELS[m],
                alpha=0.9 if m=='vit_b_16_swag' else 0.7)
    ax.set_xlabel('per-class accuracy on clean ImageNet')
    ax.set_ylabel('cumulative fraction of classes')
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.0)
    ax.legend(loc='upper left', fontsize=7, ncol=2)
    fig.savefig(f'{OUT}/fig2_perclass_cdf_clean.pdf')
    plt.close(fig)
    print('wrote fig2_perclass_cdf_clean.pdf')


# ============================================================================
# FIGURE 3: Bottom-class persistence — heatmap of pairwise overlap
# (no suptitle — caption in LaTeX handles the title)
# ============================================================================
def fig_pairwise_overlap_per_dataset():
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.5))
    for j, ds in enumerate(DATASETS):
        n = len(MODEL_ORDER)
        M = np.full((n,n), np.nan)
        sets = []
        for m in MODEL_ORDER:
            b = load_bottom_classes(m, ds, pct=5)
            sets.append(set(b.tolist()) if b is not None else None)
        for a in range(n):
            for b in range(n):
                if sets[a] is None or sets[b] is None: continue
                if a==b:
                    M[a,b] = len(sets[a])
                else:
                    M[a,b] = len(sets[a] & sets[b])
        im = axes[j].imshow(M, cmap='magma', vmin=0)
        axes[j].set_title(DATASET_LABELS[ds])
        axes[j].set_xticks(range(n))
        axes[j].set_yticks(range(n))
        axes[j].set_xticklabels([MODEL_LABELS[m] for m in MODEL_ORDER], rotation=90, fontsize=6)
        axes[j].set_yticklabels([MODEL_LABELS[m] for m in MODEL_ORDER], fontsize=6)
        plt.colorbar(im, ax=axes[j], shrink=0.7, label='intersection size')
    fig.savefig(f'{OUT}/fig3_pairwise_overlap.pdf')
    plt.close(fig)
    print('wrote fig3_pairwise_overlap.pdf')


# ============================================================================
# FIGURE 4: AUROC degradation under shift
# ============================================================================
def fig_auroc_degradation():
    rows = []
    for m in MODEL_ORDER:
        for ds in DATASETS:
            sub, prefix = MODEL_DIRS[m][ds]
            d = os.path.join(ROOT, ds, sub)
            confp = glob.glob(os.path.join(d, f'{prefix}_per_sample_confidences_*.npy'))
            corrp = glob.glob(os.path.join(d, f'{prefix}_per_sample_correctness_*.npy'))
            if not confp or not corrp: continue
            conf = np.load(confp[0]).astype(float); corr = np.load(corrp[0]).astype(bool)
            order = np.argsort(-conf); c = corr[order]
            npos, nneg = int(c.sum()), len(c)-int(c.sum())
            if npos==0 or nneg==0:
                rows.append({'model':m,'dataset':ds,'auroc':np.nan}); continue
            tps = np.cumsum(c.astype(float)); fps = np.cumsum((~c).astype(float))
            tpr, fpr = tps/npos, fps/nneg
            dfpr = np.diff(np.concatenate([[0.0], fpr]))
            ymid = (np.concatenate([[0.0], tpr[:-1]]) + tpr) / 2
            auroc = float(np.sum(dfpr*ymid))
            rows.append({'model':m, 'dataset':ds, 'auroc':auroc})
    df = pd.DataFrame(rows)
    piv = df.pivot(index='model', columns='dataset', values='auroc')
    piv = piv.reindex(MODEL_ORDER)[DATASETS]

    fig, ax = plt.subplots(figsize=(7, 3.5))
    for m in MODEL_ORDER:
        ys = piv.loc[m].values
        ax.plot(range(len(DATASETS)), ys, marker='o', ms=5,
                color=FAMILY_COLOR[m], lw=1.2,
                label=MODEL_LABELS[m],
                alpha=1.0 if m=='vit_b_16_swag' else 0.7)
    ax.axhline(0.5, color='black', lw=0.4, ls='--', label='chance')
    ax.set_xticks(range(len(DATASETS)))
    ax.set_xticklabels([DATASET_LABELS[d] for d in DATASETS])
    ax.set_ylabel(r'AUROC(confidence $\to$ correctness)')
    ax.set_ylim(0.45, 0.92)
    ax.legend(fontsize=6.5, loc='lower left', ncol=2)
    fig.savefig(f'{OUT}/fig4_auroc_under_shift.pdf')
    plt.close(fig)
    print('wrote fig4_auroc_under_shift.pdf')


# ============================================================================
# FIGURE 5: Calibration curves — V1 vs V2 ResNet50 across datasets
# (no suptitle — caption in LaTeX handles the title)
# ============================================================================
def fig_calibration_v1_v2():
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.2), sharey=True)
    for j, ds in enumerate(DATASETS):
        ax = axes[j]
        for m, color, label in [('resnet50_v1','#1f77b4','RN50-V1'),
                                  ('resnet50_v2','#d62728','RN50-V2')]:
            cb = load_calibration_bins(m, ds)
            if cb is None: continue
            cb = cb[cb['count']>30]
            ax.plot(cb['avg_conf'], cb['avg_acc'], 'o-', color=color, ms=4, lw=1.0, label=label)
        ax.plot([0,1],[0,1], '--', color='black', lw=0.4)
        ax.set_xlim(0,1); ax.set_ylim(0,1)
        ax.set_title(DATASET_LABELS[ds])
        ax.set_xlabel('confidence')
        if j==0:
            ax.set_ylabel('accuracy in bin')
            ax.legend(loc='upper left')
    fig.savefig(f'{OUT}/fig5_calibration_v1_v2.pdf')
    plt.close(fig)
    print('wrote fig5_calibration_v1_v2.pdf')


# ============================================================================
# FIGURE 6: ECE summary across datasets
# ============================================================================
def fig_ece_summary():
    df = all_summaries()
    piv = df.pivot(index='model', columns='dataset', values='ece_15bin')
    piv = piv.reindex(MODEL_ORDER)[DATASETS]
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    width = 0.2
    x = np.arange(len(MODEL_ORDER))
    colors = {'baseline':'#222','imagenetv2':'#888','imagenet_r':'#bb6633','imagenet_a':'#cc3333'}
    for i, ds in enumerate(DATASETS):
        ax.bar(x + (i-1.5)*width, piv[ds].values, width,
               label=DATASET_LABELS[ds], color=colors[ds])
    ax.set_xticks(x)
    ax.set_xticklabels([MODEL_LABELS[m] for m in MODEL_ORDER], rotation=35, ha='right')
    ax.set_ylabel('ECE (15-bin, max-softmax)')
    ax.legend(loc='upper left', ncol=2)
    fig.savefig(f'{OUT}/fig6_ece_summary.pdf')
    plt.close(fig)
    print('wrote fig6_ece_summary.pdf')


# ============================================================================
# FIGURE 7: Per-class CDFs across datasets for two contrasting models
# ============================================================================
def fig_perclass_cdf_two_models():
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
    for ax, m in zip(axes, ['vit_b_16','vit_b_16_swag']):
        for ds in DATASETS:
            v = load_per_class_acc(m, ds)
            if v is None: continue
            s = np.sort(v)
            ax.plot(s, np.linspace(0,1,len(s)),
                    label=DATASET_LABELS[ds], lw=1.4)
        ax.set_title(MODEL_LABELS[m])
        ax.set_xlabel('per-class accuracy')
        ax.set_xlim(0,1.0)
        if m=='vit_b_16': ax.set_ylabel('cumulative fraction of classes')
        ax.legend(loc='lower right', fontsize=7)
    fig.savefig(f'{OUT}/fig7_swag_vs_vit.pdf')
    plt.close(fig)
    print('wrote fig7_swag_vs_vit.pdf')


# ============================================================================
# FIGURE 8: Gini coefficient across shift severity
# ============================================================================
def fig_gini_under_shift():
    df = all_summaries()
    piv = df.pivot(index='model', columns='dataset', values='gini_coefficient')
    piv = piv.reindex(MODEL_ORDER)[DATASETS]
    fig, ax = plt.subplots(figsize=(7, 3.4))
    for m in MODEL_ORDER:
        ax.plot(range(len(DATASETS)), piv.loc[m].values, 'o-',
                color=FAMILY_COLOR[m], ms=5, lw=1.2,
                label=MODEL_LABELS[m],
                alpha=1.0 if m=='vit_b_16_swag' else 0.7)
    ax.set_xticks(range(len(DATASETS)))
    ax.set_xticklabels([DATASET_LABELS[d] for d in DATASETS])
    ax.set_ylabel('per-class accuracy Gini coefficient')
    ax.set_ylim(0, 0.85)
    # Annotate the V1 floor case
    ax.annotate('RN50-V1 = 0\n(degenerate floor:\nall classes 0% acc)',
                xy=(2, 0.0), xytext=(2.3, 0.15),
                fontsize=6, ha='left',
                arrowprops=dict(arrowstyle='->', lw=0.5, color='gray'))
    ax.legend(fontsize=6.5, loc='upper left', ncol=2)
    fig.savefig(f'{OUT}/fig8_gini_under_shift.pdf')
    plt.close(fig)
    print('wrote fig8_gini_under_shift.pdf')


# ============================================================================
# Driver
# ============================================================================
if __name__ == '__main__':
    fig_accuracy_retention()
    fig_perclass_cdf_clean()
    fig_pairwise_overlap_per_dataset()
    fig_auroc_degradation()
    fig_calibration_v1_v2()
    fig_ece_summary()
    fig_perclass_cdf_two_models()
    fig_gini_under_shift()
    print(f'\nAll figures written to ./{OUT}/')