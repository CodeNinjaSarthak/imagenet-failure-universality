"""Integrate all ImageNet-C extraction outputs and compute v2 numbers."""
import json
import re
import numpy as np
import pandas as pd
from pathlib import Path

UP = Path("/mnt/user-data/uploads")

# =========================================================================
# Tier 1 — summary CSVs from BOTH drives + the noise survival file
# =========================================================================
def parse_tier1_concat(path):
    """Returns dict[(category, model, kind)] -> DataFrame."""
    out = {}
    text = open(path).read()
    blocks = re.split(r'^### FILE: ', text, flags=re.MULTILINE)
    for blk in blocks[1:]:
        first_nl = blk.find("\n")
        if first_nl < 0: continue
        rel = blk[:first_nl].strip()
        body = blk[first_nl+1:].strip()
        # rel: "blur/resnet50/c_summary_resnet50_blur.csv"
        parts = rel.split("/")
        if len(parts) < 3: continue
        cat, model, fname = parts[0], parts[1], parts[2]
        # Identify kind
        if   fname.startswith("c_summary_"):                   kind = "summary"
        elif fname.startswith("c_all_slices_"):                kind = "all_slices"
        elif fname.startswith("c_CE_"):                        kind = "CE"
        elif fname.startswith("c_per_corruption_aggregated_"): kind = "per_corr_agg"
        else: continue
        try:
            df = pd.read_csv(pd.io.common.StringIO(body))
            out[(cat, model, kind)] = df
        except Exception as e:
            pass
    return out

t1 = {}
for fname in ["c_slim_tier1_summaries.txt", "c_slim_tier1_summaries_drive2.txt", "c_slim_noise_survival_drive2.txt"]:
    fp = UP / fname
    if fp.exists():
        d = parse_tier1_concat(fp)
        t1.update(d)
        print(f"  {fname}: {len(d)} CSV blocks parsed")

# Build a single (category, model) -> summary dict
all_summaries = {}
for (cat, model, kind), df in t1.items():
    if kind != "summary": continue
    if df.shape[0] != 1: continue
    all_summaries[(cat, model)] = df.iloc[0].to_dict()

print(f"\nTotal model summaries available: {len(all_summaries)}")
cats = sorted(set(c for c,m in all_summaries.keys()))
mods = sorted(set(m for c,m in all_summaries.keys()))
print(f"Categories: {cats}")
print(f"Models: {mods}")

# =========================================================================
# Build mCE leaderboard
# =========================================================================
print("\n" + "="*70)
print("mCE LEADERBOARD — ImageNet-C")
print("="*70)
leaderboard = []
for (cat, model), s in all_summaries.items():
    leaderboard.append({
        "category": cat, "model": model,
        "mCE": float(s.get("mCE", float("nan"))),
        "mean_top1_acc": float(s.get("mean_top1_acc", float("nan"))),
        "mean_ece": float(s.get("mean_ece", float("nan"))),
        "mean_gini": float(s.get("mean_gini_coefficient", float("nan"))),
        "mean_bot10": float(s.get("mean_bottom_10pct_acc", float("nan"))),
        "n_corr_evaluated": int(s.get("corruptions_evaluated", 0)),
    })
lb = pd.DataFrame(leaderboard)
print("\nPer model × category:")
piv = lb.pivot_table(index="model", columns="category", values="mCE", aggfunc="first")
print(piv.round(4).to_string())

print("\nMean top-1 accuracy on C (per model × category):")
piv2 = lb.pivot_table(index="model", columns="category", values="mean_top1_acc", aggfunc="first")
print((piv2*100).round(2).to_string())

print("\nMean ECE on C (per model × category):")
piv3 = lb.pivot_table(index="model", columns="category", values="mean_ece", aggfunc="first")
print(piv3.round(4).to_string())

# =========================================================================
# Tier 3 — wrongness histograms — UNIVERSALITY VS SEVERITY
# =========================================================================
print("\n" + "="*70)
print("UNIVERSAL FAILURE FRACTION VS CORRUPTION SEVERITY")
print("="*70)
t3_blocks = []
for fname in ["c_slim_tier3_wrongness.json", "c_slim_tier3_wrongness_drive2.json"]:
    fp = UP / fname
    if fp.exists():
        t3_blocks.extend(json.load(open(fp)))
print(f"Total (cat, corr, sev) tuples: {len(t3_blocks)}")

# Build a flat table
rows = []
for b in t3_blocks:
    rows.append({
        "category": b["category"],
        "corruption": b["corruption"],
        "severity": b["severity"],
        "n_models": b["n_models"],
        "n_samples": b["n_samples"],
        "frac_universal_wrong": b["n_universal_wrong"] / b["n_samples"],
        "frac_universal_correct": b["n_universal_correct"] / b["n_samples"],
    })
t3 = pd.DataFrame(rows)
print("\nUniversal-wrong fraction (%) by (corruption, severity):")
piv = t3.pivot_table(index=["category","corruption"], columns="severity", values="frac_universal_wrong")
print((piv*100).round(2).to_string())

print("\nUniversal-correct fraction (%) by (corruption, severity):")
piv2 = t3.pivot_table(index=["category","corruption"], columns="severity", values="frac_universal_correct")
print((piv2*100).round(2).to_string())

# Headline summary across severities (mean across corruptions, weighted to robust models only)
# Filter: only use slices where n_models >= 7 (robust enough to claim universality)
strong = t3[t3["n_models"] >= 7]
print(f"\nUsing strong slices (n_models >= 7): {len(strong)} slices")
print("\nHeadline: mean universal-wrong fraction by severity (across all corruption types with >=7 models):")
for sev in [1, 3, 5]:
    sub = strong[strong["severity"] == sev]
    if len(sub):
        print(f"  severity {sev}: mean {sub['frac_universal_wrong'].mean()*100:.2f}%   "
              f"(min {sub['frac_universal_wrong'].min()*100:.2f}%, "
              f"max {sub['frac_universal_wrong'].max()*100:.2f}%, "
              f"n={len(sub)} corruptions)")

# Compare to baseline universal-failure on clean ImageNet (12 models): 7.10%
print(f"\nComparison: clean ImageNet baseline (12 models): 7.10%")

# =========================================================================
# Tier 2 — per-class accuracy → universality at class level on C
# =========================================================================
def parse_tier2(path):
    """Returns dict[(category, model, corruption, severity)] -> 1000-dim array."""
    out = {}
    cur_meta = None
    with open(path) as f:
        for line in f:
            line = line.rstrip()
            if line.startswith("### FILE:"):
                # rel like: "blur/convnext_small/defocus_blur/c_per_class_accuracy_vector_convnext_small_defocus_blur_s1.npy"
                rel = line.split("### FILE:")[1].strip()
                parts = rel.split("/")
                if len(parts) >= 4:
                    cat, model, corr, fname = parts[0], parts[1], parts[2], parts[3]
                    sev_match = re.search(r"_s(\d)\.npy", fname)
                    if sev_match:
                        sev = int(sev_match.group(1))
                        cur_meta = (cat, model, corr, sev)
                    else:
                        cur_meta = None
            elif line.startswith("### SHAPE"):
                continue
            elif line and cur_meta is not None and not line.startswith("###"):
                arr = np.fromstring(line, sep=",", dtype=np.float32)
                if len(arr) == 1000:
                    out[cur_meta] = arr
                cur_meta = None
    return out

t2 = {}
for fname in ["c_slim_tier2_per_class_acc.txt", "c_slim_tier2_per_class_acc_drive2.txt"]:
    fp = UP / fname
    if fp.exists():
        d = parse_tier2(fp)
        t2.update(d)
        print(f"  {fname}: {len(d)} per-class vectors parsed")

print(f"\nTotal per-class slices: {len(t2)}")
# Compute class-level universal-bottom-50 per (category, corruption, severity)
print("\nClass-level universal-bottom-50 count vs severity (across models with data):")
seen = set((c, co, s) for (c, m, co, s) in t2.keys())
class_universality = []
for cat, corr, sev in sorted(seen):
    models_here = [m for (c, m, co, s) in t2.keys() if c == cat and co == corr and s == sev]
    if len(models_here) < 5: continue
    bot50 = [set(np.argsort(t2[(cat, m, corr, sev)])[:50].tolist()) for m in models_here]
    universal = len(set.intersection(*bot50))
    union = len(set.union(*bot50))
    pairwise = []
    for i in range(len(bot50)):
        for j in range(i+1, len(bot50)):
            pairwise.append(len(bot50[i] & bot50[j]))
    class_universality.append({
        "category": cat, "corruption": corr, "severity": sev,
        "n_models": len(models_here),
        "universal_bottom50": universal,
        "union_bottom50": union,
        "mean_pairwise_overlap": np.mean(pairwise) if pairwise else 0,
    })
cu = pd.DataFrame(class_universality)
piv = cu.pivot_table(index=["category","corruption"], columns="severity", values="universal_bottom50")
print(piv.to_string())

print("\nClass-level universal-bottom-50 by severity (averaged across corruptions, n_models>=7):")
strong_cu = cu[cu["n_models"] >= 7]
for sev in [1, 3, 5]:
    sub = strong_cu[strong_cu["severity"] == sev]
    if len(sub):
        print(f"  severity {sev}: mean {sub['universal_bottom50'].mean():.2f} universal classes"
              f" (range {sub['universal_bottom50'].min()}-{sub['universal_bottom50'].max()}, n={len(sub)})")

# Compare to baseline: 23 universal classes on clean
print(f"\nBaseline (clean, 12 models): 23 universal-bottom-50 classes")

# =========================================================================
# Tier 4 — selective prediction on C
# =========================================================================
t4 = []
for fname in ["c_slim_tier4_risk_coverage.json", "c_slim_tier4_risk_coverage_drive2.json"]:
    fp = UP / fname
    if fp.exists():
        t4.extend(json.load(open(fp)))
print(f"\nTier 4 entries: {len(t4)}")
t4df = pd.DataFrame(t4)

# AURC by model, averaged across corruptions at each severity
print("\nAURC on ImageNet-C by model × severity (lower = better):")
contrast = ['resnet50', 'resnet50_v2', 'vit_b_16', 'vit_b_16_swag']
for m in contrast:
    sub = t4df[t4df["model"] == m]
    if len(sub) == 0:
        print(f"  {m}: no data")
        continue
    line = f"  {m:18s}: "
    for sev in [1, 3, 5]:
        ss = sub[sub["severity"] == sev]
        if len(ss):
            line += f"s{sev}={ss['aurc'].mean():.4f} (n={len(ss)})  "
    print(line)

print("\nRisk @ 25% coverage on C by model × severity (%):")
for m in contrast:
    sub = t4df[t4df["model"] == m]
    if len(sub) == 0: continue
    line = f"  {m:18s}: "
    for sev in [1, 3, 5]:
        ss = sub[sub["severity"] == sev]
        if len(ss):
            line += f"s{sev}={ss['r025'].mean()*100:.2f}%  "
    print(line)

# Save everything
np.savez_compressed("/home/claude/c_integrated.npz",
    **{f"pca__{c}__{m}__{co}__s{s}": arr for (c,m,co,s), arr in t2.items()})
lb.to_csv("/home/claude/c_leaderboard.csv", index=False)
t3.to_csv("/home/claude/c_wrongness.csv", index=False)
cu.to_csv("/home/claude/c_class_universality.csv", index=False)
t4df.to_csv("/home/claude/c_selective_prediction.csv", index=False)
print("\nSaved: c_integrated.npz, c_leaderboard.csv, c_wrongness.csv, c_class_universality.csv, c_selective_prediction.csv")
