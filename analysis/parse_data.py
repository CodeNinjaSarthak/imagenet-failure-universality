"""Parse the three uploaded text bundles into numpy arrays."""
import numpy as np
import re
from pathlib import Path

UP = Path("/mnt/user-data/uploads")

def parse_per_class_accuracy(path):
    """Returns dict[(dataset, model)] -> np.array of per-class accuracies."""
    out = {}
    cur_meta = None
    with open(path) as f:
        for line in f:
            line = line.rstrip()
            if line.startswith("### FILE:"):
                # e.g. "### FILE: baseline/convnext_small/imagenet_per_class_accuracy_vector_convnext_small.npy"
                p = line.split("### FILE:")[1].strip()
                parts = p.split("/")
                dataset, model = parts[0], parts[1]
                cur_meta = (dataset, model)
            elif line.startswith("### SHAPE:") or line.startswith("### MISSING"):
                continue
            elif line and cur_meta is not None and not line.startswith("###"):
                arr = np.fromstring(line, sep=",", dtype=np.float32)
                out[cur_meta] = arr
                cur_meta = None
    return out

def parse_per_sample_correctness(path):
    """Returns dict[model] -> np.array(uint8) of length N."""
    out = {}
    cur_model = None
    with open(path) as f:
        for line in f:
            line = line.rstrip()
            if line.startswith("### FILE:"):
                p = line.split("### FILE:")[1].strip()
                parts = p.split("/")
                # parts = ['baseline', 'convnext_small', 'imagenet_per_sample_correctness_convnext_small.npy']
                cur_model = parts[1]
            elif line.startswith("### SHAPE") or line.startswith("### MISSING"):
                continue
            elif line and cur_model is not None and set(line) <= {"0", "1"}:
                arr = np.frombuffer(line.encode(), dtype=np.uint8) - ord("0")
                out[cur_model] = arr.astype(np.uint8)
                cur_model = None
    return out

def parse_contrast_pairs(path):
    """Returns dict[(dataset, model)] -> (correctness_arr, confidence_arr)."""
    out = {}
    cur_meta = None
    cur_corr = []
    cur_conf = []
    def flush():
        nonlocal cur_meta, cur_corr, cur_conf
        if cur_meta is not None and cur_corr:
            out[cur_meta] = (
                np.array(cur_corr, dtype=np.uint8),
                np.array(cur_conf, dtype=np.float32),
            )
        cur_meta = None
        cur_corr = []
        cur_conf = []
    with open(path) as f:
        for line in f:
            line = line.rstrip()
            if line.startswith("### FILE_PAIR:"):
                flush()
                # e.g. "### FILE_PAIR: baseline/resnet50_v1/...corr.npy | baseline/resnet50_v1/...conf.npy"
                p = line.split("### FILE_PAIR:")[1].strip().split("|")[0].strip()
                parts = p.split("/")
                dataset, model = parts[0], parts[1]
                cur_meta = (dataset, model)
            elif line.startswith("### N:") or line.startswith("### MISSING") or line.startswith("### LENGTH"):
                continue
            elif line and "," in line and cur_meta is not None:
                c, p = line.split(",")
                cur_corr.append(int(c))
                cur_conf.append(float(p))
        flush()
    return out

if __name__ == "__main__":
    pca = parse_per_class_accuracy(UP / "per_class_accuracy_all.txt")
    print(f"per_class_accuracy entries: {len(pca)}")
    datasets = sorted(set(k[0] for k in pca))
    models   = sorted(set(k[1] for k in pca))
    print(f"  datasets: {datasets}")
    print(f"  models:   {models}")
    print(f"  example shapes: ", {(d, m): pca[(d,m)].shape for d in datasets for m in [models[0]]})

    psc = parse_per_sample_correctness(UP / "per_sample_correctness_baseline.txt")
    print(f"\nper_sample_correctness entries: {len(psc)}")
    for m, arr in sorted(psc.items()):
        print(f"  {m:18s} N={len(arr):>5d} acc={arr.mean():.4f}")

    cp = parse_contrast_pairs(UP / "contrast_pairs_per_sample.txt")
    print(f"\ncontrast_pairs entries: {len(cp)}")
    for k, (corr, conf) in sorted(cp.items()):
        print(f"  {k[0]:12s} {k[1]:18s} N={len(corr):>5d} acc={corr.mean():.4f} mean_conf={conf.mean():.4f}")

    # Save as a single npz for reuse
    np.savez_compressed(
        "/home/claude/parsed.npz",
        # per-class accuracy: stored as a 2D array per dataset
        **{f"pca__{d}__{m}": pca[(d,m)] for (d,m) in pca},
        **{f"psc__{m}": psc[m] for m in psc},
        **{f"cp_corr__{d}__{m}": cp[(d,m)][0] for (d,m) in cp},
        **{f"cp_conf__{d}__{m}": cp[(d,m)][1] for (d,m) in cp},
    )
    print("\nSaved /home/claude/parsed.npz")
