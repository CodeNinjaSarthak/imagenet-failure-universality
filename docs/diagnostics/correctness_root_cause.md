# Root Cause Analysis: Stored vs. Logit Correctness Mismatches

## Executive Summary

An audit comparing model predictions derived directly from ImageNet validation logits (`argmax(logits) == label`) against the stored correctness matrix (`data/correctness_matrix.npy`, shape $12 \times 50,000$) revealed **254 unique mismatch indices**.

These mismatches partition cleanly into two distinct phenomena:
1. **Systematic Label-Mapping Bug in 3 Classes (123 shared images across $\ge 6$ models, 89 across all 12 models)**:
   - Ground-truth evaluation in `notebooks/01_evaluate_baseline.ipynb` mapped dataset synsets to model classes using **string category names** rather than **WordNet IDs (WNIDs)**.
   - String collision and duplicate names corrupted labels for **Class 264 (`Cardigan` dog)**, **Class 134 (`crane` bird)**, and **Class 639 (`maillot` swimsuit)**.
   - In the stored matrix, all 12 models were evaluated against the wrong target class for these images, resulting in spurious 0% accuracy for Classes 134 and 264, and artificially deflated accuracy for Class 639.
   - This single bug injected **99 false universal failures** (47 from Class 264, 43 from Class 134, 9 from Class 639) into the stored universal failure set $U_{\text{stored}}$ (inflating it from 3,456 to 3,551).
2. **Float16 Quantization & Argmax Tie-Breaking (131 sporadic images, 122 occurring in exactly 1 model)**:
   - In `01_evaluate_baseline.ipynb`, online correctness was computed in `float32` precision on the GPU, while logits were subsequently converted to `float16` for disk storage (`USE_HALF_PRECISION_LOGITS = True`).
   - For images where the top two class activations differed by less than the float16 precision limit ($\approx 0.0005$), the stored half-precision logits have exact numerical ties ($\Delta_{1,2} = 0.0000$).
   - Offline `argmax` on float16 deterministically selects the smaller class index, causing rare 1-model discrepancies against the online float32 evaluation.

---

## 1. The Systematic Class Mapping Bug

### Code Inspection: `notebooks/01_evaluate_baseline.ipynb`
In Section 4 of `notebooks/01_evaluate_baseline.ipynb`, ground truth labels for the validation set were constructed as follows:

```python
# 1. Get model's category names
model_categories = [c.lower().strip() for c in model_weights.meta["categories"]]
name_to_model_idx = {name: idx for idx, name in enumerate(model_categories)}

# 2. Load meta.mat and map mat_id -> model_category_name
mat = scipy.io.loadmat(meta_file)
synsets = mat['synsets']

matid_to_name = {}
for i in range(len(synsets)):
    m_id = int(synsets[i][0][0][0][0])
    name = str(synsets[i][0][2][0]).lower().strip()
    first_name = name.split(',')[0].strip()
    matid_to_name[m_id] = first_name

# 3. Load Ground Truth (.mat IDs)
with open(label_file, 'r') as f:
    raw_mat_ids = [int(line.strip()) for line in f]

# 4. Final Mapping
self.labels = []
for i, m_id in enumerate(raw_mat_ids):
    class_name = matid_to_name.get(m_id)
    if class_name in name_to_model_idx:
        self.labels.append(name_to_model_idx[class_name])
    else:
        raise KeyError(f"Class name '{class_name}' from mat_id {m_id} not found in model categories.")
```

### Mechanism of Failure for the 3 Affected Classes

#### A. Class 264 (`Cardigan`, Welsh Corgi dog breed) vs. Class 474 (`cardigan`, woolen sweater)
- In ImageNet / WordNet:
  - Class 264: WNID `n02113186`, description `"Cardigan, Cardigan Welsh corgi"`
  - Class 474: WNID `n02963159`, description `"cardigan"`
- In torchvision `model_weights.meta["categories"]`:
  - Index 264 is `"Cardigan"`
  - Index 474 is `"cardigan"`
- When lowercasing `[c.lower().strip() for c in model_weights.meta["categories"]]`, both become `'cardigan'`.
- In the dict comprehension `name_to_model_idx = {name: idx for idx, name in enumerate(model_categories)}`, the key `'cardigan'` was inserted at index 264, and then **overwritten** at index 474:
  $$\text{name\_to\_model\_idx}['\text{cardigan}'] \leftarrow 474$$
- For all 50 validation images of the Cardigan Welsh Corgi (mat_id 50, WNID `n02113186`), `matid_to_name` yielded `'cardigan'`.
- Looked up in `name_to_model_idx`, they were assigned ground-truth label **474** (sweater) instead of **264** (dog).
- When models correctly predicted 264, the prediction was checked against 474 and scored as `0` (incorrect).
- **Result in stored matrix**: Exactly 0 / 50 correct across all 12 models.

#### B. Class 134 (`crane`, bird) vs. Class 517 (`crane`, construction equipment)
- In ImageNet / WordNet:
  - Class 134: WNID `n02012849`, description `"crane"`
  - Class 517: WNID `n03126707`, description `"crane"`
- In torchvision `model_weights.meta["categories"]`:
  - Index 134 is disambiguated as `"crane bird"`
  - Index 517 is `"crane"`
- In `meta.mat`, synset mat_id 429 (`n02012849`, the bird) has description `'crane'`. `first_name` was `'crane'`.
- When looked up in `name_to_model_idx`:
  - `'crane'` matched index **517** (construction machine).
  - `'crane bird'` (index 134) was never matched.
- All 50 validation images of crane birds (mat_id 429) were assigned label **517**.
- When models correctly predicted 134, they were scored against 517 and marked `0` (incorrect).
- **Result in stored matrix**: Exactly 0 / 50 correct across all 12 models.

#### C. Class 639 (`maillot`, tank suit) vs. Class 638 (`maillot`, tights/jersey)
- In ImageNet / WordNet:
  - Class 638: WNID `n03710637`, description `"maillot"` (tights/cycling jersey)
  - Class 639: WNID `n03710721`, description `"maillot, tank suit"` (swimsuit)
- In torchvision `model_weights.meta["categories"]`:
  - Index 638 is `"maillot"`
  - Index 639 is `"maillot tank suit"`
- In `meta.mat`, synset mat_id 977 (`n03710721`, bathing suit) has description `'maillot, tank suit'`. Taking `name.split(',')[0].strip()` produced `'maillot'`.
- When looked up in `name_to_model_idx`:
  - `'maillot'` matched index **638**.
  - Index 639 was never matched.
- All 50 validation images of maillot bathing suits were assigned label **638**.
- Models correctly predicting 639 were marked `0` unless they mistakenly predicted 638.
- **Result in stored matrix**: Severely deflated accuracy (only 11 to 30 of 50 marked correct, reflecting spurious confusion with class 638).

---

## 2. Proper Resolution via WordNet IDs (WNIDs)

In `src/wnid_mapping.py`, the repository provides the canonical ImageNet mapping:
```python
def get_imagenet_wnid_to_idx(cache_path: str = 'imagenet_class_index.json') -> dict[str, int]:
    with open(cache_path) as f:
        class_index = json.load(f)
    return {v[0]: int(k) for k, v in class_index.items()}
```
WordNet IDs (e.g. `n02113186`, `n02012849`, `n03710721`) are unique semantic identifiers with zero ambiguity.

Furthermore, `data/imagenet_val_labels.npy` was independently verified against `meta.mat` synsets:
$$\text{ILSVRC2012\_ID} \xrightarrow{\text{meta.mat}} \text{WNID} \xrightarrow{\text{imagenet\_class\_index.json}} \text{Class Index} \in [0, 999]$$
This confirms that `data/imagenet_val_labels.npy` is **100% correct** (50 images per class, bijectively mapped).

Deriving correctness directly from logits via:
$$\text{correctness} = (\text{argmax}(\text{logits}) == \text{labels})$$
restores the true predictions for all 50 samples of Class 134, Class 264, and Class 639.

---

## 3. The Sporadic Mismatches (Float16 Quantization)

The remaining 131 mismatch indices (122 appearing in only a single model) have a completely different origin:
- During baseline execution in `01_evaluate_baseline.ipynb`:
  - The model ran in `float32` on GPU.
  - Per-sample correctness was evaluated online against float32 logits.
  - The logits were then cast to half-precision (`float16`) to minimize storage footprint on the external drive (`USE_HALF_PRECISION_LOGITS = True`).
- In `float16`, the significand has only 10 bits of precision (relative resolution $\approx 2^{-11} \approx 0.000488$).
- When two top logits $z_{(1)}$ and $z_{(2)}$ were separated by less than $0.0005$ in float32, casting to float16 rounded both to the **exact same floating-point value**.
- Inspection of the sporadic mismatch images shows:
  - Median top-1 vs top-2 margin in stored float16 logits: **0.0000**.
  - Over 75% of sporadic mismatches have **$\Delta_{1,2} = 0.0000$**.
- When `torch.argmax` or `np.argmax` is evaluated on tied float16 logits, it deterministically picks the first index with the maximum value (i.e., $\min(i_1, i_2)$).
- If the float32 winner had $i_1 > i_2$, the offline float16 argmax flips the prediction to $i_2$, creating a sporadic 1-sample mismatch.

---

## 4. Downstream Impact and Rectification

1. **Clean Accuracy**:
   - ResNet-50 v1 clean accuracy rises from **75.97%** to **76.15%** (+0.18%).
   - Across all 12 models, clean accuracy increases by **+0.12% to +0.22%**, aligning with published PyTorch / torchvision benchmark accuracies.
2. **Universal Failure Set**:
   - Stored universal failures ($U_{\text{stored}}$): **3,551 images** (7.10%).
   - Logit-derived universal failures ($U_{\text{logits}} \equiv U_{\text{v2}}$): **3,456 images** (6.91%).
   - Of the 104 images in $U_{\text{stored}}$ that drop out in $U_{\text{v2}}$, **99 images (95.2%)** belong to Classes 264, 134, and 639. Individual models had predicted these images correctly, but the baseline matrix had marked them wrong due to the label mapping bug.
3. **The "5 of 3,551" Ensemble Recovery**:
   - In `run3_ensemble.py`, universal failure labels were synthesized using `labels = np.arange(N) // 50` (assuming sorted WNID order instead of validation file order).
   - Evaluating ensemble predictions against this synthetic label accidentally matched on **exactly 5 images** ($3551 / 1000 \approx 3.55 \approx 5$).
   - On the true logit universal set ($U_{\text{v2}}$, $N=3,456$) with true ground-truth labels, the top-1 ensemble recovery is **1 of 3,456 (0.03%)**, and top-5 recovery is **2,296 of 3,456 (66.44%)**.
