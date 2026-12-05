# ImageNet Failure Universality: Blind Manual Audit Rubric

## Purpose
This rubric standardizes the blinded, controlled manual audit of ImageNet-1K classification failures. Annotators classify each sample into one of four mutually exclusive error categories without knowing whether the image was universally failed across all 12 evaluated architectures ($w = 12$) or failed by a non-universal subset of models ($1 \le w \le 11$).

---

## Error Categories & Codes

### Code `a`: Confusable Pair / Fine-Grained Synonym
- **Definition**: The true class and the model-predicted class represent nearly indistinguishable visual concepts, synonymous WordNet synsets, biological sub-species with overlapping phenotypes, or fine-grained distinctions not reliably identifiable from a single standard photograph.
- **Examples**:
  - Siberian Husky (`n02110185`) vs. Alaskan Malamute (`n02110063`) or Eskimo Dog (`n02109961`).
  - Common gallinule vs. American coot.
  - Sub-species of terriers, spaniels, or warblers distinguishable only by subtle measurements.
  - Near-synonyms: *laptop* (`n03642806`) vs. *notebook* (`n03832673`).

### Code `b`: Multi-Label / Prominent Co-occurrence
- **Definition**: The photograph contains multiple prominent, valid objects from different ImageNet classes, where the ground truth designates one object but the model predicts another equally salient or dominant object in the frame.
- **Examples**:
  - A person wearing a *necktie* while holding a *cup* or *cellular telephone*.
  - A dog sitting inside a *convertible car*.
  - An *acoustic guitar* resting against an *amplifier* on a *stage*.
  - A plate of food showing *pizza* on a *dining table* surrounded by *wine bottles*.

### Code `c`: Mislabeled Ground Truth
- **Definition**: The ImageNet ground-truth label is factually incorrect, inverted, or missing from the visual scene entirely.
- **Examples**:
  - Ground truth is *aircraft carrier*, but the image shows only a military fighter jet in flight.
  - Ground truth is *throne*, but the photograph depicts the exterior facade of a grand palace.
  - Ground truth is *digital watch*, but the image displays an empty carpenter's tool kit.
  - Inverted or corrupted images with no discernable subject.

### Code `d`: Hard-but-Valid Image Classification Error
- **Definition**: The ground-truth class is unambiguously the primary subject of the photograph. The scene is not multi-label, the label is factually correct, and the distinction is not a synonymous or confusable pair. Models failed due to visual difficulty (e.g. heavy occlusion, unusual vantage point, non-canonical pose, camouflage, cluttered background, or low contrast).
- **Examples**:
  - A *red fox* partially occluded in dense brush and snow, misclassified as a red wolf or dingo.
  - A *wok* viewed from an unconventional angle with steam, misclassified as a hot pot.
  - A *barn spider* on an out-of-focus background with atypical lighting.

---

## Derived Binary Concept: Label-Space Artifacts

A **Label-Space Artifact** is defined as the union:
$$\text{Artifact} = a \cup b \cup c$$
An image categorized as `a`, `b`, or `c` indicates that the failure stems from limitations of single-label evaluation, WordNet hierarchy design, or label noise, rather than purely visual representation failure. Category `d` represents genuine perceptual difficulty.

---

## Decision Hierarchy & Boundary Rules

When an image presents ambiguities, resolve them using this strict decision priority order:

1. **Check for Factually Wrong Label (`c` first)**:
   - Does the named ground-truth object appear in the photograph at all?
   - If NO $\implies$ assign **`c`**.
2. **Check for Multiple Dominant Objects (`b` second)**:
   - Does another distinct ImageNet class occupy a prominent area ($\ge 20\%$ of foreground or visual focus)?
   - If YES, and models predict that secondary object $\implies$ assign **`b`**.
3. **Resolve the `a` vs. `d` Boundary (Subjective Boundary)**:
   - If the subject is clearly the ground-truth class, check whether the error is due to semantic/taxonomic confusions (`a`) or pure perceptual degradation (`d`).
   - **Rule for `a`**: If an expert human annotator would require specialized reference books or field guides to distinguish the true label from the top predicted class, assign **`a`**.
   - **Rule for `d`**: If an ordinary observer viewing a clear image could readily identify the subject, but failure is caused by lighting, extreme crop, occlusion, or shadow, assign **`d`**.

---

## Inter-Annotator Adjudication Protocol
- Annotators label independently in columns `annot1` and `annot2` of `data/audit_blind_sheet.csv`.
- Disagreements between annotators ($annot1 \ne annot2$) are automatically exported to `data/audit_adjudication_needed.csv`.
- Disagreements are reconciled in a joint review session; if consensus cannot be reached, code `d` is given conservative precedence.
