"""Metric computation utilities for the ImageNet-failure-universality audit."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


def compute_ece(
    confidences: torch.Tensor,
    correct_mask: torch.Tensor,
    num_bins: int = 15,
) -> tuple[float, list[dict]]:
    """Compute Expected Calibration Error using vectorized bin assignment.

    Uses ``torch.bucketize`` + ``scatter_add`` so the entire computation is a
    handful of tensor ops with no Python loop over samples.

    Args:
        confidences: 1-D float tensor of max-softmax probabilities, shape ``(N,)``.
        correct_mask: 1-D bool tensor indicating correct predictions, shape ``(N,)``.
        num_bins: Number of equal-width bins in ``[0, 1]``.

    Returns:
        A 2-tuple ``(ece, bin_stats)`` where:

        - ``ece`` is the scalar ECE value.
        - ``bin_stats`` is a list of per-bin dicts, each containing
          ``bin_index``, ``lower``, ``upper``, ``avg_conf``, ``avg_acc``,
          ``count``, and ``proportion``. Only bins with at least one sample
          are included.
    """
    N = len(confidences)
    accuracies = correct_mask.float()

    bin_boundaries = torch.linspace(0, 1, num_bins + 1)
    # bucketize with right=False: confidence == 1.0 falls into the last bin
    bin_indices = torch.bucketize(confidences, bin_boundaries[1:-1])

    bin_acc_sum  = torch.zeros(num_bins).scatter_add_(0, bin_indices, accuracies)
    bin_conf_sum = torch.zeros(num_bins).scatter_add_(0, bin_indices, confidences)
    bin_counts   = torch.zeros(num_bins).scatter_add_(0, bin_indices, torch.ones(N))

    has_samples = bin_counts > 0
    denom       = bin_counts.clamp(min=1)
    bin_acc     = torch.where(has_samples, bin_acc_sum  / denom, torch.zeros(num_bins))
    bin_conf    = torch.where(has_samples, bin_conf_sum / denom, torch.zeros(num_bins))
    bin_prop    = bin_counts / N
    ece         = (bin_prop * (bin_conf - bin_acc).abs())[has_samples].sum().item()

    bin_stats = []
    for i in range(num_bins):
        if has_samples[i].item():
            bin_stats.append({
                'bin_index':  i,
                'lower':      bin_boundaries[i].item(),
                'upper':      bin_boundaries[i + 1].item(),
                'avg_conf':   bin_conf[i].item(),
                'avg_acc':    bin_acc[i].item(),
                'count':      int(bin_counts[i].item()),
                'proportion': bin_prop[i].item(),
            })

    return ece, bin_stats


def compute_gini(per_class_acc: np.ndarray) -> float:
    """Compute the Gini coefficient of a per-class accuracy distribution.

    Args:
        per_class_acc: 1-D float32 array of per-class accuracies.

    Returns:
        Gini coefficient in ``[0, 1]``. Returns ``0.0`` if all accuracies are
        zero (perfectly equal, degenerate case).
    """
    if np.sum(per_class_acc) == 0:
        return 0.0
    sorted_acc = np.sort(per_class_acc)
    n          = len(sorted_acc)
    index      = np.arange(1, n + 1)
    return (2 * np.sum(index * sorted_acc)) / (n * np.sum(sorted_acc)) - (n + 1) / n


def compute_per_class_stats(
    all_logits: torch.Tensor,
    all_labels: torch.Tensor,
    num_classes: int = 1000,
) -> dict[str, np.ndarray]:
    """Compute per-class accuracy, confidence, and logit margin via scatter_add.

    Replaces a 1000-iteration Python loop with single-pass tensor ops.

    Args:
        all_logits: Float tensor of shape ``(N, C)``.
        all_labels: Long tensor of shape ``(N,)`` with class indices in
            ``[0, num_classes)``.
        num_classes: Total number of classes (default 1000).

    Returns:
        Dict with four numpy arrays, each of shape ``(num_classes,)``:

        - ``acc_vector``: Mean accuracy per class (float32). Zero for absent classes.
        - ``counts``: Sample count per class (int32).
        - ``confidence``: Mean max-softmax confidence per class (float32).
        - ``margin``: Mean top-2 logit margin per class (float32).
    """
    probs              = F.softmax(all_logits, dim=1)
    confidences, preds = torch.max(probs, dim=1)
    correct_mask       = (preds == all_labels)
    accuracies         = correct_mask.float()

    top2_vals          = torch.topk(all_logits, k=2, dim=1).values
    per_sample_margin  = top2_vals[:, 0] - top2_vals[:, 1]

    ones               = torch.ones(len(all_labels))
    total              = torch.zeros(num_classes).scatter_add_(0, all_labels, ones)
    correct_sum        = torch.zeros(num_classes).scatter_add_(0, all_labels, accuracies)
    conf_sum           = torch.zeros(num_classes).scatter_add_(0, all_labels, confidences)
    margin_sum         = torch.zeros(num_classes).scatter_add_(0, all_labels, per_sample_margin)

    cls_has = total > 0
    denom   = total.clamp(min=1)
    acc     = torch.where(cls_has, correct_sum / denom, torch.zeros(num_classes))
    conf    = torch.where(cls_has, conf_sum    / denom, torch.zeros(num_classes))
    margin  = torch.where(cls_has, margin_sum  / denom, torch.zeros(num_classes))

    return {
        'acc_vector': acc.numpy().astype(np.float32),
        'counts':     total.numpy().astype(np.int32),
        'confidence': conf.numpy().astype(np.float32),
        'margin':     margin.numpy().astype(np.float32),
    }


def compute_metrics(
    all_logits: torch.Tensor,
    all_labels: torch.Tensor,
    num_bins: int = 15,
) -> dict[str, float]:
    """Compute the full scalar metric suite for one evaluation pass.

    Args:
        all_logits: Float tensor of shape ``(N, C)``.
        all_labels: Long tensor of shape ``(N,)`` with ground-truth class indices.
        num_bins: Number of ECE bins (default 15).

    Returns:
        Dict of scalar metrics:

        - ``top1``, ``top5``: Top-1 / Top-5 accuracy.
        - ``nll``: Mean cross-entropy loss.
        - ``ece``: Expected Calibration Error (15-bin, max-softmax).
        - ``confidence_gap``: Mean confidence on correct minus incorrect predictions.
        - ``mean_entropy``: Mean predictive entropy.
        - ``mean_logit_margin``: Mean top-2 logit gap.
        - ``gini``: Gini coefficient of per-class accuracy distribution.
        - ``bottom_10pct_acc``: Mean accuracy of the bottom 10 % of classes.
        - ``bottom_5pct_acc``: Mean accuracy of the bottom 5 % of classes.
        - ``frac_classes_below_20pct``: Fraction of classes with accuracy < 0.20.
        - ``frac_classes_below_10pct``: Fraction of classes with accuracy < 0.10.
    """
    probs              = F.softmax(all_logits, dim=1)
    confidences, preds = torch.max(probs, dim=1)
    correct_mask       = (preds == all_labels)
    accuracies         = correct_mask.float()

    top1_acc = accuracies.mean().item()

    _, top5_p = all_logits.topk(5, 1, True, True)
    top5_acc  = top5_p.eq(all_labels.view(-1, 1).expand_as(top5_p)).any(dim=1).float().mean().item()

    nll = F.cross_entropy(all_logits, all_labels).item()

    ece, _ = compute_ece(confidences, correct_mask, num_bins)

    conf_correct   = confidences[correct_mask].mean().item()
    conf_incorrect = (
        confidences[~correct_mask].mean().item() if (~correct_mask).any() else 0.0
    )
    confidence_gap = conf_correct - conf_incorrect

    log_probs    = F.log_softmax(all_logits, dim=1)
    mean_entropy = -(probs * log_probs).sum(dim=1).mean().item()

    top2_vals         = torch.topk(all_logits, k=2, dim=1).values
    mean_logit_margin = (top2_vals[:, 0] - top2_vals[:, 1]).mean().item()

    pc             = compute_per_class_stats(all_logits, all_labels)
    acc_vector     = pc['acc_vector']
    n_cls          = len(acc_vector)
    sorted_acc     = np.sort(acc_vector)
    bottom_10_acc  = sorted_acc[:int(0.10 * n_cls)].mean()
    bottom_5_acc   = sorted_acc[:int(0.05 * n_cls)].mean()
    gini           = compute_gini(acc_vector)
    frac_below_20  = float((acc_vector < 0.20).sum() / n_cls)
    frac_below_10  = float((acc_vector < 0.10).sum() / n_cls)

    return {
        'top1':                    top1_acc,
        'top5':                    top5_acc,
        'nll':                     nll,
        'ece':                     ece,
        'confidence_gap':          confidence_gap,
        'mean_entropy':            mean_entropy,
        'mean_logit_margin':       mean_logit_margin,
        'gini':                    gini,
        'bottom_10pct_acc':        float(bottom_10_acc),
        'bottom_5pct_acc':         float(bottom_5_acc),
        'frac_classes_below_20pct': frac_below_20,
        'frac_classes_below_10pct': frac_below_10,
    }
