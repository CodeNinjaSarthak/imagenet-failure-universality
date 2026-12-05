"""Model loading utilities for the ImageNet-failure-universality audit."""

from __future__ import annotations

from torchvision import models, transforms

ALL_MODELS: list[str] = [
    'resnet50',
    'resnet50_v2',
    'convnext_small',
    'efficientnet_b4',
    'vit_b_16',
    'swin_t',
    'maxvit_t',
    'vit_b_16_swag',
    'resnet101',
    'efficientnet_b0',
    'convnext_tiny',
    'vit_l_16',
]

# 'resnet50' is the checkpoint identifier used inside this file, but the
# saved correctness/accuracy data (e.g. data/model_order.npy and analysis/*.py) use
# 'resnet50_v1' for the same model. Both names refer to the same checkpoint
# (ResNet50_Weights.IMAGENET1K_V1). This alias lets get_model_and_weights()
# accept either name so this module stays consistent with the rest of the
# codebase without renaming ALL_MODELS (which other code may key off of).
_NAME_ALIASES: dict[str, str] = {
    'resnet50_v1': 'resnet50',
}

MODEL_BATCH_SIZES: dict[str, int] = {
    'resnet50':        512,
    'resnet50_v2':     512,
    'resnet101':       256,
    'convnext_tiny':   256,
    'convnext_small':  256,
    'efficientnet_b0': 256,
    'efficientnet_b4': 128,
    'vit_b_16':        384,
    'vit_b_16_swag':   384,
    'swin_t':          384,
    'maxvit_t':        128,
    'vit_l_16':        256,
}

CNN_MODELS: set[str] = {
    'resnet50',
    'resnet50_v2',
    'resnet101',
    'convnext_tiny',
    'convnext_small',
    'efficientnet_b0',
    'efficientnet_b4',
}

_NORM = dict(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])


def get_model_and_weights(model_name: str) -> tuple:
    """Return ``(model, weights, transform)`` for a named torchvision checkpoint.

    Args:
        model_name: One of the 12 supported model identifiers. See ``ALL_MODELS``
            for the full list. ``'resnet50_v1'`` is also accepted as an alias
            for ``'resnet50'`` (the name used elsewhere in this codebase,
            e.g. in ``data/model_order.npy`` and ``analysis/*.py``).

    Returns:
        A 3-tuple of ``(model, weights_enum, transform)`` where ``transform``
        is the canonical preprocessing pipeline for that checkpoint. Resize/crop
        sizes deliberately differ per model—do **not** force all models to
        256/224, as that hurts accuracy and invalidates calibration comparisons.

    Raises:
        ValueError: If ``model_name`` is not recognised.

    Supported models
    ----------------
    Core suite:
        ``resnet50`` (alias ``resnet50_v1``) – ResNet50_Weights.IMAGENET1K_V1 (anchor / reference)
        ``resnet50_v2``     – ResNet50_Weights.IMAGENET1K_V2 (recipe ablation)
        ``convnext_small``  – ConvNeXt_Small_Weights.IMAGENET1K_V1
        ``efficientnet_b4`` – EfficientNet_B4_Weights.IMAGENET1K_V1 (380 px input)
        ``vit_b_16``        – ViT_B_16_Weights.IMAGENET1K_V1
        ``swin_t``          – Swin_T_Weights.IMAGENET1K_V1

    Optional:
        ``maxvit_t``        – MaxVit_T_Weights.IMAGENET1K_V1
        ``vit_l_16``        – ViT_L_16_Weights.IMAGENET1K_V1
        ``vit_b_16_swag``   – ViT_B_16_Weights.IMAGENET1K_SWAG_LINEAR_V1

    Legacy (kept for backward compatibility):
        ``resnet101``       – ResNet101_Weights.IMAGENET1K_V1
        ``efficientnet_b0`` – EfficientNet_B0_Weights.IMAGENET1K_V1
        ``convnext_tiny``   – ConvNeXt_Tiny_Weights.IMAGENET1K_V1
    """
    model_name = _NAME_ALIASES.get(model_name, model_name)

    if model_name == 'resnet50':
        # Anchor baseline — standard V1 checkpoint; Resize(256) -> CenterCrop(224)
        w = models.ResNet50_Weights.IMAGENET1K_V1
        m = models.resnet50(weights=w)
        t = transforms.Compose([
            transforms.Resize(256), transforms.CenterCrop(224),
            transforms.ToTensor(), transforms.Normalize(**_NORM),
        ])
    elif model_name == 'resnet50_v2':
        # Training-recipe ablation; V2 uses Resize(232) — do not change to 256
        w = models.ResNet50_Weights.IMAGENET1K_V2
        m = models.resnet50(weights=w)
        t = transforms.Compose([
            transforms.Resize(232), transforms.CenterCrop(224),
            transforms.ToTensor(), transforms.Normalize(**_NORM),
        ])
    elif model_name == 'convnext_small':
        # Modern CNN; Resize(230) -> CenterCrop(224)
        w = models.ConvNeXt_Small_Weights.IMAGENET1K_V1
        m = models.convnext_small(weights=w)
        t = transforms.Compose([
            transforms.Resize(230), transforms.CenterCrop(224),
            transforms.ToTensor(), transforms.Normalize(**_NORM),
        ])
    elif model_name == 'efficientnet_b4':
        # CRITICAL: B4 was trained at 380 px — do NOT crop to 224
        w = models.EfficientNet_B4_Weights.IMAGENET1K_V1
        m = models.efficientnet_b4(weights=w)
        t = transforms.Compose([
            transforms.Resize(384), transforms.CenterCrop(380),
            transforms.ToTensor(), transforms.Normalize(**_NORM),
        ])
    elif model_name == 'vit_b_16':
        # Pure transformer baseline; Resize(256) -> CenterCrop(224)
        w = models.ViT_B_16_Weights.IMAGENET1K_V1
        m = models.vit_b_16(weights=w)
        t = transforms.Compose([
            transforms.Resize(256), transforms.CenterCrop(224),
            transforms.ToTensor(), transforms.Normalize(**_NORM),
        ])
    elif model_name == 'swin_t':
        # Hierarchical transformer; Resize(232) -> CenterCrop(224)
        w = models.Swin_T_Weights.IMAGENET1K_V1
        m = models.swin_t(weights=w)
        t = transforms.Compose([
            transforms.Resize(232), transforms.CenterCrop(224),
            transforms.ToTensor(), transforms.Normalize(**_NORM),
        ])
    elif model_name == 'maxvit_t':
        # Hybrid (attention + convolution); native 224 px
        w = models.MaxVit_T_Weights.IMAGENET1K_V1
        m = models.maxvit_t(weights=w)
        t = transforms.Compose([
            transforms.Resize(224), transforms.CenterCrop(224),
            transforms.ToTensor(), transforms.Normalize(**_NORM),
        ])
    elif model_name == 'vit_l_16':
        # Large transformer (~300 M params); Resize(242) -> CenterCrop(224)
        w = models.ViT_L_16_Weights.IMAGENET1K_V1
        m = models.vit_l_16(weights=w)
        t = transforms.Compose([
            transforms.Resize(242), transforms.CenterCrop(224),
            transforms.ToTensor(), transforms.Normalize(**_NORM),
        ])
    elif model_name == 'vit_b_16_swag':
        # SWAG weakly-supervised pretraining; uses its own canonical Resize(224)
        w = models.ViT_B_16_Weights.IMAGENET1K_SWAG_LINEAR_V1
        m = models.vit_b_16(weights=w)
        t = transforms.Compose([
            transforms.Resize(224), transforms.CenterCrop(224),
            transforms.ToTensor(), transforms.Normalize(**_NORM),
        ])
    elif model_name == 'resnet101':
        w = models.ResNet101_Weights.IMAGENET1K_V1
        m = models.resnet101(weights=w)
        t = transforms.Compose([
            transforms.Resize(256), transforms.CenterCrop(224),
            transforms.ToTensor(), transforms.Normalize(**_NORM),
        ])
    elif model_name == 'efficientnet_b0':
        w = models.EfficientNet_B0_Weights.IMAGENET1K_V1
        m = models.efficientnet_b0(weights=w)
        t = transforms.Compose([
            transforms.Resize(256), transforms.CenterCrop(224),
            transforms.ToTensor(), transforms.Normalize(**_NORM),
        ])
    elif model_name == 'convnext_tiny':
        w = models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1
        m = models.convnext_tiny(weights=w)
        t = transforms.Compose([
            transforms.Resize(256), transforms.CenterCrop(224),
            transforms.ToTensor(), transforms.Normalize(**_NORM),
        ])
    else:
        raise ValueError(
            f"Model '{model_name}' not configured. "
            f"Valid options: {', '.join(ALL_MODELS)} "
            f"(aliases: {', '.join(_NAME_ALIASES)})"
        )

    return m, w, t
