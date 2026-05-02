"""WordNet-ID to ImageNet class-index mapping."""

from __future__ import annotations

import json
import os
import urllib.request


def get_imagenet_wnid_to_idx(
    cache_path: str = 'imagenet_class_index.json',
) -> dict[str, int]:
    """Return a ``{wnid: int}`` map for all 1000 ImageNet classes.

    Downloads ``imagenet_class_index.json`` from the TensorFlow GCS mirror on
    the first call and caches it locally so subsequent calls are instant.

    File format::

        {"0": ["n01440764", "tench"], "1": ["n01443537", "goldfish"], ...}

    Args:
        cache_path: Local path for the cached JSON file. Defaults to
            ``'imagenet_class_index.json'`` in the current working directory.

    Returns:
        Dict mapping WordNet ID strings (e.g. ``'n01440764'``) to their
        zero-based ImageNet class indices (e.g. ``0``).
    """
    if not os.path.exists(cache_path):
        url = (
            'https://storage.googleapis.com/download.tensorflow.org'
            '/data/imagenet_class_index.json'
        )
        print(f'Downloading ImageNet class index -> {cache_path}')
        urllib.request.urlretrieve(url, cache_path)

    with open(cache_path) as f:
        class_index = json.load(f)
    return {v[0]: int(k) for k, v in class_index.items()}
