"""Extend baked PBR samples into empty UV atlas texels."""
import cv2
import numpy as np


def extend_uv_padding(covered, *channels):
    """Fill each gutter texel from one baked texel, using the same donor for all maps."""
    if covered.all():
        return
    if not covered.any():
        raise ValueError("Texture bake produced no covered UV texels.")

    gutter = ~covered
    distances, labels = cv2.distanceTransformWithLabels(
        gutter.astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL,
    )
    del distances
    # Look up the actual pixel for each label. A covered black or transparent
    # texel is as valid a donor as any other covered texel.
    pixel_for_label = np.empty(int(labels.max()) + 1, dtype=np.int32)
    pixel_for_label[labels[covered]] = np.flatnonzero(covered)
    donors = pixel_for_label[labels[gutter]]
    for channel in channels:
        pixels = channel.reshape((-1,) + channel.shape[2:])
        channel[gutter] = pixels[donors]
