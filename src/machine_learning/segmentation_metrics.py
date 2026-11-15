"""Boundary scoring shared by the controlled F187N model comparison."""
import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt


def boundary_f1(predicted, target, tolerance_pixels=2):
    """Symmetric inner-boundary F1, full stamp, Euclidean pixel tolerance.

    Only score positive targets in population summaries. Empty predictions on
    positive targets score zero; empty/empty is not a positive-boundary success.
    """
    if predicted.shape != target.shape or predicted.ndim != 2 or tolerance_pixels < 0:
        raise ValueError('Expected matching 2D masks and nonnegative boundary tolerance')
    predicted, target = predicted.astype(bool), target.astype(bool)
    p = predicted & ~binary_erosion(predicted, structure=np.ones((3, 3)), border_value=0)
    t = target & ~binary_erosion(target, structure=np.ones((3, 3)), border_value=0)
    if not p.any() or not t.any(): return 0.
    precision = float((distance_transform_edt(~t)[p] <= tolerance_pixels).mean())
    recall = float((distance_transform_edt(~p)[t] <= tolerance_pixels).mean())
    return 2*precision*recall/(precision+recall) if precision+recall else 0.
