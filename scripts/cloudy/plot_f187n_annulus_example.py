"""Illustrate the scored annulus using one unchanged, saved test prediction."""
import argparse
import json
import os
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--review', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--sample', default='g0025_full')
    parser.add_argument('--image-only', action='store_true',
                        help='No text or margins; retain the original gallery magma colors and scaling.')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    os.environ['MPLCONFIGDIR'] = str(args.output / 'mplconfig')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Circle, Patch

    manifest = json.loads((args.review / 'dataset/manifest.json').read_text())
    sample = next(s for s in manifest['samples'] if s['id'] == args.sample)
    image = np.load(args.review / 'dataset' / sample['image'], allow_pickle=False)
    target = np.load(args.review / 'dataset' / sample['mask'], allow_pickle=False).astype(bool)
    valid = np.load(args.review / 'dataset/valid.npy', allow_pickle=False).astype(bool)
    prediction_path = args.review / 'run/training/geometry/test_predictions.npz'
    with np.load(prediction_path, allow_pickle=False) as predictions:
        predicted = predictions[args.sample + '_cone_mask'].astype(bool)
    scale = float(manifest['pixel_scale_arcsec'])
    matrix = np.asarray(manifest['matrix_arcsec'])
    # Detector axes are orthogonal with equal angular sampling in this run.
    # Assert this before drawing sky-radius circles on detector-offset axes.
    assert np.allclose(matrix.T @ matrix, np.eye(2) * scale**2)
    assert image.shape == target.shape == predicted.shape == valid.shape == (256, 256)
    yy, xx = np.indices(image.shape)
    east, north = np.einsum('ij,jkl->ikl', matrix, [xx - 127.5, yy - 127.5])
    radius = np.hypot(east, north)
    aperture = valid & (radius > 0.7) & (radius < 3.3)
    tp = int((predicted & target & aperture).sum())
    fp = int((predicted & ~target & aperture).sum())
    fn = int((~predicted & target & aperture).sum())
    iou = tp / (tp + fp + fn) if tp + fp + fn else 1.0
    dice = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 1.0
    x = (np.arange(256) - 127.5) * scale
    edge = 128 * scale
    extent = (-edge, edge, -edge, edge)

    if args.image_only:
        # Match the original comparison gallery exactly: magma on the saved
        # asinh input, autoscaled to its full min/max, origin lower. No dimming.
        fig = plt.figure(figsize=(6, 6), dpi=200)
        ax = fig.add_axes([0, 0, 1, 1])
        ax.imshow(image, origin='lower', extent=extent, cmap='magma',
                  interpolation='nearest')
        ax.contour(x, x, target, levels=[0.5], colors=['#23ddeb'], linewidths=1.5)
        ax.contour(x, x, predicted, levels=[0.5], colors=['#ff875b'], linewidths=1.7)
        for r in (0.7, 3.3):
            ax.add_patch(Circle((0, 0), r, fill=False, edgecolor='#ffe063',
                                linewidth=1.8, linestyle=(0, (5, 3))))
        ax.set(xlim=(-edge, edge), ylim=(-edge, edge), aspect='equal')
        ax.set_axis_off()
        fig.savefig(args.output / 'annulus_prediction.png', dpi=200, pad_inches=0)
        plt.close(fig)
        (args.output / 'metadata.json').write_text(json.dumps(dict(
            sample=args.sample, source_review=str(args.review.resolve()),
            colormap='magma', normalization='Full saved asinh input min/max; matches original gallery',
            prediction_color='#ff875b', target_color='#23ddeb', annulus_color='#ffe063',
            inner_radius_arcsec=0.7, outer_radius_arcsec=3.3,
            image_dimming=False, text=False, iou=iou, dice=dice), indent=2) + '\n')
        print(args.output / 'annulus_prediction.png')
        return

    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11})
    fig, ax = plt.subplots(figsize=(10.8, 7.7))
    fig.subplots_adjust(left=0.09, right=0.69, bottom=0.14, top=0.88)
    lo, hi = np.percentile(image[valid], [1, 99.5])
    ax.imshow(image, origin='lower', extent=extent, cmap='gray', vmin=lo, vmax=hi,
              interpolation='nearest')
    ax.contour(x, x, target, levels=[0.5], colors=['#23ddeb'], linewidths=1.8)
    ax.contour(x, x, predicted, levels=[0.5], colors=['#ff875b'], linewidths=2.0)
    shade = np.zeros((*image.shape, 4))
    shade[..., 3] = np.where(aperture, 0, 0.72)
    ax.imshow(shade, origin='lower', extent=extent, interpolation='nearest')
    for r in (0.7, 3.3):
        ax.add_patch(Circle((0, 0), r, fill=False, edgecolor='#ffe063',
                            linewidth=2.0, linestyle=(0, (5, 3)), zorder=5))
    ax.plot(0, 0, '+', color='white', markersize=9, markeredgewidth=1.5, zorder=6)
    ax.text(0, -0.27, 'Excluded\ncore', ha='center', va='top', color='white', fontsize=9)
    ax.annotate('0.7 arcsec', xy=(0.7, 0), xytext=(1.1, -0.65), color='#ffe063',
                arrowprops={'arrowstyle': '-', 'color': '#ffe063'}, fontsize=10)
    ax.annotate('3.3 arcsec', xy=(2.33345, 2.33345), xytext=(2.05, 3.02), color='#ffe063',
                arrowprops={'arrowstyle': '-', 'color': '#ffe063'}, fontsize=10)
    ax.set(xlabel='Image x offset (arcsec)', ylabel='Image y offset (arcsec)',
           xlim=(-edge, edge), ylim=(-edge, edge), aspect='equal')
    fig.suptitle('Where we compare the predicted cone', x=0.09, ha='left',
                 fontsize=19, weight='bold', y=0.97)
    fig.text(0.09, 0.918, f'Synthetic F187N galaxy  |  {args.sample}  |  saved constrained-model prediction',
             fontsize=11, color='#454545')
    handles = [
        Line2D([], [], color='#ff875b', lw=2, label='Predicted cone'),
        Line2D([], [], color='#23ddeb', lw=2, label='Geometric target'),
        Line2D([], [], color='#d3a800', lw=2, ls='--', label='Annulus boundaries'),
        Patch(facecolor='#555555', label='Darkened: excluded'),
    ]
    fig.legend(handles=handles, loc='upper left', bbox_to_anchor=(0.71, 0.855),
               frameon=False, labelspacing=1.1, fontsize=11)
    fig.text(0.735, 0.57, 'SCORING REGION', fontsize=11, weight='bold')
    fig.text(0.735, 0.505, 'Valid pixels between\nthe two dashed circles.', fontsize=11,
             linespacing=1.5)
    fig.text(0.735, 0.405, f'Annulus IoU:   {iou:.3f}\nAnnulus Dice:  {dice:.3f}',
             fontsize=12, linespacing=1.6, weight='bold')
    fig.text(0.735, 0.255, 'This example has a large\ndirection error; the orange\ncone is rotated relative\nto the cyan target.', fontsize=10,
             linespacing=1.6, color='#454545')
    fig.text(0.09, 0.065, 'Only valid pixels with 0.7 < radius < 3.3 arcsec enter these overlap scores.',
             fontsize=10)
    fig.text(0.09, 0.035, 'Background: saved asinh-scaled model input. Target: prescribed projected geometry. No retraining.',
             fontsize=9, color='#555555')
    for suffix in ('png', 'pdf'):
        fig.savefig(args.output / f'annulus_prediction.{suffix}', dpi=190, facecolor='white')
    plt.close(fig)
    report = dict(sample=args.sample, source_review=str(args.review.resolve()),
                  prediction=str(prediction_path.resolve()), branch='constrained_geometry',
                  pixel_scale_arcsec=scale, inner_radius_arcsec=0.7, outer_radius_arcsec=3.3,
                  aperture='valid & (radius > 0.7) & (radius < 3.3)',
                  evaluation_pixels=int(aperture.sum()), tp=tp, fp=fp, fn=fn, iou=iou, dice=dice)
    (args.output / 'metadata.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
