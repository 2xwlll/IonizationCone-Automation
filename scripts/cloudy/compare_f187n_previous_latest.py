"""Compare frozen earlier/latest models on the same latest F187N test inputs.

Only the earlier checkpoint needs fresh CPU inference. Latest predictions are
the original exported ARC arrays. No fitting, selection, or threshold changes.
"""
import argparse
import csv
import hashlib
import importlib.util
import json
import os
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def scores(pred, target, aperture):
    tp = int((pred & target & aperture).sum())
    fp = int((pred & ~target & aperture).sum())
    fn = int((~pred & target & aperture).sum())
    return dict(iou=tp / (tp + fp + fn) if tp + fp + fn else 1.,
                dice=2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 1.,
                predicted_area_fraction=float(pred[aperture].mean()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--previous', type=Path, required=True)
    parser.add_argument('--latest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    os.environ.setdefault('MPLCONFIGDIR', '/tmp/agn-f187n-comparison-mpl')
    import torch
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    torch.set_num_threads(2)

    old_manifest = read(args.previous / 'dataset/manifest.json')
    manifest = read(args.latest / 'dataset/manifest.json')
    for key in ('band', 'shape', 'projection', 'normalization', 'recipe_version', 'label'):
        if old_manifest[key] != manifest[key]:
            raise ValueError('Incompatible input/target convention: ' + key)
    if not np.allclose(old_manifest['matrix_arcsec'], manifest['matrix_arcsec']):
        raise ValueError('Input grids differ')
    old_seeds = {s['seed'] for s in old_manifest['samples']}
    new_seeds = {s['seed'] for s in manifest['samples']}
    if old_seeds & new_seeds:
        raise ValueError('Earlier and latest realization seeds overlap')
    old_hashes = {s['image_sha256'] for s in old_manifest['samples']}
    if old_hashes & {s['image_sha256'] for s in manifest['samples']}:
        raise ValueError('Earlier and latest input hashes overlap')

    old_dir = args.previous / 'run/training/model'
    cfg = read(old_dir / 'config.json')
    selection = read(old_dir / 'selection.json')
    epoch = selection['best_epoch']
    checkpoint = old_dir / f'epoch_{epoch:03d}.pth'
    source = args.previous / 'run/code/src/machine_learning/models/model_2d.py'
    if digest(source) != cfg['code_sha256']['src/machine_learning/models/model_2d.py']:
        raise ValueError('Earlier model source hash mismatch')
    spec = importlib.util.spec_from_file_location('f187n_previous_frozen_unet', source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model = module.UNet(in_channels=1, out_channels=1, features=cfg['features'])
    saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if saved['epoch'] != epoch:
        raise ValueError('Checkpoint epoch mismatch')
    model.load_state_dict(saved['model'])
    model.eval()

    valid_path = args.latest / 'dataset' / manifest['valid_file']
    valid = np.load(valid_path, allow_pickle=False).astype(bool)
    yy, xx = np.indices(valid.shape)
    east, north = np.einsum('ij,jkl->ikl', np.asarray(manifest['matrix_arcsec']),
                            [xx - 127.5, yy - 127.5])
    radius = np.hypot(east, north)
    aperture = valid & (radius > .7) & (radius < 3.3)
    training = args.latest / 'run/training'
    archives = {name: np.load(training / name / 'test_predictions.npz', allow_pickle=False)
                for name in ('pixel', 'geometry')}
    reports = {name: {r['id']: r for r in read(training / name / 'test_report.json')['samples']}
               for name in archives}
    latest_configs = {name: read(training / name / 'config.json') for name in archives}
    if any(c['prediction_threshold'] != cfg['prediction_threshold'] for c in latest_configs.values()):
        raise ValueError('Different prediction thresholds')
    rows, cache, previous_arrays, hashes = [], {}, {}, {}
    selected = sorted((s for s in manifest['samples'] if s['split'] == 'test'
                       and s['variant'] in ('full', 'cone_free')), key=lambda s: s['id'])
    if {s['id'] for s in selected} != set(reports['geometry']):
        raise ValueError('Latest exported test cases differ from selected manifest samples')
    for sample in selected:
        name = sample['id']
        for field in ('image', 'mask'):
            path = args.latest / 'dataset' / sample[field]
            hashes[str(path.resolve())] = digest(path)
            if hashes[str(path.resolve())] != sample[field + '_sha256']:
                raise ValueError('Latest input hash mismatch: ' + name)
        image = np.load(args.latest / 'dataset' / sample['image'], allow_pickle=False)
        target = np.load(args.latest / 'dataset' / sample['mask'], allow_pickle=False).astype(bool)
        with torch.inference_mode():
            probability = model(torch.from_numpy(image.astype(np.float32)[None, None])).sigmoid()[0, 0].numpy()
        if not np.isfinite(probability).all():
            raise ValueError('Nonfinite earlier-model probability')
        masks = dict(previous=probability > cfg['prediction_threshold'],
                     latest_pixel=archives['pixel'][name + '_mask'].astype(bool),
                     latest_constrained=archives['geometry'][name + '_cone_mask'].astype(bool))
        row = dict(id=name, seed=sample['seed'], cone_present=bool(target.any()))
        for branch, mask in masks.items():
            for metric, value in scores(mask, target, aperture).items():
                row[branch + '_' + metric] = value
        for model_name, branch in (('pixel', 'latest_pixel'), ('geometry', 'latest_constrained')):
            if abs(row[branch + '_iou'] - reports[model_name][name]['model_common_annulus']['iou']) > 1e-9:
                raise ValueError('Latest scores do not reproduce exported report: ' + name)
        rows.append(row)
        cache[name] = dict(image=image, target=target, masks=masks, row=row)
        previous_arrays[name + '_probability'] = probability
        print('Compared ' + name, flush=True)
    for archive in archives.values():
        archive.close()

    np.savez_compressed(args.output / 'previous_model_latest_test_predictions.npz', **previous_arrays)
    with (args.output / 'per_case.csv').open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    positives = [r for r in rows if r['cone_present']]
    branches = ('previous', 'latest_pixel', 'latest_constrained')
    means = {b: dict(positive_mean_iou=float(np.mean([r[b + '_iou'] for r in positives])),
                     positive_mean_dice=float(np.mean([r[b + '_dice'] for r in positives])),
                     negative_mean_predicted_area=float(np.mean([r[b + '_predicted_area_fraction']
                                                for r in rows if not r['cone_present']]))) for b in branches}
    figures = []
    for page in range((len(positives) + 3) // 4):
        cases = positives[page * 4:page * 4 + 4]
        fig, axes = plt.subplots(len(cases), 5, figsize=(14, 3.1 * len(cases)),
                                 layout='constrained', squeeze=False)
        for axs, row in zip(axes, cases):
            case = cache[row['id']]
            axs[0].imshow(case['image'], origin='lower', cmap='magma', interpolation='nearest')
            axs[0].set_title('Synthetic F187N: ' + row['id'], fontsize=10)
            axs[1].imshow(case['target'], origin='lower', cmap='gray', vmin=0, vmax=1, interpolation='nearest')
            axs[1].set_title('Geometric target', fontsize=10)
            for ax, branch, label in zip(axs[2:], branches,
                    ('Previous U-Net', 'Latest pixel-only U-Net', 'Latest constrained cone')):
                ax.imshow(case['masks'][branch], origin='lower', cmap='gray', vmin=0, vmax=1,
                          interpolation='nearest')
                ax.set_title(label + '\nAnnulus IoU = {:.3f}'.format(row[branch + '_iou']), fontsize=10)
            for ax in axs:
                ax.set_axis_off()
        name = f'comparison_{page + 1}.png'
        fig.savefig(args.output / name, dpi=150)
        plt.close(fig)
        figures.append(name)
    summary = dict(previous_run='859150', previous_checkpoint_epoch=epoch,
        latest_run='864818', positive_cases=len(positives), negative_cases=len(rows) - len(positives),
        means=means, figure_order='All latest positive test cases in ascending ID order; four per page, no performance ranking.',
        scope='Earlier validation-selected checkpoint evaluated locally on latest test inputs; latest masks are original ARC exports. '
        'No training, reselection, threshold tuning or label change. Scores use valid 0.7 < radius < 3.3 arcsec annulus.',
        limitations='Post-hoc shared-generator comparison on 12 already reviewed positive cases. Training realizations and '
        'checkpoint policies differ across runs, so differences do not isolate architecture effects. CPU inference may '
        'differ slightly from GPU. No independent real-galaxy validation.', figures=figures)
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    for p in (checkpoint, source, valid_path, args.previous / 'dataset/manifest.json',
              args.latest / 'dataset/manifest.json', old_dir / 'config.json', old_dir / 'selection.json',
              training / 'pixel/test_predictions.npz', training / 'geometry/test_predictions.npz'):
        hashes[str(p.resolve())] = digest(p)
    (args.output / 'provenance.json').write_text(json.dumps(dict(source_sha256=hashes,
        disjoint_realization_seeds=True, disjoint_input_hashes=True,
        latest_metrics_reproduced=True, previous_inference='CPU float32, eval mode, torch.inference_mode',
        threshold=cfg['prediction_threshold']), indent=2) + '\n')
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
