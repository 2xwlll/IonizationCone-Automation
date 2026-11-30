#!/usr/bin/env python3
"""Joint free-mask and projected-bicone experiment with validation-only stopping."""
import argparse
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ.setdefault('MPLCONFIGDIR', '/tmp/agn-f187n-geometry-mpl')
import numpy as np
import torch
from torch.utils.data import DataLoader
from src.machine_learning.models.cone_geometry import ConeGeometryUNet
from src.machine_learning.losses.cone_geometry import ConeGeometryLoss
from src.machine_learning.optimization import scaled_optimizer_step
from src.machine_learning.validation_stopping import ValidationStopping, balanced_mask_score
from src.machine_learning.segmentation_metrics import boundary_f1
from src.simple_utils.f187n_pilot_dataset import validate_manifest, select_samples, sha256, write_json
from src.simple_utils.f187n_geometry_targets import geometry_targets
from scripts.cloudy.train_f187n_pilot import PilotDataset, binary_scores, test_report
from scripts.cloudy.compare_real_synthetic_cones import sky_offsets, angle_error


def audit_training_labels(model, loaders):
    """Check the declared renderer against train/validation labels before fitting."""
    results = []
    for split in ('train', 'val'):
        ds = loaders[split].dataset
        for i, row in enumerate(ds.rows):
            if row['variant'] == 'cone_free': continue
            pa, width, radius = ds.exact_geometry_targets[i]
            decoded = {'axis_pa_rad': torch.tensor([pa], dtype=torch.float64),
                'full_opening_rad': torch.tensor([width], dtype=torch.float64),
                'radius_fraction': torch.tensor([radius], dtype=torch.float64),
                'presence_score': torch.ones(1), 'axis_valid': torch.ones(1, dtype=torch.bool)}
            mask = model.renderer.hard(decoded)[0, 0].numpy()
            truth = ds[i][1][0].numpy().astype(bool)
            mismatch = int((mask != truth).sum())
            if mismatch > 2: raise ValueError('Renderer/label mismatch: '+row['id']+' '+str(mismatch)+' pixels')
            results.append({'id': row['id'], 'split': split, 'mismatched_pixels': mismatch})
    return {'samples': results, 'maximum_mismatched_pixels': max(r['mismatched_pixels'] for r in results),
            'rule': 'Original majority supersampling and central pixels; permit at most two numerical boundary pixels. No held-out label audit is used to tune parameters.'}


class GeometryReportAdapter(torch.nn.Module):
    """Feed deterministic geometric masks into the unchanged common evaluator."""
    def __init__(self, model, threshold):
        super().__init__(); self.model = model; self.threshold = threshold; self.records = []

    def forward(self, x):
        output = self.model(x)
        if not all(torch.isfinite(v).all() for v in output.values()): raise RuntimeError('Nonfinite geometric test output')
        decoded = self.model.decode(output['raw_geometry'])
        mask = self.model.renderer.hard(decoded, self.threshold)
        probability = output['free_logits'].float().sigmoid()
        for i in range(len(x)):
            self.records.append({'free_probability': probability[i, 0].cpu().numpy(),
                'cone_mask': mask[i, 0].cpu().numpy(),
                'presence_score': float(decoded['presence_score'][i]),
                'axis_valid': bool(decoded['axis_valid'][i]),
                'axis_pa_mod180_deg': float(torch.rad2deg(decoded['axis_pa_rad'][i])),
                'projected_full_opening_deg': float(torch.rad2deg(decoded['full_opening_rad'][i])),
                'radius_fraction': float(decoded['radius_fraction'][i])})
        # These are rendered binary masks, not calibrated per-pixel probabilities.
        return torch.where(mask, 20., -20.)


def geometry_test_report(model, loader, dataset, manifest, device, cfg, output):
    adapter = GeometryReportAdapter(model, cfg['prediction_threshold'])
    report, previews = test_report(adapter, loader, dataset, manifest, device, cfg)
    expected = [r['id'] for r in loader.dataset.rows]
    if [r['id'] for r in report['samples']] != expected or len(adapter.records) != len(expected):
        raise ValueError('Geometric report requires a fixed ordered test loader')
    valid = np.load(dataset/'valid.npy', allow_pickle=False).astype(bool)
    east, north = sky_offsets(valid.shape, [127.5, 127.5], np.array(manifest['matrix_arcsec']))
    aperture = valid & (np.hypot(east, north) > .7) & (np.hypot(east, north) < 3.3)
    arrays = {}; direct = []; free_iou = []; presence = []
    by_mask = {'free': [], 'constrained': []}
    margin_rad = math.radians(cfg.get('off_angle_margin_deg', 3.))
    factor = model.renderer.image_size/2*model.renderer.pixel_scale_arcsec
    for i, (sample, record) in enumerate(zip(report['samples'], adapter.records)):
        image, target, _ = loader.dataset[i]
        truth = target[0].numpy().astype(bool)
        free = record['free_probability'] > cfg['prediction_threshold']
        detected = record['presence_score'] > cfg['prediction_threshold'] and record['axis_valid']
        predicted = {k: v for k, v in record.items() if k not in ('free_probability', 'cone_mask')}
        predicted.update(detected=detected, projected_radial_cutoff_arcsec=record['radius_fraction']*factor)
        sample['model_direct_geometry'] = predicted
        sample['model_free_common_annulus'] = binary_scores(free, truth, aperture)
        sample['model_free_full_stamp'] = binary_scores(free, truth, np.ones_like(valid))
        sample['model_free_boundary_f1_full_stamp'] = boundary_f1(free, truth, cfg['boundary_tolerance_pixels']) if sample['cone_present'] else None
        errors = {'axis_error_deg': None, 'full_opening_error_deg': None, 'radial_cutoff_error_arcsec': None}
        if sample['cone_present']:
            truth_params = loader.dataset.geometry_targets[i:i+1].to(device)
            off_angle = model.renderer.outside_opening(truth_params, margin_rad)[0, 0].cpu().numpy()
            outside = off_angle & ~truth & aperture
            inside = truth & aperture
            brightness = image[0].numpy()
            faint = inside & (brightness <= np.median(brightness[inside])) if inside.any() else inside
            diagnostics = {}
            for kind, pred in (('free', free), ('constrained', record['cone_mask'])):
                diagnostics[kind] = {
                    'off_angle_fp_rate': float(pred[outside].mean()) if outside.any() else None,
                    'in_cone_recall': float(pred[inside].mean()) if inside.any() else None,
                    'faint_in_cone_recall': float(pred[faint].mean()) if faint.any() else None,
                }
                by_mask[kind].append(diagnostics[kind])
            sample['angular_diagnostics'] = diagnostics
            free_iou.append(sample['model_free_common_annulus']['iou'])
            if detected:
                geometry = sample['target_geometry']
                errors = {'axis_error_deg': angle_error(record['axis_pa_mod180_deg'], geometry['axis_pa_east_of_north_deg']),
                    'full_opening_error_deg': abs(record['projected_full_opening_deg']-geometry['projected_full_opening_deg']),
                    'radial_cutoff_error_arcsec': abs(record['radius_fraction']-loader.dataset.exact_geometry_targets[i, 2])*factor}
                direct.append(errors)
        sample['model_direct_parameter_errors'] = errors
        presence.append((sample['cone_present'], record['presence_score'] > cfg['prediction_threshold']))
        arrays[sample['id']+'_free_probability'] = record['free_probability']
        arrays[sample['id']+'_cone_mask'] = record['cone_mask'].astype(np.uint8)
    report.update(model_kind='joint_cone_geometry_unet_v1',
        direct_geometry_positive_count=len(direct),
        positive_mean_free_mask_annulus_iou=float(np.mean(free_iou)),
        positive_mean_free_boundary_f1_full_stamp=float(np.mean([s['model_free_boundary_f1_full_stamp'] for s in report['samples'] if s['cone_present']])),
        invalid_axis_count=sum(not r['axis_valid'] for r in adapter.records),
        presence_confusion={name: sum(a == truth and b == pred for a, b in presence)
            for name, truth, pred in [('tp', True, True), ('fn', True, False), ('fp', False, True), ('tn', False, False)]},
        primary_representation='Hard projected bicone, gated by modeled cone-presence score and valid axis',
        geometry_definition='Undirected sky PA east of north, PROJECTED full opening, circular radial cutoff; fixed nucleus. No intrinsic opening/inclination inference.',
        free_mask_role='Jointly trained auxiliary pixel mask; compare separately with the independent pixel-only baseline.',
        direct_parameter_method='Continuous head errors on detected positives only, with coverage count; failures remain undefined. Primary model_angle_errors retain the same 3-degree mask fit used for the pixel baseline.')
    for key in ('axis_error_deg', 'full_opening_error_deg', 'radial_cutoff_error_arcsec'):
        report['positive_mean_direct_'+key] = float(np.mean([r[key] for r in direct])) if direct else None
    averages = {}
    for kind, rows in by_mask.items():
        averages[kind] = {}
        for metric in ('off_angle_fp_rate', 'in_cone_recall', 'faint_in_cone_recall'):
            values = [row[metric] for row in rows if row[metric] is not None]
            averages[kind][metric] = float(np.mean(values)) if values else None
    report['positive_angular_diagnostics'] = {
        'method': 'Per-case mean in valid 0.7–3.3 arcsec. Off-angle FP rate is over labeled '
                  'background outside both lobes plus margin. Faint pixels are at or below '
                  'the median input brightness within the labeled cone in that annulus.',
        'margin_deg': math.degrees(margin_rad),
        'mean': averages,
    }
    report['method'] += ' Geometric model logits supplied to the common evaluator encode binary rendered masks; they are not pixel confidence estimates.'
    write_json(output/'test_report.json', report)
    np.savez_compressed(output/'test_predictions.npz', **arrays)
    save_joint_previews(output/'test_predictions.png', previews, adapter.records, cfg['prediction_threshold'])
    return report


def save_joint_previews(path, previews, records, threshold):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(len(previews), 4, figsize=(12, 3*len(previews)), squeeze=False)
    for axs, (name, image, truth, cone), record in zip(axes, previews, records):
        for ax, layer, title in zip(axs, (image, truth, record['free_probability'] > threshold, cone),
                                    ('Input (asinh)', 'Target', 'Joint free mask', 'Constrained cone')):
            kwargs = {'cmap': 'magma'} if title.startswith('Input') else {'cmap': 'gray', 'vmin': 0, 'vmax': 1}
            ax.imshow(layer, origin='lower', **kwargs); ax.set_axis_off(); ax.set_title(name+' / '+title, fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--config', type=Path, default=ROOT/'configs/cloudy/train_f187n_geometry_v1.json')
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    parser.add_argument('--epochs', type=int)
    parser.add_argument('--smoke-test', action='store_true')
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text()); stopping = ValidationStopping(cfg)
    loss_versions = ('f187n_joint_geometry_v1', 'f187n_joint_geometry_off_angle_v2')
    if cfg['loss'] not in loss_versions or cfg['variant'] != 'full':
        raise ValueError('Use an explicit full-image geometry config')
    has_margin = cfg.get('off_angle_margin_deg') is not None
    if has_margin != (cfg['loss'] == loss_versions[1]):
        raise ValueError('Declare an off-angle margin only for the off-angle loss')
    epochs = args.epochs if args.epochs is not None else cfg['epochs']
    if epochs < 1 or cfg['batch_size'] < 2 or not 0 < cfg['prediction_threshold'] < 1 or cfg['max_grad_norm'] <= 0:
        raise ValueError('Invalid geometry training settings')
    dataset = args.dataset.resolve(); manifest = validate_manifest(dataset)
    plan = json.loads((dataset/'plan.json').read_text())
    if sha256(dataset/'plan.json') != manifest['plan_sha256']: raise ValueError('Dataset plan changed')
    random.seed(cfg['seed']); np.random.seed(cfg['seed']); torch.manual_seed(cfg['seed'])
    torch.set_num_threads(cfg['cpu_threads']); torch.backends.cudnn.benchmark = False; torch.backends.cudnn.deterministic = True
    loaders = {}
    for split in ('train', 'val', 'test'):
        ds = PilotDataset(dataset, select_samples(manifest, split, 'full'))
        ds.exact_geometry_targets = geometry_targets(plan, ds.rows, cfg['geometry'])
        ds.geometry_targets = torch.tensor(ds.exact_geometry_targets, dtype=torch.float32)
        loaders[split] = DataLoader(ds, batch_size=cfg['batch_size'], shuffle=split == 'train', num_workers=0,
                                   generator=torch.Generator().manual_seed(cfg['seed']))
    model = ConeGeometryUNet(manifest['matrix_arcsec'], features=cfg['features'], geometry=cfg['geometry'])
    cfg = dict(cfg, image_size=256, matrix_arcsec=manifest['matrix_arcsec'],
        pixel_scale_arcsec=manifest['pixel_scale_arcsec'], fixed_center_xy=[127.5,127.5],
        projected_radius_fraction_unit='image half-width; multiply by 128 * pixel_scale_arcsec for radial cutoff in arcsec')
    audit = audit_training_labels(model, loaders)
    if args.device == 'cuda' and not torch.cuda.is_available(): raise RuntimeError('Allocated CUDA GPU required; no fallback')
    model.to(args.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg['learning_rate'])
    loss_fn = ConeGeometryLoss(cfg['geometry_loss_weights'], cfg['bce_weight'], cfg['dice_weight'],
                               cfg['pos_weight'], cfg.get('off_angle_margin_deg')).to(args.device)
    amp = bool(cfg['mixed_precision'] and args.device == 'cuda'); scaler = torch.amp.GradScaler('cuda', enabled=amp)
    args.output.mkdir(parents=True, exist_ok=False)
    paths = [Path(__file__), ROOT/'src/machine_learning/models/model_2d.py', ROOT/'src/machine_learning/models/cone_geometry.py',
        ROOT/'src/machine_learning/losses/cone_geometry.py', ROOT/'src/machine_learning/losses/f187n.py',
        ROOT/'src/machine_learning/optimization.py', ROOT/'src/machine_learning/validation_stopping.py',
        ROOT/'src/machine_learning/segmentation_metrics.py',
        ROOT/'src/simple_utils/f187n_geometry_targets.py', ROOT/'src/simple_utils/f187n_pilot_dataset.py',
        ROOT/'scripts/cloudy/train_f187n_pilot.py']
    write_json(args.output/'config.json', dict(cfg, epochs=epochs, device=args.device, dataset=str(dataset),
        model_kind='joint_cone_geometry_unet_v1', smoke_test=args.smoke_test, mixed_precision_used=amp,
        parameters=sum(p.numel() for p in model.parameters()), dataset_manifest_sha256=sha256(dataset/'manifest.json'),
        packages={p: version(p) for p in ('torch', 'numpy', 'scipy', 'matplotlib')},
        code_sha256={str(p.relative_to(ROOT)): sha256(p) for p in paths},
        parameter_order=['modeled cone presence', 'cos(2 PA)', 'sin(2 PA)', 'projected FULL opening', 'projected radius fraction'],
        split_counts={s: {'images': len(l.dataset), 'cone_free': sum(r['variant']=='cone_free' for r in l.dataset.rows)} for s, l in loaders.items()}))
    write_json(args.output/'target_roundtrip.json', audit)
    if args.smoke_test:
        ds = loaders['train'].dataset
        indices = [next(i for i,r in enumerate(ds.rows) if r['variant']=='full'), next(i for i,r in enumerate(ds.rows) if r['variant']=='cone_free')]
        indices += [i for i in range(len(ds)) if i not in indices][:max(0,cfg['batch_size']-2)]
        x=torch.stack([ds[i][0] for i in indices]).to(args.device); y=torch.stack([ds[i][1] for i in indices]).to(args.device)
        params=ds.geometry_targets[indices].to(args.device)
        for attempt in range(9):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=args.device,dtype=torch.float16,enabled=amp): output=model(x)
            loss=loss_fn(output,y,params,model)
            if not torch.isfinite(loss) or not all(torch.isfinite(v).all() for v in output.values()): raise RuntimeError('Nonfinite geometry smoke output')
            scaler.scale(loss).backward(); update=scaled_optimizer_step(model,optimizer,scaler,cfg['max_grad_norm'])
            if update['updated']: break
        else: raise RuntimeError('Persistent geometry smoke gradient overflow')
        write_json(args.output/'smoke.json', dict(update, mixed_precision_used=amp, input_shape=list(x.shape), overflow_attempts=attempt,
            meaning='Computation check only; no accuracy claim'))
        print('Geometry positive/negative optimizer smoke check passed.', flush=True); return
    history=[]; total_updates=skips=consecutive=0
    for epoch in range(1,epochs+1):
        stats={'epoch':epoch}; epoch_updates=0
        for split in ('train','val'):
            model.train(split=='train'); total=count=positive_count=negative_count=0
            dice_sum=negative_sum=free_dice_sum=0.
            for batch,(x,y,indices) in enumerate(loaders[split],1):
                x,y=x.to(args.device),y.to(args.device); params=loaders[split].dataset.geometry_targets[indices].to(args.device)
                optimizer.zero_grad(set_to_none=True)
                with torch.set_grad_enabled(split=='train'):
                    with torch.autocast(device_type=args.device,dtype=torch.float16,enabled=amp): output=model(x)
                    loss=loss_fn(output,y,params,model)
                    if not torch.isfinite(loss) or not all(torch.isfinite(v).all() for v in output.values()): raise RuntimeError('Nonfinite joint geometry output/loss')
                    if split=='train':
                        scaler.scale(loss).backward(); update=scaled_optimizer_step(model,optimizer,scaler,cfg['max_grad_norm'])
                        if update['updated']: total_updates+=1; epoch_updates+=1; consecutive=0
                        else:
                            skips+=1; consecutive+=1
                            event=dict(update,epoch=epoch,batch=batch,samples=[loaders[split].dataset.rows[i]['id'] for i in indices.tolist()])
                            with (args.output/'overflow_events.jsonl').open('a') as stream: stream.write(json.dumps(event)+'\n')
                            print(json.dumps(dict(event,event='fp16_overflow_skipped')),flush=True)
                            if consecutive>=8: raise RuntimeError('8 consecutive geometry gradient overflows')
                with torch.no_grad():
                    pred=model.renderer.hard(model.decode(output['raw_geometry'].detach()),cfg['prediction_threshold']).float()
                    free=(output['free_logits'].detach().sigmoid()>cfg['prediction_threshold']).float()
                    positive=y.sum((1,2,3))>0
                    dice=(2*(pred*y).sum((1,2,3))+1e-6)/(pred.sum((1,2,3))+y.sum((1,2,3))+1e-6)
                    free_dice=(2*(free*y).sum((1,2,3))+1e-6)/(free.sum((1,2,3))+y.sum((1,2,3))+1e-6)
                    dice_sum+=float(dice[positive].sum()); free_dice_sum+=float(free_dice[positive].sum())
                    negative_sum+=float(pred.mean((1,2,3))[~positive].sum())
                    positive_count+=int(positive.sum()); negative_count+=int((~positive).sum())
                total+=float(loss.detach())*len(x); count+=len(x)
            stats.update({split+'_loss':total/count,split+'_positive_dice':dice_sum/positive_count,
                split+'_negative_fp_area_fraction':negative_sum/negative_count,split+'_free_positive_dice':free_dice_sum/positive_count})
        if not epoch_updates: raise RuntimeError('No successful geometry updates in epoch')
        stats['val_balanced_mask_score']=balanced_mask_score(stats['val_positive_dice'],stats['val_negative_fp_area_fraction'])
        stopping.update(stats,epoch)
        stats.update(optimizer_updates=epoch_updates,cumulative_optimizer_updates=total_updates,cumulative_overflow_skips=skips,
                     loss_scale=float(scaler.get_scale()),selection_value=stats[stopping.metric],stale_validation_epochs=stopping.stale_epochs)
        history.append(stats)
        temporary=args.output/'checkpoint.pending.pth'; path=args.output/('epoch_%03d.pth'%epoch)
        torch.save({'model':model.state_dict(),'optimizer':optimizer.state_dict(),'scaler':scaler.state_dict(),
                    'epoch':epoch,'config':cfg,'history':history},temporary); temporary.replace(path)
        write_json(args.output/('epoch_%03d.json'%epoch),stats); print(json.dumps(stats),flush=True)
        if stopping.should_stop:
            print(json.dumps(dict(event='validation_early_stopping',**stopping.state())),flush=True); break
    saved=torch.load(args.output/('epoch_%03d.pth'%stopping.best_epoch),map_location=args.device,weights_only=True)
    model.load_state_dict(saved['model']); model.eval()
    write_json(args.output/'selection.json',{'best_epoch':stopping.best_epoch,'criterion':stopping.mode+' '+stopping.metric+'; test assessed only after selection',
        'validation_stopping':dict(stopping.state(),stopped_early=len(history)<epochs,epoch_cap=epochs)})
    geometry_test_report(model,loaders['test'],dataset,manifest,args.device,cfg,args.output)
    print('Completed joint geometry pilot; test report: '+str(args.output/'test_report.json'),flush=True)


if __name__=='__main__': main()
