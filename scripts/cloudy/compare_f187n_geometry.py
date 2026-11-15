#!/usr/bin/env python3
"""Review the two frozen, validation-selected models on the same held-out cases.

No fitting, threshold selection or checkpoint reselection occurs here. The
paired comparison retains original metrics and separately labels direct
parameter errors versus the shared mask-fitting estimator.
"""
import argparse
import csv
import html
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ.setdefault('MPLCONFIGDIR', '/tmp/agn-f187n-comparison-mpl')
import numpy as np
from src.simple_utils.f187n_pilot_dataset import sha256, write_json

SHARED = ('features','batch_size','learning_rate','seed','mixed_precision','bce_weight','dice_weight','pos_weight',
          'prediction_threshold','selection_metric','early_stopping','boundary_tolerance_pixels','epochs')


def validate_protocol(configs, reports):
    a, b = configs['pixel'], configs['geometry']
    if a['dataset_manifest_sha256'] != b['dataset_manifest_sha256']:
        raise ValueError('Models were fitted to different dataset manifests')
    for key in SHARED:
        if a[key] != b[key]: raise ValueError('Comparison changes a shared training setting: '+key)
    ids = [s['id'] for s in reports['pixel']['samples']]
    if len(ids) != len(set(ids)) or ids != [s['id'] for s in reports['geometry']['samples']]:
        raise ValueError('Models were evaluated on different or duplicated cases')
    for x, y in zip(reports['pixel']['samples'], reports['geometry']['samples']):
        for key in ('group','cone_present','target_geometry','variant','split'):
            if x[key] != y[key]: raise ValueError('Comparison target mismatch: '+key)
    return ids


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-root',type=Path,required=True)
    args=parser.parse_args(); root=args.run_root.resolve()
    configs={name:json.loads((root/'training'/name/'config.json').read_text()) for name in ('pixel','geometry')}
    reports={name:json.loads((root/'training'/name/'test_report.json').read_text()) for name in configs}
    ids=validate_protocol(configs,reports)
    dataset=Path(configs['pixel']['dataset'])
    if sha256(dataset/'manifest.json')!=configs['pixel']['dataset_manifest_sha256']:
        raise ValueError('Comparison dataset manifest changed')
    manifest=json.loads((dataset/'manifest.json').read_text()); metadata={s['id']:s for s in manifest['samples']}
    expected={s['id'] for s in manifest['samples'] if s['split']=='test' and s['variant'] in ('full','cone_free')}
    if set(ids)!=expected: raise ValueError('Comparison does not cover the selected test split')
    output=root/'comparison'; output.mkdir(exist_ok=False); cases=output/'cases'; cases.mkdir()
    selection={name:json.loads((root/'training'/name/'selection.json').read_text()) for name in configs}
    arrays={name:np.load(root/'training'/name/'test_predictions.npz',allow_pickle=False) for name in configs}
    rows=[]
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for pixel, geometry in zip(reports['pixel']['samples'],reports['geometry']['samples']):
        name=pixel['id']; pos=pixel['cone_present']
        rows.append({'id':name,'group':pixel['group'],'cone_present':pos,
            'pixel_iou':pixel['model_common_annulus']['iou'] if pos else None,
            'joint_free_iou':geometry['model_free_common_annulus']['iou'] if pos else None,
            'joint_cone_iou':geometry['model_common_annulus']['iou'] if pos else None,
            'pixel_boundary_f1':pixel['model_boundary_f1_full_stamp'],
            'joint_free_boundary_f1':geometry['model_free_boundary_f1_full_stamp'],
            'joint_cone_boundary_f1':geometry['model_boundary_f1_full_stamp'],
            'pixel_negative_area':pixel['model_common_annulus']['predicted_area_fraction'] if not pos else None,
            'joint_cone_negative_area':geometry['model_common_annulus']['predicted_area_fraction'] if not pos else None,
            'cone_minus_pixel_iou':geometry['model_common_annulus']['iou']-pixel['model_common_annulus']['iou'] if pos else None,
            'modeled_presence_score':geometry['model_direct_geometry']['presence_score'],
            'direct_axis_error_deg':geometry['model_direct_parameter_errors']['axis_error_deg'],
            'direct_full_opening_error_deg':geometry['model_direct_parameter_errors']['full_opening_error_deg']})
        row=metadata[name]; image=np.load(dataset/row['image'],allow_pickle=False)
        truth=np.load(dataset/row['mask'],allow_pickle=False)
        masks=[arrays['pixel'][name+'_mask'], arrays['geometry'][name+'_free_probability']>configs['pixel']['prediction_threshold'],
               arrays['geometry'][name+'_cone_mask']]
        fig,axes=plt.subplots(1,5,figsize=(15,3.5),constrained_layout=True)
        for ax,layer,title in zip(axes,[image,truth]+masks,['Input (asinh)','Nominal target','Pixel-only model','Joint free mask','Constrained bicone']):
            kwargs={'cmap':'magma'} if title.startswith('Input') else {'cmap':'gray','vmin':0,'vmax':1}
            ax.imshow(layer,origin='lower',**kwargs);ax.set_axis_off();ax.set_title(title,fontsize=10)
        subtitle=('IoU pixel {:.3f} / joint free {:.3f} / cone {:.3f}'.format(rows[-1]['pixel_iou'],rows[-1]['joint_free_iou'],rows[-1]['joint_cone_iou'])
                  if pos else 'Paired cone-removal control: target is empty')
        fig.suptitle(name+' | '+subtitle,fontsize=12)
        fig.savefig(cases/(name+'.png'),dpi=110);plt.close(fig)
    with (output/'per_case.csv').open('x',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    positive=[r for r in rows if r['cone_present']]
    summary={'schema':'f187n_geometry_comparison_results_v1','dataset_manifest_sha256':configs['pixel']['dataset_manifest_sha256'],
        'test_ids':ids,'positive_realizations':len(positive),'negative_controls':len(rows)-len(positive),
        'selection':selection,'parameter_counts':{name:configs[name]['parameters'] for name in configs},
        'models':{name:{k:v for k,v in report.items() if k!='samples'} for name,report in reports.items()},
        'paired_mean_iou_delta':float(np.mean([r['cone_minus_pixel_iou'] for r in positive])),
        'cone_iou_wins':sum(r['cone_minus_pixel_iou']>0 for r in positive),
        'cone_iou_losses':sum(r['cone_minus_pixel_iou']<0 for r in positive),
        'cone_iou_ties':sum(r['cone_minus_pixel_iou']==0 for r in positive),
        'protocol':'Same input/split, initial shared backbone weights, optimizer, epoch cap, threshold and validation policy. Joint model adds a small head, a geometric prior and parameter/mask supervision; not a pure parameter-count or single-loss-term ablation.',
        'limitations':manifest['validation_scope']+'; one initialization seed, small test cohort, conditional angle errors with coverage counts. Shape regularity alone does not validate geometry or physical realism.'}
    write_json(output/'summary.json',summary)
    fig,axes=plt.subplots(1,3,figsize=(13,3.8),constrained_layout=True)
    labels=['Pixel only','Joint free','Joint cone'];colors=['#3569a3','#8f62b0','#dd7a2c']
    for ax,keys,title in [(axes[0],['pixel_iou','joint_free_iou','joint_cone_iou'],'Mean positive IoU (common annulus)'),
                          (axes[1],['pixel_boundary_f1','joint_free_boundary_f1','joint_cone_boundary_f1'],'Mean positive boundary F1 (full stamp)')]:
        ax.bar(labels,[np.mean([r[key] for r in positive]) for key in keys],color=colors)
        ax.set(ylim=(0,1),title=title);ax.tick_params(axis='x',labelrotation=15)
    axes[2].axhline(0,color='gray',lw=1)
    axes[2].scatter(range(len(positive)),[r['cone_minus_pixel_iou'] for r in positive],color=colors[2])
    axes[2].set(title='Per-case cone minus pixel IoU',xlabel='Held-out positive case',ylabel='IoU difference')
    fig.suptitle('Fixed, validation-selected models; no test-based tuning')
    fig.savefig(output/'comparison.png',dpi=140);plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(13,3.8),constrained_layout=True)
    for name,color in [('pixel',colors[0]),('geometry',colors[2])]:
        history=[json.loads(p.read_text()) for p in sorted((root/'training'/name).glob('epoch_*.json'))]
        for ax,key,title in zip(axes,['val_positive_dice','val_negative_fp_area_fraction','val_balanced_mask_score'],
                                ['Validation positive Dice','Validation negative predicted area','Validation selection score']):
            ax.plot([r['epoch'] for r in history],[r[key] for r in history],color=color,label=name)
            ax.axvline(selection[name]['best_epoch'],color=color,ls=':',lw=1)
            ax.set(xlabel='Epoch',title=title);ax.grid(alpha=.2)
    axes[0].legend();fig.suptitle('Common validation policy; dotted lines mark selected epochs')
    fig.savefig(output/'learning_curves.png',dpi=140);plt.close(fig)
    entries=''.join('<article><h3>{0}</h3><a href="cases/{0}.png"><img loading="lazy" src="cases/{0}.png"></a></article>'.format(html.escape(name)) for name in ids)
    (output/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>F187N geometry comparison</title>'
        '<style>body{font:16px system-ui;max-width:1400px;margin:2rem auto;padding:1rem}img{width:100%;height:auto}article{margin:2rem 0}</style>'
        '<h1>Pixel masks and constrained projected geometry</h1><p>Same held-out realizations, fixed threshold and validation-selected checkpoints. '
        'The joint model adds parameter supervision and a shape prior. This is a shared-generator pilot, not real-galaxy validation.</p>'
        '<p><a href="summary.json">Summary</a> · <a href="per_case.csv">Per-case measurements</a></p>'
        '<img src="comparison.png"><img src="learning_curves.png">'+entries)
    for archive in arrays.values(): archive.close()
    print('Saved paired geometry comparison: '+str(output),flush=True)


if __name__=='__main__':main()
