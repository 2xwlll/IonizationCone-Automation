#!/usr/bin/env python3
"""Freeze fresh grouped F187N generation and a pixel/geometry GPU comparison.

Standard library only, Python 3.6-compatible for ARC login nodes. Existing
scientific inputs/environment are copied/reused; old runs are read-only.
"""
import argparse
import datetime
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.maintenance.launch_f187n_pipeline import snapshot, verify_snapshot, digest, save, job_id
from scripts.maintenance.retry_f187n_training import check_inactive


def prepare(source, target, groups=None, epochs=None, protocol_config=None):
    original = verify_snapshot(source)
    policy = json.loads((protocol_config or ROOT/'configs/cloudy/f187n_geometry_comparison_v1.json').read_text())
    if policy.get('schema') != 'f187n_geometry_comparison_v1': raise ValueError('Unknown comparison protocol')
    recipe_source = ROOT / policy.get('dataset_config', 'configs/cloudy/f187n_dataset_pilot_v3.json')
    recipe = json.loads(recipe_source.read_text())
    count = policy.get('groups', recipe['groups']) if groups is None else groups
    if count < 3 or (epochs is not None and epochs < 1): raise ValueError('Require groups >= 3 and epochs >= 1')
    for key in ('split_seed', 'parameter_seed', 'first_realization_seed'):
        recipe[key] = policy.setdefault(key, recipe[key])
    cpus = policy.get('generation_cpus', 1)
    if type(cpus) is not int or cpus < 1:
        raise ValueError('Generation CPU count must be a positive integer')
    prior = json.loads((source/'training/model/config.json').read_text())
    old_dataset = Path(prior['dataset']).resolve()
    if digest(old_dataset/'manifest.json') != prior['dataset_manifest_sha256']:
        raise ValueError('Original population manifest changed')
    old_manifest = json.loads((old_dataset/'manifest.json').read_text())
    if old_manifest.get('band') != 'F187N' or old_manifest.get('projection') != 'circular_cone_envelope_v2':
        raise ValueError('Source must be the explicit corrected F187N pipeline')
    if digest(old_dataset/'plan.json') != old_manifest['plan_sha256']:
        raise ValueError('Original population plan changed')
    old_plan = json.loads((old_dataset/'plan.json').read_text())
    old_seeds = {g['seed'] for g in old_plan['groups']}
    new_seeds = set(range(policy['first_realization_seed'], policy['first_realization_seed']+count))
    if old_seeds.intersection(new_seeds): raise ValueError('New realization seeds overlap the inspected population')
    if policy['parameter_seed'] == old_plan['settings']['parameter_seed']:
        raise ValueError('Use a new physical-parameter sampling seed')
    pixel = json.loads((ROOT/policy['pixel_train_config']).read_text())
    geometry = json.loads((ROOT/policy['geometry_train_config']).read_text())
    for key in ('features','batch_size','learning_rate','seed','mixed_precision','bce_weight','dice_weight','pos_weight',
                'prediction_threshold','selection_metric','early_stopping','boundary_tolerance_pixels'):
        if pixel[key] != geometry[key]: raise ValueError('Comparison changes a shared setting: '+key)
    cap = pixel['epochs'] if epochs is None else epochs
    if epochs is None and geometry['epochs'] != cap: raise ValueError('Comparison epoch caps differ')
    settings = snapshot(target, Path(original['environment']), count, cap, 'full', False,
                        scientific_root=source/'code', training_settings=pixel)
    dataset_path = target/'code/configs/cloudy/f187n_dataset_launch.json'
    recipe['groups'] = count
    save(dataset_path, recipe)
    geometry.update(epochs=cap, variant='full')
    save(target/'code/configs/cloudy/f187n_geometry_train_launch.json', geometry)
    policy.update(groups=count, epochs=cap, source_run=str(source), source_snapshot_sha256=digest(source/'snapshot.json'),
                  original_dataset_manifest_sha256=prior['dataset_manifest_sha256'],
                  excluded_realization_seeds=sorted(old_seeds))
    save(target/'code/configs/cloudy/f187n_comparison_launch.json', policy)
    for name in ('f187n_dataset_launch.json', 'f187n_geometry_train_launch.json', 'f187n_comparison_launch.json'):
        relative = 'code/configs/cloudy/'+name
        settings['sha256'][relative] = digest(target/relative)
    settings['comparison'] = policy
    settings['scope'] = policy['scope']
    save(target/'snapshot.json', settings)
    verify_snapshot(target)
    return settings


def commands(target, generation_id=None, generation_cpus=1):
    common = ['sbatch', '--parsable', '--export=ALL', '--chdir='+str(target/'code')]
    generation = common+['--cpus-per-task='+str(generation_cpus), '--output='+str(target/'logs/generate-%j.log'),
                         str(target/'code/scripts/slurm/generate_f187n.slurm')]
    comparison = common+['--dependency=afterok:'+str(generation_id or 'GENERATION_JOB_ID'), '--kill-on-invalid-dep=yes',
        '--output='+str(target/'logs/compare-%j.log'), str(target/'code/scripts/slurm/compare_f187n_geometry.slurm')]
    return generation, comparison


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-run', type=Path, required=True)
    parser.add_argument('--run-root', type=Path, required=True)
    parser.add_argument('--groups', type=int)
    parser.add_argument('--epochs', type=int)
    parser.add_argument('--protocol-config', type=Path, help='Explicit protocol override, e.g. separate development-test seeds')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--submit-prepared', action='store_true')
    args = parser.parse_args()
    source, target = args.source_run.resolve(), args.run_root.resolve()
    if source == target: raise ValueError('Choose a fresh comparison directory')
    if not args.dry_run:
        if shutil.which('sbatch') is None: raise RuntimeError('sbatch unavailable; use --dry-run locally')
        check_inactive(source)
    if args.submit_prepared:
        if args.groups is not None or args.epochs is not None or args.protocol_config is not None: parser.error('Prepared run retains its frozen protocol settings')
        settings = verify_snapshot(target)
        if settings['comparison']['source_run'] != str(source): raise ValueError('Prepared comparison belongs to another source')
        if list((target/'submissions').glob('*.json')): raise RuntimeError('Submission already attempted; preserve it and use a fresh directory')
    else: settings = prepare(source, target, args.groups, args.epochs, args.protocol_config)
    if digest(source/'snapshot.json') != settings['comparison']['source_snapshot_sha256']:
        raise ValueError('Original snapshot metadata changed')
    generation_cpus = settings['comparison'].get('generation_cpus', 1)
    generation, comparison = commands(target, generation_cpus=generation_cpus)
    state = {'status': 'prepared_only', 'commands': [generation, comparison], 'run_root': str(target),
             'groups': settings['groups'], 'epochs_cap': settings['epochs'], 'fresh_seeds': settings['comparison']['first_realization_seed']}
    if not args.dry_run:
        lock = target/'.submission.lock'; lock.mkdir()
        stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
        record = target/'submissions'/(stamp+'.json')
        env = os.environ.copy()
        env.update(AGN_ENV_PREFIX=settings['environment'], AGN_SNAPSHOT_ROOT=str(target),
            AGN_DATASET=str(target/'dataset'), AGN_DATASET_CONFIG=str(target/'code/configs/cloudy/f187n_dataset_launch.json'),
            AGN_RESUME_GENERATION='0')
        try:
            state['status']='submitting'; save(record, state)
            state['generation_job']=job_id(subprocess.check_output(generation, env=env, universal_newlines=True))
            state['status']='generation_submitted'; save(record, state)
            _, comparison=commands(target,state['generation_job'],generation_cpus); state['commands'][1]=comparison
            state['training_job']=job_id(subprocess.check_output(comparison, env=env, universal_newlines=True))
            state['status']='submitted'; save(record, state)
        except Exception as exc:
            state.update(status='submission_failed',error=str(exc)); save(record,state); raise
        finally: lock.rmdir()
    print(json.dumps(state,indent=2))
    print('Logs: '+str(target/'logs'))
    print('Review archive after successful completion: '+str(target/'review.tar.gz'))


if __name__=='__main__': main()
