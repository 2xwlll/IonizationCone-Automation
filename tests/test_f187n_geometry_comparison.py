import contextlib
import copy
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np

from scripts.maintenance import launch_f187n_geometry_comparison as launcher
from scripts.maintenance.launch_f187n_pipeline import INPUTS, digest, verify_snapshot
from scripts.cloudy.compare_f187n_geometry import validate_protocol, SHARED
from src.simple_utils.f187n_geometry_targets import geometry_targets
from src.simple_utils.cone_geometry import resolve_cone_geometry
from src.machine_learning.models.cone_geometry import DEFAULT_GEOMETRY


class GeometryTargetTests(unittest.TestCase):
    def fixture(self):
        cfg={'spatial_pixels':256,'oversample':3,'geometry':{
            'projection':'circular_cone_envelope_v2','inclination_convention':'from_sky_plane_positive_axis_receding',
            'opening_half_angle_deg':30.,'inclination_deg':25.,'position_angle_east_of_north_deg':179.,'radius_fraction':.7}}
        geometry=resolve_cone_geometry(cfg['geometry'])
        return {'groups':[{'id':'g','configuration':cfg,'geometry':geometry}]},[
            {'group':'g','variant':'full','geometry':geometry}, {'group':'g','variant':'cone_free','geometry':None}]

    def test_uses_projected_full_angle_and_leaves_negative_geometry_undefined(self):
        plan,rows=self.fixture(); values=geometry_targets(plan,rows,DEFAULT_GEOMETRY)
        self.assertAlmostEqual(np.rad2deg(values[0,0]),179.)
        self.assertGreater(np.rad2deg(values[0,1]),60.)  # Not the intrinsic full opening.
        self.assertEqual(values[0,2],.7)
        self.assertTrue(np.isnan(values[1]).all())

    def test_rejects_convention_mismatch_and_out_of_bounds_truth(self):
        plan,rows=self.fixture();rows=copy.deepcopy(rows);rows[0]['geometry']['projected_full_opening_deg']=30.
        with self.assertRaisesRegex(ValueError,'conventions'): geometry_targets(plan,rows,DEFAULT_GEOMETRY)
        plan,rows=self.fixture(); config=dict(DEFAULT_GEOMETRY,radius_fraction_bounds=[.8,.95])
        with self.assertRaisesRegex(ValueError,'outside head bounds'): geometry_targets(plan,rows,config)


class ComparisonWorkflowTests(unittest.TestCase):
    def fixture(self,root):
        source=root/'source';dataset=root/'original_dataset';env=root/'env'
        (env/'bin').mkdir(parents=True);(env/'bin/python').write_text('placeholder')
        dataset.mkdir()
        (dataset/'plan.json').write_text(json.dumps({'settings':{'parameter_seed':732},'groups':[{'seed':41000},{'seed':41001}]}))
        (dataset/'manifest.json').write_text(json.dumps({'band':'F187N','projection':'circular_cone_envelope_v2',
            'plan_sha256':digest(dataset/'plan.json')}))
        for name in INPUTS:
            p=source/'code'/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(b'original frozen scientific input')
        (source/'training/model').mkdir(parents=True)
        (source/'training/model/config.json').write_text(json.dumps({'dataset':str(dataset),'dataset_manifest_sha256':digest(dataset/'manifest.json')}))
        (source/'snapshot.json').write_text(json.dumps({'environment':str(env),'groups':64,
            'sha256':{str(p.relative_to(source)):digest(p) for p in (source/'code').rglob('*') if p.is_file()}}))
        (source/'submissions').mkdir()
        return source,dataset

    def test_fresh_snapshot_and_dependency_submission_preserve_original_population(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);source,dataset=self.fixture(root);target=root/'comparison'
            before=digest(source/'snapshot.json')
            args=['launcher','--source-run',str(source),'--run-root',str(target),'--groups','3','--epochs','1']
            with patch('sys.argv',args),patch.object(launcher.shutil,'which',return_value='/bin/sbatch'), \
                    patch.object(launcher.subprocess,'check_output',side_effect=['100\n','101\n']) as submit,contextlib.redirect_stdout(io.StringIO()):
                launcher.main()
            self.assertEqual(submit.call_count,2)
            self.assertIn('--dependency=afterok:100',submit.call_args_list[1].args[0])
            self.assertTrue(submit.call_args_list[1].args[0][-1].endswith('compare_f187n_geometry.slurm'))
            frozen=verify_snapshot(target)
            recipe=json.loads((target/'code/configs/cloudy/f187n_dataset_launch.json').read_text())
            self.assertEqual(recipe['first_realization_seed'],51000)
            self.assertNotEqual(recipe['parameter_seed'],732)
            self.assertEqual(recipe['groups'],3)
            self.assertEqual(frozen['epochs'],1)
            self.assertEqual(before,digest(source/'snapshot.json'))
            self.assertFalse((target/'dataset').exists())
            with self.assertRaises(FileExistsError): launcher.prepare(source,target)

    def test_seed_overlap_rejected_before_creating_snapshot(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);source,dataset=self.fixture(root)
            (dataset/'plan.json').write_text(json.dumps({'settings':{'parameter_seed':732},'groups':[{'seed':51000}]}))
            (dataset/'manifest.json').write_text(json.dumps({'band':'F187N','projection':'circular_cone_envelope_v2',
                'plan_sha256':digest(dataset/'plan.json')}))
            (source/'training/model/config.json').write_text(json.dumps({'dataset':str(dataset),
                'dataset_manifest_sha256':digest(dataset/'manifest.json')}))
            with self.assertRaisesRegex(ValueError,'overlap'): launcher.prepare(source,root/'new')
            self.assertFalse((root/'new').exists())

    def test_diffuse_host_recipe_and_cpu_request_are_frozen_for_arc(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source, _ = self.fixture(root)
            target = root / 'diffuse'
            protocol = launcher.ROOT / 'configs/cloudy/f187n_geometry_diffuse_host_comparison_v4.json'
            args = ['launcher', '--source-run', str(source), '--run-root', str(target),
                    '--protocol-config', str(protocol)]
            with patch('sys.argv', args), patch.object(launcher.shutil, 'which', return_value='/bin/sbatch'), \
                    patch.object(launcher.subprocess, 'check_output', side_effect=['100\n', '101\n']) as submit, \
                    contextlib.redirect_stdout(io.StringIO()):
                launcher.main()
            recipe = json.loads((target/'code/configs/cloudy/f187n_dataset_launch.json').read_text())
            self.assertEqual(recipe['recipe_version'], 'f187n_diffuse_host_v4')
            self.assertEqual(recipe['groups'], 1250)
            self.assertEqual(recipe['holdout_fraction'], .10)
            self.assertEqual(recipe['first_realization_seed'], 81000)
            self.assertIn('--cpus-per-task=4', submit.call_args_list[0].args[0])
            self.assertIn('--dependency=afterok:100', submit.call_args_list[1].args[0])
            self.assertEqual(verify_snapshot(target)['comparison']['generation_cpus'], 4)

    def test_comparison_rejects_different_data_or_training_settings(self):
        config={key:1 for key in SHARED};config['dataset_manifest_sha256']='same'
        configs={'pixel':config,'geometry':dict(config)}
        sample={'id':'a','group':'g','cone_present':True,'target_geometry':{},'variant':'full','split':'test'}
        reports={key:{'samples':[dict(sample)]} for key in configs}
        self.assertEqual(validate_protocol(configs,reports),['a'])
        configs['geometry']['dataset_manifest_sha256']='other'
        with self.assertRaisesRegex(ValueError,'different dataset'):validate_protocol(configs,reports)
        configs['geometry']['dataset_manifest_sha256']='same';configs['geometry']['batch_size']=2
        with self.assertRaisesRegex(ValueError,'shared training'):validate_protocol(configs,reports)


if __name__=='__main__':unittest.main()
