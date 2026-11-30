import importlib.util
import math
from pathlib import Path
import unittest
import numpy as np
import torch
from src.machine_learning.models.model_2d import UNet
from src.machine_learning.models.cone_geometry import BiconeRenderer, ConeGeometryUNet, DEFAULT_GEOMETRY, decode_geometry
from src.machine_learning.losses.cone_geometry import ConeGeometryLoss


class GeometryHeadTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): torch.set_num_threads(2)

    def renderer(self): return BiconeRenderer(64, [[-.03, 0], [0, .03]])

    def parameters(self, pa=0., width=60., radius=.7, presence=1.):
        return {'axis_vector': torch.tensor([[math.cos(2*math.radians(pa)), math.sin(2*math.radians(pa))]], dtype=torch.float64),
                'axis_pa_rad': torch.tensor([math.radians(pa)], dtype=torch.float64),
                'axis_valid': torch.tensor([True]), 'full_opening_rad': torch.tensor([math.radians(width)], dtype=torch.float64),
                'radius_fraction': torch.tensor([radius], dtype=torch.float64), 'presence_score': torch.tensor([presence])}

    def test_hard_raster_matches_independent_generator_construction(self):
        # Independently use axial/cross inequalities, original majority rebin and core rules.
        n, over = 64, 3
        y, x = np.indices((n*over, n*over), dtype=float)
        x=(x-(n*over-1)/2)/(n*over/2); y=(y-(n*over-1)/2)/(n*over/2)
        east, north = -x, y
        for pa, width in ((0., 40.), (43., 105.), (178., 65.)):
            angle=math.radians(pa); half=math.radians(width/2)
            axial=east*math.sin(angle)+north*math.cos(angle)
            cross=east*math.cos(angle)-north*math.sin(angle)
            high=(abs(cross)<=abs(axial)*math.tan(half))&(np.hypot(x,y)<.7)
            high|=np.hypot(x,y)<3/(n*over)
            expected=high.reshape(n,over,n,over).mean((1,3))>.5
            expected[n//2-1:n//2+2,n//2-1:n//2+2]=True
            actual=self.renderer().hard(self.parameters(pa,width))[0,0].numpy()
            np.testing.assert_array_equal(actual,expected)

    def test_pa_periodicity_and_presence_gate(self):
        r=self.renderer()
        self.assertTrue(torch.equal(r.hard(self.parameters(12)),r.hard(self.parameters(192))))
        self.assertFalse(r.hard(self.parameters(presence=.49)).any())
        raw=torch.zeros(1,5);raw[:,0]=10
        self.assertFalse(r.hard(decode_geometry(raw,DEFAULT_GEOMETRY)).any())  # Undefined axis.

    def test_soft_renderer_has_finite_angle_width_and_radius_gradients(self):
        raw=torch.tensor([[0.,1.,.5,.2,.1]],requires_grad=True)
        soft=self.renderer().soft(decode_geometry(raw,DEFAULT_GEOMETRY),include_presence=True)
        (soft.square().sum()).backward()
        self.assertTrue(torch.isfinite(raw.grad).all())
        self.assertTrue((raw.grad.abs()>0).all())

    def test_joint_model_preserves_initial_backbone_and_all_negative_gradients(self):
        torch.manual_seed(42);pixel=UNet(1,1,[4,8])
        torch.manual_seed(42);joint=ConeGeometryUNet([[-.03,0],[0,.03]],64,[4,8])
        self.assertTrue(all(torch.equal(value,joint.state_dict()[name]) for name,value in pixel.state_dict().items()))
        x=torch.randn(2,1,64,64);target=torch.zeros_like(x)
        loss=ConeGeometryLoss({k:1. for k in ('free_mask','presence','axis','opening','radius','rendered_mask')})
        value=loss(joint(x),target,torch.full((2,3),float('nan')),joint)
        value.backward()
        self.assertTrue(torch.isfinite(value))
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in joint.parameters()))

    def test_mixed_batch_supervises_geometry_only_on_positives(self):
        model=ConeGeometryUNet([[-.03,0],[0,.03]],64,[4,8])
        target=torch.cat((self.renderer().hard(self.parameters()).float(),torch.zeros(1,1,64,64)))
        x=target+.1*torch.randn_like(target)
        parameters=torch.tensor([[0.,math.radians(60),.7],[float('nan')]*3])
        weights={k:1. for k in ('free_mask','presence','axis','opening','radius','rendered_mask')}
        loss=ConeGeometryLoss(weights)(model(x),target,parameters,model)
        loss.backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))

    def test_off_angle_gradient_uses_both_lobes_and_only_positive_examples(self):
        model = ConeGeometryUNet([[-.03, 0], [0, .03]], 64, [4, 8])
        truth = self.parameters(pa=179., width=60.)
        target = torch.cat((model.renderer.hard(truth).float(), torch.zeros(1, 1, 64, 64)))
        angles = torch.tensor([[math.radians(179), math.radians(60), .7], [float('nan')]*3])
        logits = torch.zeros_like(target, requires_grad=True)
        output = {'free_logits': logits, 'raw_geometry': torch.ones(2, 5)}
        weights = dict.fromkeys(('free_mask', 'presence', 'axis', 'opening', 'radius',
                                 'rendered_mask', 'off_angle'), 1.)
        loss = ConeGeometryLoss(weights, off_angle_margin_deg=3.)
        penalty = loss.components(output, target, angles, model)['off_angle']
        penalty.backward()
        grad = logits.grad[0, 0]
        self.assertGreater(grad[32, 12], 0.)  # Off-angle background.
        self.assertEqual(grad[12, 32], 0.)     # One lobe.
        self.assertEqual(grad[52, 32], 0.)     # Opposite lobe.
        self.assertEqual(grad[32, 31], 0.)     # Excluded core.
        self.assertFalse(logits.grad[1].any())  # Undefined angle on a negative pair.
        self.assertEqual(loss.components(output, target*0, angles, model)['off_angle'], 0.)

    def test_off_angle_guard_leaves_near_boundary_background_to_bce(self):
        renderer = self.renderer()
        angles = torch.tensor([[0., math.radians(60.), .7]])
        outside = renderer.outside_opening(angles, 0.)
        guarded = renderer.outside_opening(angles, math.radians(3.))
        self.assertFalse((guarded & ~outside).any())
        self.assertTrue((outside & ~guarded).any())

    def test_joint_model_learns_a_fixed_known_mixed_batch(self):
        torch.manual_seed(42)
        model=ConeGeometryUNet([[-.03,0],[0,.03]],64,[4,8])
        target=torch.cat((self.renderer().hard(self.parameters()).float(),torch.zeros(1,1,64,64)))
        inputs=target+.05*torch.randn_like(target)
        parameters=torch.tensor([[0.,math.radians(60),.7],[float('nan')]*3])
        criterion=ConeGeometryLoss({k:1. for k in ('free_mask','presence','axis','opening','radius','rendered_mask')})
        optimizer=torch.optim.Adam(model.parameters(),lr=1e-3)
        first=None
        for _ in range(20):
            optimizer.zero_grad(set_to_none=True)
            loss=criterion(model(inputs),target,parameters,model)
            if first is None:first=float(loss.detach())
            loss.backward();optimizer.step()
        self.assertTrue(torch.isfinite(loss))
        self.assertLess(float(loss.detach()),first*.9)

    def test_unet_refactor_is_numerically_identical_to_saved_original(self):
        path=Path('results/cloudy/f187n_arc_859150_review_v1/run/code/src/machine_learning/models/model_2d.py')
        if not path.is_file(): self.skipTest('Optional archived original U-Net unavailable')
        spec=importlib.util.spec_from_file_location('old_unet',path)
        old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
        current=UNet(1,1,[4,8]);previous=old.UNet(1,1,[4,8])
        previous.load_state_dict(current.state_dict());previous.eval();current.eval()
        x=torch.randn(2,1,64,64)
        with torch.no_grad(): self.assertTrue(torch.equal(current(x),previous(x)))


if __name__ == '__main__': unittest.main()
