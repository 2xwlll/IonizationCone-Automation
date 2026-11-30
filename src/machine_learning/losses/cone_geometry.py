"""Joint geometric regression and an auxiliary free F187N pixel-mask loss."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from src.machine_learning.losses.f187n import F187NLoss


class ConeGeometryLoss(nn.Module):
    def __init__(self, weights, bce_weight=1., dice_weight=1., pos_weight=1.,
                 off_angle_margin_deg=None):
        super().__init__()
        self.weights = dict(weights)
        names = {'free_mask', 'presence', 'axis', 'opening', 'radius', 'rendered_mask'}
        if off_angle_margin_deg is not None:
            if not math.isfinite(off_angle_margin_deg) or not 0 <= off_angle_margin_deg < 90:
                raise ValueError('Off-angle margin must be finite and in [0, 90) degrees')
            names.add('off_angle')
        if set(weights) != names or any(not math.isfinite(v) or v <= 0 for v in weights.values()):
            raise ValueError('Declare positive finite weights for every geometry loss term')
        self.off_angle_margin_rad = (None if off_angle_margin_deg is None
                                     else math.radians(off_angle_margin_deg))
        self.free = F187NLoss(bce_weight, dice_weight, pos_weight)

    def components(self, output, target, parameters, model):
        # parameters: sky PA radians, projected FULL opening radians, radius fraction.
        raw = output['raw_geometry'].float()
        decoded = model.decode(raw)
        positive = target.sum((1, 2, 3)) > 0
        terms = {'free_mask': self.free(output['free_logits'], target),
                 'presence': F.binary_cross_entropy_with_logits(decoded['presence_logit'], positive.float())}
        if self.off_angle_margin_rad is not None:
            terms['off_angle'] = raw.sum()*0
        if positive.any():
            truth = parameters[positive]
            if not torch.isfinite(truth).all(): raise ValueError('Undefined geometry on positive target')
            axis = torch.stack((torch.cos(2*truth[:, 0]), torch.sin(2*truth[:, 0])), dim=1)
            terms['axis'] = (1-(decoded['axis_vector'][positive]*axis).sum(1)).mean()
            terms['opening'] = F.smooth_l1_loss(decoded['full_opening_rad'][positive]/math.pi,
                                                truth[:, 1]/math.pi, beta=.05)
            terms['radius'] = F.smooth_l1_loss(decoded['radius_fraction'][positive], truth[:, 2], beta=.05)
            # Restrict rendering and regression to positives; negatives have no angle.
            subset = {name: value[positive] for name, value in decoded.items()}
            soft = model.renderer.soft(subset)
            y = target[positive].float()
            terms['rendered_mask'] = (1-(2*(soft*y).sum((1, 2, 3))+1e-6)/
                (soft.sum((1, 2, 3))+y.sum((1, 2, 3))+1e-6)).mean()
            if self.off_angle_margin_rad is not None:
                outside = model.renderer.outside_opening(truth, self.off_angle_margin_rad) & (y == 0)
                dims = (1, 2, 3)
                extra_background_bce = F.softplus(output['free_logits'][positive].float())
                area = outside.sum(dims)
                per_image = (extra_background_bce * outside).sum(dims) / area.clamp_min(1)
                terms['off_angle'] = per_image.sum() / (area > 0).sum().clamp_min(1)
        else:
            for name in ('axis', 'opening', 'radius', 'rendered_mask'): terms[name] = raw.sum()*0
        return terms

    def forward(self, output, target, parameters, model):
        terms = self.components(output, target, parameters, model)
        return sum(self.weights[name]*value for name, value in terms.items())
