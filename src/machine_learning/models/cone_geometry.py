"""Projected bicone regression with an explicit geometric mask renderer.

Five raw outputs describe presence, an undirected sky PA vector, projected FULL
opening and projected circular radial cutoff. This is a geometric prior, not
an intrinsic-opening/inclination estimator or an AGN radiative-transfer model.
"""
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from src.machine_learning.models.model_2d import UNet


DEFAULT_GEOMETRY = {
    'renderer_version': 'projected_bicone_mask_v1',
    'full_opening_bounds_deg': [5., 175.],
    'radius_fraction_bounds': [.05, .95],
    'oversample': 3,
    'angular_temperature': .03,
    'radial_temperature_pixels': 1.,
}


def validate_geometry_config(config):
    if config.get('renderer_version') != 'projected_bicone_mask_v1':
        raise ValueError('Unknown projected-mask renderer')
    lo, hi = config['full_opening_bounds_deg']
    rlo, rhi = config['radius_fraction_bounds']
    if (not 0 < lo < hi < 180 or not 0 < rlo < rhi <= 1 or
            type(config['oversample']) is not int or config['oversample'] < 1 or
            not math.isfinite(config['angular_temperature']) or config['angular_temperature'] <= 0 or
            not math.isfinite(config['radial_temperature_pixels']) or config['radial_temperature_pixels'] <= 0):
        raise ValueError('Invalid projected geometry bounds or numerical smoothing')


def decode_geometry(raw, config):
    if raw.ndim != 2 or raw.shape[1] != 5:
        raise ValueError('Expected N x 5 raw geometry outputs')
    raw = raw.float() if raw.dtype in (torch.float16, torch.bfloat16) else raw
    norm = torch.linalg.vector_norm(raw[:, 1:3], dim=1)
    axis = F.normalize(raw[:, 1:3], dim=1, eps=1e-6)
    lo, hi = [math.radians(x) for x in config['full_opening_bounds_deg']]
    rlo, rhi = config['radius_fraction_bounds']
    return {
        'presence_logit': raw[:, 0], 'presence_score': raw[:, 0].sigmoid(),
        'axis_vector': axis, 'axis_valid': torch.isfinite(norm) & (norm > 1e-6),
        'axis_pa_rad': (.5*torch.atan2(axis[:, 1], axis[:, 0])).remainder(math.pi),
        'full_opening_rad': lo+(hi-lo)*raw[:, 3].sigmoid(),
        'radius_fraction': rlo+(rhi-rlo)*raw[:, 4].sigmoid(),
    }


class BiconeRenderer(nn.Module):
    def __init__(self, image_size, matrix_arcsec, config=None):
        super().__init__()
        self.config = dict(DEFAULT_GEOMETRY if config is None else config)
        validate_geometry_config(self.config)
        if image_size < 16: raise ValueError('Image too small for this label convention')
        matrix = np.asarray(matrix_arcsec, dtype=float)
        if matrix.shape != (2, 2) or not np.isfinite(matrix).all():
            raise ValueError('Expected a finite 2 x 2 pixel-to-sky matrix')
        scale = float(np.linalg.norm(matrix[:, 0]))
        if scale <= 0 or not np.allclose(matrix.T@matrix, np.eye(2)*scale**2, rtol=1e-5, atol=scale**2*1e-7):
            raise ValueError('This renderer requires the square conformal F187N pixel grid')
        self.image_size, self.pixel_scale_arcsec = image_size, scale
        over = self.config['oversample']; high = image_size*over
        coordinate = (torch.arange(high, dtype=torch.float64)-(high-1)/2)/(high/2)
        y, x = torch.meshgrid(coordinate, coordinate, indexing='ij')
        unit = torch.tensor(matrix/scale, dtype=torch.float64)
        east, north = unit[0, 0]*x+unit[0, 1]*y, unit[1, 0]*x+unit[1, 1]*y
        denom = (east.square()+north.square()).clamp_min(1e-20)
        fields = {
            'cos2pa': (north.square()-east.square())/denom,
            'sin2pa': 2*east*north/denom, 'radius': torch.hypot(x, y),
            'central_high': torch.hypot(x, y) < 3/high}
        central = torch.zeros(image_size, image_size, dtype=torch.bool)
        central[image_size//2-1:image_size//2+2, image_size//2-1:image_size//2+2] = True
        fields['central_low'] = central
        # Pixel-center sky coordinates for the angular background penalty.
        coord = (torch.arange(image_size, dtype=torch.float64)-(image_size-1)/2)/(image_size/2)
        low_y, low_x = torch.meshgrid(coord, coord, indexing='ij')
        low_east = unit[0, 0]*low_x + unit[0, 1]*low_y
        low_north = unit[1, 0]*low_x + unit[1, 1]*low_y
        fields['pixel_pa_rad'] = torch.atan2(low_east, low_north).float()
        fields['outside_excluded_core'] = torch.hypot(low_x, low_y) < 6/image_size
        # Reconstructed from saved config/grid, not learned checkpoint parameters.
        for name, value in fields.items(): self.register_buffer(name, value, persistent=False)

    def outside_opening(self, parameters, margin_rad):
        """Pixel centers beyond either labeled lobe, excluding the inner three pixels."""
        pa = parameters[:, 0, None, None]
        distance = (self.pixel_pa_rad-pa+math.pi/2).remainder(math.pi)-math.pi/2
        limit = parameters[:, 1, None, None]/2 + margin_rad
        return ((distance.abs() > limit) & ~self.outside_excluded_core)[:, None]

    def _downsample(self, high, dtype):
        over = self.config['oversample']
        return F.avg_pool2d(high.to(dtype)[:, None], over, over)

    def soft(self, decoded, include_presence=False):
        # Numerical training smoothing is separate from physical gas illumination.
        axis = decoded['axis_vector'].float()
        dot = axis[:, 0, None, None]*self.cos2pa.float()+axis[:, 1, None, None]*self.sin2pa.float()
        angular = torch.sigmoid((dot-decoded['full_opening_rad'].float().cos()[:, None, None])/
                                 self.config['angular_temperature'])
        width = 2*self.config['radial_temperature_pixels']/self.image_size
        radial = torch.sigmoid((decoded['radius_fraction'].float()[:, None, None]-self.radius.float())/width)
        high = torch.where(self.central_high, torch.ones_like(radial), angular*radial)
        low = self._downsample(high, torch.float32)
        low = torch.where(self.central_low[None, None], torch.ones_like(low), low)
        return low*decoded['presence_score'][:, None, None, None] if include_presence else low

    def hard(self, decoded, presence_threshold=.5):
        if not 0 < presence_threshold < 1: raise ValueError('Invalid presence threshold')
        # atan2 + folded PA follows the generator's straight-wedge prescription.
        pa = decoded['axis_pa_rad'].double()[:, None, None]
        theta = .5*torch.atan2(self.sin2pa, self.cos2pa)
        distance = (theta-pa+math.pi/2).remainder(math.pi)-math.pi/2
        high = ((distance.abs() <= decoded['full_opening_rad'].double()[:, None, None]/2) &
                (self.radius < decoded['radius_fraction'].double()[:, None, None])) | self.central_high
        low = self._downsample(high, torch.float64) > .5
        low = low | self.central_low[None, None]
        detected = (decoded['presence_score'] > presence_threshold) & decoded['axis_valid']
        return low & detected[:, None, None, None]


class ConeGeometryUNet(UNet):
    def __init__(self, matrix_arcsec, image_size=256, features=(16, 32, 64, 128), geometry=None):
        super().__init__(in_channels=1, out_channels=1, features=features)
        self.geometry_config = dict(DEFAULT_GEOMETRY if geometry is None else geometry)
        self.renderer = BiconeRenderer(image_size, matrix_arcsec, self.geometry_config)
        self.geometry_head = nn.Sequential(nn.AdaptiveAvgPool2d((4, 4)), nn.Flatten(),
            nn.Linear(features[0]*16, 64), nn.ReLU(), nn.Linear(64, 5))
        # A defined initial axis; a zero axis is explicitly invalid at inference.
        with torch.no_grad(): self.geometry_head[-1].bias[1] = 1.

    def forward(self, x):
        if x.shape[1:] != (1, self.renderer.image_size, self.renderer.image_size):
            raise ValueError('Geometry model requires its configured fixed pixel grid')
        features = self.forward_features(x)
        return {'free_logits': self.final_conv(features), 'raw_geometry': self.geometry_head(features)}

    def decode(self, raw):
        return decode_geometry(raw, self.geometry_config)
