"""Metadata targets for the nominal PROJECTED F187N geometric experiment."""
import math
import numpy as np
from src.simple_utils.cone_geometry import resolve_cone_geometry, CIRCULAR


def geometry_targets(plan, rows, config):
    groups = {g['id']: g for g in plan['groups']}
    values = np.full((len(rows), 3), np.nan, dtype=np.float64)
    for i, row in enumerate(rows):
        if row['variant'] == 'cone_free':
            if row.get('geometry') is not None: raise ValueError('Negative target has geometric labels')
            continue
        group = groups[row['group']]
        cfg = group['configuration']
        geometry = resolve_cone_geometry(cfg['geometry'])
        recorded = row['geometry']
        numeric = ('axis_pa_east_of_north_deg', 'projected_full_opening_deg', 'input_opening_half_deg', 'inclination_deg')
        if (geometry['projection'] != CIRCULAR or recorded.get('projection') != CIRCULAR or
                any(not math.isclose(recorded[k], geometry[k], abs_tol=1e-9, rel_tol=1e-12) for k in numeric) or
                recorded.get('inclination_convention') != geometry['inclination_convention'] or
                cfg['spatial_pixels'] != 256 or cfg['oversample'] != config['oversample']):
            raise ValueError('Geometry/renderer conventions differ from saved labels')
        width, radius = recorded['projected_full_opening_deg'], cfg['geometry']['radius_fraction']
        lo, hi = config['full_opening_bounds_deg']; rlo, rhi = config['radius_fraction_bounds']
        if not lo < width < hi or not rlo < radius < rhi:
            raise ValueError('True geometry outside head bounds; do not clip the target')
        values[i] = [math.radians(recorded['axis_pa_east_of_north_deg'] % 180), math.radians(width), radius]
    return values
