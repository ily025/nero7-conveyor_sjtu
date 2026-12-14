"""Grasp OBB for a workpiece resting on the measured belt plane."""

import numpy as np

BELT_Z_EXTENT_METHOD = 'belt_surface_to_visible_max'


class VisibleOBBError(ValueError):
    """This exposure's visible points cannot define the requested OBB."""


def _minimum_area_rectangle(xy):
    """Return the axes and projected bounds of the enclosing XY rectangle."""
    from scipy.spatial import ConvexHull, QhullError

    if len(xy) < 3:
        raise VisibleOBBError('need three non-collinear points for the planar OBB')
    try:
        hull = xy[ConvexHull(xy).vertices]
    except QhullError as exc:
        raise VisibleOBBError('visible XY points cannot define an oriented box') from exc

    edges = np.roll(hull, -1, axis=0) - hull
    angles = np.unique(np.mod(np.arctan2(edges[:, 1], edges[:, 0]), np.pi / 2))
    best = None
    for angle in angles:
        co, si = np.cos(angle), np.sin(angle)
        axes = np.array([[co, -si], [si, co]])
        projected = hull @ axes
        lower, upper = projected.min(axis=0), projected.max(axis=0)
        area = np.prod(upper - lower)
        if best is None or area < best[0]:
            best = area, axes, lower, upper
    return best[1:]


def _planar_fit(points, seed_axes):
    xy = points[:, :2]
    projected = np.column_stack((xy @ seed_axes, points[:, 2]))
    lower, upper = np.percentile(projected, [5, 95], axis=0)
    # Inclusive faces also keep coplanar samples after a rigid frame transform.
    roundoff = 8 * np.finfo(float).eps * max(1., np.abs(projected).max())
    support = np.all((projected >= lower - roundoff) & (projected <= upper + roundoff), axis=1)
    axes, _, _ = _minimum_area_rectangle(xy[support])

    # Measure percentiles on the original population in the refitted axes.
    # Taking them again on the cropped population would trim both tails twice.
    lo, hi = np.percentile(xy @ axes, [5, 95], axis=0)
    return axes, lo, hi, int(support.sum())


def visible_belt_aligned_obb(points_world, *, association_points=None, native_pixel_m=0.):
    """Fit planar axes on visible points; Z is signed distance above the belt in metres."""
    points = np.asarray(points_world, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 21 or not np.isfinite(points).all():
        raise VisibleOBBError('need at least 21 finite visible world points')
    xy = points[:, :2]
    seed_axes, full_lo, full_hi = _minimum_area_rectangle(xy)
    axes, lo, hi, fit_count = _planar_fit(points,seed_axes)
    closing_axis = int(np.argmin(hi-lo))
    axis_source = 'short_axis'
    if association_points is not None:
        # Keep the complete footprint for identity. Prefer its original closing
        # direction when it requires an equally narrow (or narrower) opening
        # on the clean cloud, allowing for one native pixel on each jaw side.
        seed_axes,full_lo,full_hi = _minimum_area_rectangle(association_points[:,:2])
        resolution = 2*native_pixel_m
        if resolution > 0:
            try:
                old_axes,old_lo,old_hi,old_count = _planar_fit(association_points,seed_axes)
            except VisibleOBBError:
                pass  # Only the cleaned support defines an orientation here.
            else:
                previous_axis = int(np.argmin(old_hi-old_lo))
                alternate_lo,alternate_hi = np.percentile(xy @ old_axes,[5,95],axis=0)
                widths = alternate_hi-alternate_lo
                if widths[previous_axis] <= min(np.min(hi-lo),widths.min()) + resolution:
                    axes,lo,hi,closing_axis = old_axes,alternate_lo,alternate_hi,previous_axis
                    fit_count = old_count
                    axis_source = 'same_exposure_within_native_resolution'
    center_xy = axes @ ((lo + hi) / 2)
    # A supported workpiece extends down to the plane even when the foreground
    # mask or the camera omits its base. Keep the measured bounds separately.
    observed_z_min = float(points[:, 2].min())
    z_top = float(points[:, 2].max())
    if z_top <= 0.:
        raise VisibleOBBError('visible target must extend above the belt plane')
    basis = np.eye(3)
    basis[:2, :2] = axes
    # Express the original measured footprint relative to the new box centre.
    # Identity matching can still cover the whole observed part across exposures.
    footprint_offset = center_xy @ seed_axes
    return {
        'center_world_m': [*center_xy.tolist(), z_top / 2],
        'axes_world_columns': basis.tolist(),
        'extent_m': [*(hi - lo).tolist(), z_top],
        'visible_point_count': len(points),
        'fit_point_count': fit_count,
        'closing_axis_index': closing_axis,
        'closing_axis_source': axis_source,
        'fit_percentiles': [5, 95],
        'z_extent_method': BELT_Z_EXTENT_METHOD,
        'z_bounds_m': [0., z_top],
        'observed_z_bounds_m': [observed_z_min, z_top],
        'association_footprint': {
            'axes_in_obb_xy': (axes.T @ seed_axes).tolist(),
            'bounds_m': (np.stack((full_lo, full_hi)) - footprint_offset).tolist(),
        },
    }
