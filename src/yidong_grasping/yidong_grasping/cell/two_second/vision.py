"""Offline grasp geometry and duplicate detection across observed footprints."""
import cv2
import numpy as np
from .grasp import visible_belt_aligned_obb

MINIMUM_DUPLICATE_FOOTPRINT_OVERLAP = .5


def _association_rectangle(target, origin, axes, captured):
    """Project the measured footprint into a common belt-plane basis."""
    pose = target.object_pose
    box = target.detection['obb']
    footprint = box.get('association_footprint')
    if footprint is None:
        upper = np.asarray(box['extent_m'])[:2] / 2
        lower, basis = -upper, pose[:3, :2]
    else:
        lower, upper = np.asarray(footprint['bounds_m'])
        basis = pose[:3, :2] @ footprint['axes_in_obb_xy']
    corners = np.array([lower, [upper[0], lower[1]], upper, [lower[0], upper[1]]])
    center = pose[:3, 3] + target.velocity * (captured - target.capture_s)
    return np.ascontiguousarray((center - origin + corners @ basis.T) @ axes, dtype=np.float32)


def repeated_exposure_footprint(previous, candidate):
    """Return the fraction of the smaller footprint covered at the new exposure."""
    pose = candidate.object_pose
    origin, axes = pose[:3, 3], pose[:3, :2]
    captured = candidate.capture_s
    before = _association_rectangle(previous, origin, axes, captured)
    after = _association_rectangle(candidate, origin, axes, captured)
    smaller = min(cv2.contourArea(before), cv2.contourArea(after))
    if smaller <= 0:
        return 0.
    area, _ = cv2.intersectConvexConvex(before, after)
    return min(1., area / smaller)


def simulation_grasps(points):
    """Two symmetric solutions in the simulated belt's world frame."""
    box = visible_belt_aligned_obb(points)
    closing = np.asarray(box['axes_world_columns'])[:, box['closing_axis_index']]
    down = np.array([0., 0., -1.])
    poses = []
    for sign in (1., -1.):
        y = sign * closing
        pose = np.eye(4)
        pose[:3, :3] = np.column_stack((np.cross(y, down), y, down))
        pose[:3, 3] = box['center_world_m']
        poses.append(pose)
    return poses, box


class FootprintHistory:
    """Match historical targets from caller-supplied observations."""
    def _repeats_locked(self, position, captured, *, frame_sequence=None, mask=None, seed_indices=None):
        recent = tuple(self.recent_targets)+tuple(e.target for e in self.frozen_queue.entries)
        for item in recent:
            if item.epoch != self.clock_epoch:
                continue
            dt = captured-item.capture_s
            hybrid = self.single_frame_backup is not None
            if dt < 0 and not hybrid:
                continue
            if hybrid and frame_sequence == item.sequence:
                other = item.detection.get('mask')
                if other is not None and seed_indices is not None:
                    if 2*np.count_nonzero(other.ravel()[seed_indices]) >= len(seed_indices):
                        return True
                    continue
                if other is not None and mask is not None and mask.shape == other.shape:
                    shared = np.count_nonzero(mask & other)
                    if shared and 2*shared >= min(np.count_nonzero(mask), np.count_nonzero(other)):
                        return True
                    continue
            if hybrid:
                # A long narrow part and a neighbour beside it can be closer
                # than half its diagonal. Compare in its measured footprint.
                box = item.object_pose
                local = (np.asarray(position)-item.velocity*dt-box[:3,3]) @ box[:3,:2]
                obb = item.detection['obb']
                footprint = obb.get('association_footprint')
                if footprint is None:  # Older archives store the full visible box directly.
                    upper = np.asarray(obb['extent_m'])[:2] / 2
                    lower = -upper
                else:
                    local = local @ footprint['axes_in_obb_xy']
                    lower, upper = np.asarray(footprint['bounds_m'])
                if np.all((local >= lower - 1e-9) & (local <= upper + 1e-9)):
                    return True
                continue
            predicted = item.entry_position+item.velocity*dt
            radius = max(.025, float(np.linalg.norm(np.ptp(item.points, axis=0)[:2]))*.5)
            if np.linalg.norm(np.asarray(position)[:2]-predicted[:2]) <= radius:
                return True
        return False

    def _overlapping_native_target_locked(self, candidate):
        recent = tuple(self.recent_targets) + tuple(e.target for e in self.frozen_queue.entries)
        maximum_age = self.config.raw['maximum_observation_age_s']
        for previous in recent:
            if (previous.epoch != candidate.epoch or previous.identity[1] != -1
                    or previous.sequence == candidate.sequence
                    or abs(candidate.capture_s - previous.capture_s) > maximum_age):
                continue
            overlap = repeated_exposure_footprint(previous, candidate)
            if overlap >= MINIMUM_DUPLICATE_FOOTPRINT_OVERLAP:
                return previous, overlap
        return None
