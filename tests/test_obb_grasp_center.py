"""Planar percentile OBB, belt-supported height, simulated jaws, and identity footprint."""
import unittest
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

from yidong_grasping.cell.two_second.grasp import VisibleOBBError, visible_belt_aligned_obb
from yidong_grasping.cell.two_second.vision import FootprintHistory, simulation_grasps
from yidong_grasping.cell.two_second.tracked_single_exposure import SinglePiecePassage


class SinglePiecePassageTest(unittest.TestCase):
    def setUp(self):
        self.gate = SinglePiecePassage()
        config = SimpleNamespace(direction=np.array([0., 1., 0.]), follow_bounds=(0., .38))
        target = SimpleNamespace(identity=(0, -1, 20), capture_s=10.,
                                 entry_position=np.array([0., -.744, 0.]),
                                 velocity=np.array([0., .201, 0.]))
        self.clear = .18 / .201
        self.assertFalse(self.gate.occupied(0, 10., True, self.clear))
        self.gate.freeze(target, config, .45)

    def test_slow_passage_and_intermittent_visibility_keep_first_identity(self):
        for stamp, visible in [(10.1, False), (11.01, False), (11.068, True),
                               (11.47, False), (11.735, True), (12., False)]:
            self.assertTrue(self.gate.occupied(0, stamp, visible, self.clear))
            self.assertEqual(self.gate.identity, (0, -1, 20))
        self.assertFalse(self.gate.occupied(0, 13., False, self.clear))
        self.assertTrue(self.gate.occupied(0, 11.735, True, self.clear))
        self.assertFalse(self.gate.occupied(0, 13.1, True, self.clear))

    def test_clock_reset_releases_old_passage(self):
        self.assertFalse(self.gate.occupied(1, .01, True, self.clear))
        self.assertIsNone(self.gate.identity)


class GraspCenterTest(unittest.TestCase):
    def setUp(self):
        self.yaw = Rotation.from_euler('z', 32, degrees=True).as_matrix()
        u, v = np.meshgrid(np.linspace(-.040, .040, 39), np.linspace(-.012, .012, 17))
        # Interior heights have an asymmetric distribution. Sparse tails would
        # give a different height midpoint if either extreme were used.
        h = .010 + .018 * ((np.arange(u.size) % 31) / 30) ** 2
        self.local = np.column_stack((u.ravel(), v.ravel(), h)) @ self.yaw.T
        outlier_angle = np.deg2rad(68)
        self.local = np.vstack((self.local, [.150*np.cos(outlier_angle), .150*np.sin(outlier_angle), .011],
                                [.001, .001, .110], [0., 0., -.012]))
        self.local += [.13, .08, .03]
    def test_xy_percentiles_and_supported_height(self):
        original = self.local.copy()
        poses, box = simulation_grasps(self.local)
        axes = np.asarray(box['axes_world_columns'])
        lo, hi = np.percentile(self.local @ axes, [5, 95], axis=0)
        old_z_midpoint = (lo[2]+hi[2])/2
        lo[2], hi[2] = 0., self.local[:,2].max()
        center = axes @ ((lo + hi) / 2)
        np.testing.assert_allclose(box['extent_m'], hi-lo, atol=1e-12)
        np.testing.assert_allclose(box['center_world_m'], center, atol=1e-12)
        self.assertGreater(abs(center[2] - old_z_midpoint), .015)
        self.assertEqual(box['z_extent_method'], 'belt_surface_to_visible_max')
        np.testing.assert_allclose(box['z_bounds_m'], [lo[2], hi[2]], atol=1e-12)
        np.testing.assert_allclose(box['observed_z_bounds_m'],
                                   [self.local[:,2].min(), hi[2]], atol=1e-12)
        self.assertEqual(box['visible_point_count'], len(self.local))
        self.assertEqual(box['fit_percentiles'], [5, 95])

        footprint = box['association_footprint']
        seed_axes = axes[:2, :2] @ np.asarray(footprint['axes_in_obb_xy'])
        seed_projection = np.column_stack((self.local[:, :2] @ seed_axes, self.local[:, 2]))
        low, high = np.percentile(seed_projection, [5, 95], axis=0)
        kept = np.all((seed_projection >= low-1e-14) & (seed_projection <= high+1e-14), axis=1)
        self.assertEqual(box['fit_point_count'], int(kept.sum()))
        self.assertFalse(np.any(kept[-3:]))
        # The remote XY point tilts the enclosing rectangle by more than 20°.
        # The fit with central points recovers the rectangular body's yaw.
        self.assertLess(abs(seed_axes[:, 0] @ self.yaw[:2, 0]), np.cos(np.deg2rad(20)))
        short_axis = axes[:, np.argmin(box['extent_m'][:2])]
        self.assertGreater(abs(short_axis @ self.yaw[:, 1]), np.cos(np.deg2rad(.5)))
        for pose, sign in zip(poses, (1, -1)):
            np.testing.assert_allclose(pose[:3, 1], sign * short_axis)
            np.testing.assert_allclose(pose[:3, 3], center)
            assert np.isclose(np.linalg.det(pose[:3,:3]), 1.)
        np.testing.assert_array_equal(self.local, original)

    def test_same_piece_at_outer_edge_is_still_recognised(self):
        _, box = simulation_grasps(self.local)
        target_pose = np.eye(4)
        target_pose[:3, :3] = box['axes_world_columns']
        target_pose[:3, 3] = box['center_world_m']
        item = SimpleNamespace(object_pose=target_pose, detection={'obb': box}, epoch=0,
                               sequence=28, capture_s=1., velocity=np.array([0., .15, 0.]))
        vision = SimpleNamespace(clock_epoch=0, recent_targets=[item],
                                 frozen_queue=SimpleNamespace(entries=[]), single_frame_backup=object())
        point = self.local[-3]
        xy = (point-target_pose[:3,3]) @ target_pose[:3,:2]
        self.assertTrue(np.any(abs(xy) > np.array(box['extent_m'][:2])/2))
        self.assertTrue(FootprintHistory._repeats_locked(vision, point + item.velocity, 2., frame_sequence=58))
        self.assertFalse(FootprintHistory._repeats_locked(vision, point + item.velocity + [1, 1, 0], 2.))
        # Older archived objects use the original full-extent fields.
        item.detection = {'obb': {'extent_m': [.1, .04, .02]}}
        self.assertTrue(FootprintHistory._repeats_locked(vision, target_pose[:3,3] + item.velocity, 2.))
        self.assertFalse(FootprintHistory._repeats_locked(vision, target_pose[:3,3] + item.velocity
                                                   + .06*target_pose[:3,0], 2.))

    def test_adjacent_exposures_can_match_when_the_new_center_leaves_the_old_box(self):
        velocity = np.array([0., .20, 0.])

        def target(number, sequence, stamp, x, width, epoch=0):
            pose = np.eye(4)
            pose[:3, 3] = [x, velocity[1] * (stamp - 1.), 0.]
            return SimpleNamespace(identity=(epoch, -1, number), epoch=epoch, sequence=sequence,
                capture_s=stamp, object_pose=pose, center=pose[:3, 3], velocity=velocity,
                detection={'obb': {'extent_m': [width, .08, .04]}})

        first = target(1, 20, 1., 0., .02)
        later = target(2, 23, 1.1, .011, .06)
        vision = SimpleNamespace(clock_epoch=0, recent_targets=[first],
            frozen_queue=SimpleNamespace(entries=[]), single_frame_backup=object(),
            config=SimpleNamespace(raw={'maximum_observation_age_s': 1.}))
        self.assertFalse(FootprintHistory._repeats_locked(vision, later.center, later.capture_s,
                                                   frame_sequence=later.sequence))
        match = FootprintHistory._overlapping_native_target_locked(vision, later)
        self.assertEqual(match[0].identity, first.identity)
        self.assertGreater(match[1], .99)
        for other in (target(3, 23, 1.1, .030, .02), target(3, 20, 1.1, .011, .06),
                      target(3, 70, 2.1, .011, .06), target(3, 23, 1.1, .011, .06, epoch=1)):
            self.assertIsNone(FootprintHistory._overlapping_native_target_locked(vision, other))

    def test_flat_top_and_degenerate_central_support(self):
        points = self.local.copy()
        points[:, 2] = .04
        box = visible_belt_aligned_obb(points)
        self.assertEqual(box['extent_m'][2], .04)
        self.assertEqual(box['center_world_m'][2], .02)
        self.assertEqual(box['observed_z_bounds_m'], [.04, .04])
        for bottom in (.021, .012, -.001):
            points[0, 2] = bottom
            box = visible_belt_aligned_obb(points)
            self.assertEqual(box['z_bounds_m'], [0., .04])
            self.assertEqual(box['observed_z_bounds_m'], [bottom, .04])
            self.assertEqual(box['center_world_m'][2], .02)
        points[:, 2] = -.001
        with self.assertRaises(VisibleOBBError):
            visible_belt_aligned_obb(points)
        line = np.column_stack((np.linspace(-.03, .03, 100), np.zeros(100), np.zeros(100)))
        # Two extremes enclose area; the percentile support alone has no yaw.
        with self.assertRaises(VisibleOBBError):
            visible_belt_aligned_obb(np.vstack((line, [0., .02, 1.], [0., -.02, -1.])))
