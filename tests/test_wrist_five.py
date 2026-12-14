"""Frame selection and association tests."""

from pathlib import Path
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
ROI = (0., 0., 1., 1.)


def exposure(index, *, x=100):
    frame = np.full((240, 320, 3), (40, 105, 47), np.uint8)
    cv2.rectangle(frame, (x, 70), (x + 77, 152), (155 + index, 166, 170), -1)
    cv2.circle(frame, (x + 30, 100), 10, (85, 88, 91), -1)
    return frame


class WristFiveTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path[:0] = [str(ROOT / 'recognition')]
        try:
            from wrist_five import select_wrist_five
        except ModuleNotFoundError as error:
            raise unittest.SkipTest(f'Run in the local recognition environment: {error}') from error
        cls.select = staticmethod(select_wrist_five)

    def test_visible_stationary_part_can_supply_five_different_exposures(self):
        frames = {i / 30: exposure(i) for i in range(9)}
        views, result = self.select(frames, ROI)
        self.assertEqual(result['status'], 'complete')
        self.assertEqual([item['stamp'] for item in result['selected_quality']],
                         [view.stamp for view, _ in views])
        self.assertEqual(len(views), 5)
        self.assertEqual(len({view.stamp for view, _ in views}), 5)
        self.assertTrue(all(view.geometry is None and view.mask.any() for view, _ in views))

    def test_retransmitted_frame_and_clipped_part_do_not_fill_quota(self):
        frames = {i / 30: exposure(i) for i in range(4)}
        frames[4 / 30] = frames[0].copy()
        frames[5 / 30] = exposure(5, x=295)
        views, result = self.select(frames, ROI)
        self.assertEqual(len(views), 4)
        self.assertEqual(result['missing_frames'], 1)
        self.assertEqual(result['status'], 'sufficient')

    def test_three_usable_views_report_a_shortage(self):
        views, result = self.select({i / 30: exposure(i) for i in range(3)}, ROI)
        self.assertEqual(len(views), 3)
        self.assertEqual(result['status'], 'insufficient_frames')

    def test_recovers_full_silhouette_crossing_virtual_roi_edge(self):
        frames = {i / 30: exposure(i) for i in range(5)}
        views, result = self.select(frames, (0., 0., 1., .56))
        self.assertEqual(result['selected_frames'], 5)
        self.assertTrue(result['expanded_outline'])
        for view, _ in views:
            self.assertFalse(view.mask[-1].any())
        # A complete part wholly outside the requested region cannot be chosen.
        self.assertEqual(self.select(frames, (0., 0., .2, .56))[0], [])

    def test_early_complete_views_survive_a_late_empty_window(self):
        frames = {i / 30: exposure(i, x=50 + 5*i) for i in range(5)}
        for i in range(23, 40):
            frame = np.full((240, 320, 3), (40, 105, 47), np.uint8)
            cv2.rectangle(frame, (20, 0), (65, 125), (10, 10, 10), -1)
            frames[i / 30] = frame
        views, result = self.select(frames, ROI)
        self.assertEqual(result['missing_frames'], 0)
        self.assertTrue(all(view.stamp < 5 / 30 for view, _ in views))

    def test_empty_window_has_no_views(self):
        views, result = self.select({}, ROI)
        self.assertEqual(views, [])
        self.assertEqual(result['missing_frames'], 5)

    def test_tilted_reflection_cannot_vote_or_displace_a_solid_part(self):
        from wrist_selection import candidates

        y, x = np.indices((320, 440))
        along = .8 * (x-223) + .6 * (y-151)
        across = .8 * (y-151) - .6 * (x-223)
        radius_squared = (along/70)**2 + (across/21)**2
        stripe = radius_squared < 1.
        frame = np.full((320, 440, 3), (36, 88, 46), np.uint8)
        frame[stripe] = np.array([232, 238, 255]) - radius_squared[stripe, None] * 140
        self.assertEqual(candidates(frame, 1., ROI), [])
        cv2.rectangle(frame, (35, 110), (95, 185), (175, 171, 176), -1)
        selected = candidates(frame, 1., ROI)
        self.assertEqual(len(selected), 1)
        self.assertLess(selected[0].crop[2], 150)
        # A saturated reflection connects the real part to the search boundary.
        cv2.rectangle(frame, (55, 185), (69, 319), (255, 255, 255), -1)
        recovered = candidates(frame, 1., ROI)
        self.assertEqual(len(recovered), 1)
        self.assertLess(recovered[0].crop[2], 150)
        self.assertLess(recovered[0].crop[3], 225)

    def test_narrow_white_part_with_sharp_corners_is_preserved(self):
        from wrist_selection import candidates

        frame = np.full((320, 440, 3), (36, 88, 46), np.uint8)
        corners = cv2.boxPoints(((220., 160.), (130., 42.), 32.))
        cv2.fillConvexPoly(frame, np.int32(corners), (241, 241, 241))
        self.assertEqual(len(candidates(frame, 1., ROI)), 1)

    def test_three_top_votes_can_outweigh_one_large_score_gap(self):
        from wrist_five import fuse_wrist_votes

        scored_views = [
            ({'1': .2793, '11': .4267, '13': .1742, '10': .1198}, .7268),
            ({'1': .4458, '11': .1251, '13': .3797, '10': .0494}, .5672),
            ({'1': .2865, '11': .3432, '13': .2693, '10': .1010}, .5132),
            ({'1': .2667, '11': .3092, '13': .2750, '10': .1491}, .3075),
        ]
        combined, weighted, votes = fuse_wrist_votes(scored_views)
        self.assertEqual(votes, {'11': 3, '1': 1})
        self.assertGreater(weighted['1'], weighted['11'])
        self.assertGreater(combined['11'], combined['1'])
        self.assertAlmostEqual(sum(combined.values()), 1.)

    def test_equal_vote_counts_use_weighted_scores(self):
        from wrist_five import fuse_wrist_votes

        combined, weighted, votes = fuse_wrist_votes([
            ({'10': .55, '11': .45}, .5), ({'10': .2, '11': .8}, .7),
        ])
        self.assertEqual(votes, {'10': 1, '11': 1})
        self.assertGreater(weighted['11'], weighted['10'])
        self.assertGreater(combined['11'], combined['10'])


if __name__ == '__main__':
    unittest.main()
