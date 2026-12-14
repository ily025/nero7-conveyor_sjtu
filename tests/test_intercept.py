import numpy as np
import pytest

from scripts.demo import EntryNotReady, example


def test_contact_and_follow_share_the_belt_clock():
    box, motion = example()
    assert motion.contact_s == pytest.approx(1.2)
    np.testing.assert_allclose(motion.contact_xyz, [.3, 0., .02], atol=1e-10)
    xyz, _ = motion.sample(motion.duration_s + .1)
    np.testing.assert_allclose(xyz, [.325, 0., .02], atol=1e-10)
    assert min(box["extent_m"][:2]) < .05


def test_late_observation_cannot_reset_the_clock():
    with pytest.raises(EntryNotReady, match="insufficient time"):
        example(speed=1., age=.25, reserve=.1)
