"""Recompute placement rates from per-object simulation outcomes."""
import pytest
from scripts.sim_report import summarize


def test_report_counts_unobserved_parts_and_displays_speed_changes():
    run = dict(
        robot_model="NERO7", seed=42, camera_hz=20, fed=2, attempts=1, bilateral_contacts=1,
        lifted=1, placed=1, success_rate=0.5,
        belt_speed_changes=[dict(speed_m_s=0.5), dict(speed_m_s=1.0)],
        pieces=[
            dict(outcome="placed", bilateral_contact_at_s=0.1, lifted_at_s=0.3),
            dict(outcome="not_observed", bilateral_contact_at_s=None, lifted_at_s=None),
        ],
    )
    row = summarize(run)
    assert row[1] == "0.5 → 1"
    assert row[-2:] == ["50.0%", "not_observed ×1"]
    with pytest.raises(ValueError, match="success_rate"):
        summarize({**run, "success_rate": 1.0})
    with pytest.raises(ValueError, match="placed"):
        summarize({**run, "placed": 2})
