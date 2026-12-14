from hashlib import blake2s
from types import SimpleNamespace

import pytest

from yidong_grasping.cell.two_second.recognition_route import wait_for_bin_decision


@pytest.fixture
def attempt(tmp_path):
    journal = tmp_path / "events.jsonl"
    journal.touch()
    target = SimpleNamespace(identity=(2, -1, 7), sequence=131, capture_s=1245.75)
    stat = journal.stat()
    key = ((tmp_path, (stat.st_dev, stat.st_ino)), target.identity, target.sequence)
    report = dict(run=tmp_path.name, cycle=4, target_id=list(target.identity), top_frame=131,
                  capture_monotonic_s=target.capture_s, mode="fused", model_version="model1",
                  version=blake2s(repr((key, "model1")).encode(), digest_size=6).hexdigest(),
                  final=[dict(class_id="09", score=.56)],
                  unknown_detection={"state": "uncalibrated"})
    return tmp_path, target, report


def decide(attempt, reports, ids=("09",), check=None, wrist_only=False, input_policy="wrist_only"):
    run, target, _ = attempt
    replies = iter(reports)
    now = [0.]

    def sleep(delay):
        now[0] += delay

    def read(url, timeout):
        assert url == "http://127.0.0.1:18766/api/wrist/state"
        assert 0 < timeout <= .15
        item = next(replies, None)
        if isinstance(item, Exception):
            raise item
        return {"approach": {"completed": item, "input_policy": input_policy}}

    return wait_for_bin_decision(run, 4, target, ids, check=check, wrist_only=wrist_only, read=read,
                                 timeout_s=.2, clock=lambda: now[0], sleep=sleep)


def test_waits_for_correct_report_then_matches_exact_class(attempt):
    report = attempt[2]
    stale = dict(report, top_frame=130)
    result = decide(attempt, [stale, report])
    assert result["send_to_bin"] and result["class_id"] == "09"
    assert result["reason"] == "selected" and result["waited_s"] == .05
    result = decide(attempt, [report], ids=("9",))
    assert not result["send_to_bin"] and result["reason"] == "not_selected"


@pytest.mark.parametrize("mode", ("top_only", "fused", "wrist_only", "no_observation"))
def test_web_class_selection_only_accepts_wrist(mode, attempt):
    result = decide(attempt, [dict(attempt[2], mode=mode)], wrist_only=True)
    if mode == "wrist_only":
        assert result["send_to_bin"] and result["class_id"] == "09"
    else:
        assert not result["send_to_bin"] and result["reason"] == "no_class"
        assert result["class_id"] is None and result["waited_s"] == 0.


def test_web_does_not_route_legacy_wrist_results(attempt):
    report = dict(attempt[2], mode="wrist_only")
    result = decide(attempt, [report], wrist_only=True, input_policy=None)
    assert result["reason"] == "no_class" and result["class_id"] is None and not result["send_to_bin"]


@pytest.mark.parametrize("changed", [
    {"run": "old"}, {"cycle": 5}, {"target_id": [3, -1, 7]}, {"top_frame": 132},
    {"capture_monotonic_s": 1255.75}, {"version": "older-journal"},
])
def test_unrelated_report_cannot_release_to_bin(attempt, changed):
    result = decide(attempt, [dict(attempt[2], **changed)] * 10)
    assert result["reason"] == "no_matching_report" and result["waited_s"] == .2
    assert result["class_id"] is None and not result["send_to_bin"]


@pytest.mark.parametrize("changed,reason", [
    ({"unknown_detection": {"state": "suspected_unknown"}}, "suspected_unknown"),
    ({"unknown_detection": {"state": "uncertain"}}, "uncertain"),
    ({"mode": "no_observation"}, "no_class"), ({"final": []}, "no_class"),
])
def test_unknown_never_becomes_the_best_candidate(attempt, changed, reason):
    result = decide(attempt, [dict(attempt[2], **changed)])
    assert result["class_id"] is None and not result["send_to_bin"]
    assert result["reason"] == reason


def test_unavailable_service_and_missing_journal(attempt):
    result = decide(attempt, [ConnectionRefusedError()] * 10)
    assert result["reason"] == "recognition_unavailable" and result["waited_s"] == .2
    (attempt[0] / "events.jsonl").unlink()
    result = decide(attempt, [attempt[2]])
    assert result["reason"] == "journal_unavailable" and not result["send_to_bin"]


def test_hold_failure_propagates_while_waiting(attempt):
    calls = []

    def check():
        calls.append(None)
        if len(calls) > 1:
            raise RuntimeError("hold stopped")

    with pytest.raises(RuntimeError, match="hold stopped"):
        decide(attempt, [None, attempt[2]], check=check)
