"""Read the completed classifier report for a confirmed pick in selective-bin mode."""

from hashlib import blake2s
from math import isfinite
from pathlib import Path
import time

from ...recognition_service import DISPLAY, read_api


def _decision(report, run, key, cycle, capture_s, selected_ids, *, wrist_only=False):
    if not isinstance(report, dict):
        return None
    _, identity, frame = key
    if (report.get("run") != run.name or report.get("cycle") != cycle
            or report.get("target_id") != list(identity) or report.get("top_frame") != frame
            or report.get("capture_monotonic_s") != capture_s):
        return None
    # The recognizer includes the journal's device/inode in its report key.
    # A restarted run can reuse the directory, target ID and frame number.
    model = report.get("model_version")
    version = blake2s(repr((key, model)).encode(), digest_size=6).hexdigest()
    if not model or report.get("version") != version:
        return None

    unknown = report.get("unknown_detection")
    state = unknown.get("state") if isinstance(unknown, dict) else None
    ranked = report.get("final")
    class_id = ranked[0].get("class_id") if isinstance(ranked, list) and ranked and isinstance(ranked[0], dict) else None
    evidence = dict(report_version=version, model_version=model, unknown_state=state,
                    mode=report.get("mode"))
    accepted_modes = ("wrist_only",) if wrist_only else ("top_only", "wrist_only", "fused")
    if (report.get("mode") not in accepted_modes
            or not isinstance(class_id, str) or not class_id):
        return dict(send_to_bin=False, class_id=None, reason="no_class", **evidence)
    if state in ("suspected_unknown", "uncertain"):
        return dict(send_to_bin=False, class_id=None, predicted_class_id=class_id,
                    reason=state, **evidence)
    selected = class_id in selected_ids
    return dict(send_to_bin=selected, class_id=class_id,
                reason="selected" if selected else "not_selected", **evidence)


def wait_for_bin_decision(run_dir, cycle_index, target, selected_ids, *, timeout_s=1.0,
                          check=None, wrist_only=False, read=read_api, clock=time.monotonic, sleep=time.sleep):
    """Wait up to timeout_s for this exposure. Polling never starts or controls devices."""
    if not isfinite(timeout_s) or timeout_s <= 0:
        raise ValueError("识别等待时间必须为正有限秒数")
    run = Path(run_dir).resolve()
    try:
        stat = (run / "events.jsonl").stat()
    except OSError:
        return dict(send_to_bin=False, class_id=None, reason="journal_unavailable", waited_s=0.)
    key = ((run, (stat.st_dev, stat.st_ino)), tuple(target.identity), int(target.sequence))
    start = clock()
    deadline = start + timeout_s
    reason = "no_matching_report"
    while True:
        if check is not None:
            check()
        remaining = deadline - clock()
        if remaining <= 0:
            break
        try:
            status = read(DISPLAY + "/api/wrist/state", timeout=min(.15, remaining))
        except (OSError, ValueError):
            reason = "recognition_unavailable"
        else:
            approach = status.get("approach") if isinstance(status, dict) else None
            report = approach.get("completed") if isinstance(approach, dict) else None
            decision = _decision(report, run, key, cycle_index, target.capture_s, selected_ids,
                                 wrist_only=wrist_only)
            if wrist_only and decision is not None and approach.get("input_policy") != "wrist_only":
                decision = {**decision, "send_to_bin": False, "class_id": None, "reason": "no_class"}
            reason = "no_matching_report"
            if decision is not None and clock() <= deadline:
                if check is not None:
                    check()
                return {**decision, "waited_s": clock() - start}
        sleep(min(.05, max(0., deadline - clock())))
    return dict(send_to_bin=False, class_id=None, reason=reason, waited_s=clock() - start)
