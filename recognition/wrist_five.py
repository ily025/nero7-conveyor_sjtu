"""Select and combine distinct wrist exposures before gripper closure."""

from collections import Counter
from hashlib import blake2s

import numpy as np

from multiview import View, frame_quality, fuse, select_views
from wrist_selection import associate_wrist, crop_wrist


REQUESTED_FRAMES = 5
MINIMUM_FRAMES = 4
TOP_VOTE_SHARE = .70


def fuse_wrist_votes(scored_views):
    """Give each scored exposure one top-class vote and retain graded evidence."""
    weighted_scores = fuse(scored_views)
    votes = Counter(
        min(scores, key=lambda label: (-scores[label], label))
        for scores, _ in scored_views if scores
    )
    frame_count = sum(votes.values())
    vote_share = {label: count / frame_count for label, count in votes.items()}
    combined = fuse([(vote_share, TOP_VOTE_SHARE), (weighted_scores, 1. - TOP_VOTE_SHARE)])
    return combined, weighted_scores, dict(votes)


def _distinct_candidates(track, frames):
    views = []
    candidates = {}
    seen = set()
    for candidate in track:
        # The existing detector checks the component against the ROI edges,
        # belt surround, outline, color and glare. Preserve padded native crops.
        rgb, mask = crop_wrist(frames[candidate.stamp], candidate)
        # A retransmitted frame can have a new receipt time. Include the crop
        # position so an identical-looking part at a new location still counts.
        key = candidate.crop, blake2s(np.ascontiguousarray(rgb), digest_size=12).digest()
        if key in seen:
            continue
        seen.add(key)
        visibility = candidate.evidence * min(1., candidate.margin / .20)
        views.append(View(rgb, mask, stamp=candidate.stamp, visibility=visibility))
        candidates[candidate.stamp] = candidate
    return views, candidates


def select_wrist_five(frames, roi, *, minimum_frames=MINIMUM_FRAMES):
    """Rank the entire supplied approach window. A short selection stays short."""
    track = associate_wrist(frames, roi, full_approach=True)
    views, candidates = _distinct_candidates(track, frames)
    expanded = False
    if len(views) < min(REQUESTED_FRAMES, len(frames)) and tuple(roi) != (0., 0., 1., 1.):
        # Recover contours crossing a software crop edge. Keep a single associated
        # track so detections from different objects cannot fill the frame quota.
        extended = associate_wrist(frames, roi, full_approach=True, expand_outline=True)
        alternate, alternate_candidates = _distinct_candidates(extended, frames)
        if len(alternate) > len(views):
            views, candidates = alternate, alternate_candidates
            expanded = True
    quality = {view.stamp: frame_quality(view) for view in views}
    selected = select_views(views, limit=REQUESTED_FRAMES, statistics=np.asarray(list(quality.values())))
    missing = REQUESTED_FRAMES - len(selected)
    status = "complete"
    if len(selected) < minimum_frames:
        status = "insufficient_frames"
    elif missing:
        status = "sufficient"
    selected_quality = []
    for view, weight in selected:
        candidate = candidates[view.stamp]
        sharpness, _, _, exposure = quality[view.stamp]
        selected_quality.append({
            "stamp": float(view.stamp),
            "weight": weight,
            "crop_xyxy": list(candidate.crop),
            "search_edge_gap_over_short_side": float(candidate.margin),
            "strong_outline": candidate.strong_outline,
            "sharpness_laplacian_variance": sharpness,
            "usable_brightness_fraction": exposure,
        })
    return selected, {
        "requested_frames": REQUESTED_FRAMES,
        "minimum_frames": minimum_frames,
        "expanded_outline": expanded,
        "available_frames": len(frames),
        "eligible_frames": len(views),
        "selected_frames": len(selected),
        "missing_frames": missing,
        "status": status,
        "selected_quality": selected_quality,
    }
