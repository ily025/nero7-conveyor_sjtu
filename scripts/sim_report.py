#!/usr/bin/env python3
"""Compare conveyor summaries without installing the simulator or ROS."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path


def summarize(data):
    """Recount final outcomes. An earlier settling event can be invalidated."""
    rows = data["pieces"]
    outcomes = Counter(row["outcome"] for row in rows)
    counts = {
        "fed": len(rows),
        "bilateral_contacts": sum(row["bilateral_contact_at_s"] is not None for row in rows),
        "lifted": sum(row["lifted_at_s"] is not None for row in rows),
        "placed": outcomes["placed"],
    }
    for field, expected in counts.items():
        if data[field] != expected:
            raise ValueError(f"{field}: summary says {data[field]}, rows give {expected}")
    rate = counts["placed"] / len(rows) if rows else None
    if rate is None:
        if data["success_rate"] is not None:
            raise ValueError("success_rate must be null for an empty run")
    elif data["success_rate"] is None or not math.isclose(data["success_rate"], rate):
        raise ValueError("success_rate does not match placed / fed")

    speeds = [f'{change["speed_m_s"]:g}' for change in data["belt_speed_changes"]]
    failures = ", ".join(f"{key} ×{n}" for key, n in sorted(outcomes.items()) if key != "placed")
    return [
        data["robot_model"], " → ".join(speeds), data["seed"], data["camera_hz"],
        len(rows), data["attempts"], counts["bilateral_contacts"], counts["lifted"],
        counts["placed"], f"{rate:.1%}" if rows else "—", failures or "—",
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summaries", nargs="+", type=Path, help="One or more summary.json files")
    args = parser.parse_args()
    print("| Robot | m/s | Seed | Camera Hz | Fed | Attempts | Contact | Lifted | Placed | Rate | Misses |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for path in args.summaries:
        try:
            row = summarize(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, ValueError, KeyError, TypeError) as exc:
            parser.error(f"{path}: {exc}")
        print("| " + " | ".join(map(str, row)) + " |")


if __name__ == "__main__":
    main()
