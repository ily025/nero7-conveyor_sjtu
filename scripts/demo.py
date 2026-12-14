"""Synthetic, device-free interception example. All units are SI."""
import argparse
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/yidong_grasping"))
from yidong_grasping.cell.two_second.reference import EntryNotReady, Intercept, predict_entry_time
from yidong_grasping.cell.two_second.vision import simulation_grasps


def example(speed=0.25, age=0.08, reserve=0.1):
    # A top face with known dimensions and yaw in a synthetic belt frame.
    x, y = np.meshgrid(np.linspace(-.04, .04, 45), np.linspace(-.02, .02, 31))
    theta = np.deg2rad(30)
    rotation = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    xy = np.column_stack((x.ravel(), y.ravel())) @ rotation.T
    cloud = np.column_stack((xy, np.full(x.size, 0.04)))
    poses, box = simulation_grasps(cloud)
    center = poses[0][:3, 3]
    crossing = predict_entry_time(0., center[0], speed, .30, age, reserve)
    identity = np.array([1., 0., 0., 0.])
    motion = Intercept(0., age + reserve, crossing - age - reserve,
                       center, np.array([speed, 0., 0.]), np.array([.2, 0., .16]),
                       identity, identity)
    return box, motion


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--speed", type=float, default=.25, help="Belt speed in m/s")
    parser.add_argument("--age", type=float, default=.08, help="Observation age in seconds")
    parser.add_argument("--reserve", type=float, default=.1, help="Planning budget in seconds")
    args = parser.parse_args()
    try:
        box, motion = example(args.speed, args.age, args.reserve)
    except (EntryNotReady, ValueError) as error:
        parser.exit(2, f"Cannot schedule interception: {error}\n")
    print(f"Observed center (m) {np.round(box['center_world_m'], 4)}")
    print(f"Closing width (m) {min(box['extent_m'][:2]):.4f}")
    print(f"Contact at {motion.contact_s:.3f} s, position (m) {np.round(motion.contact_xyz, 4)}")
    for dt in (0., .05, .1):
        position, _ = motion.sample(motion.duration_s + dt)
        print(f"Follow +{dt:.2f} s  {np.round(position, 4)}")
