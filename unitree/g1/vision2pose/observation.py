"""Accept only the full, time-paired skeleton published by Pose (#526)."""

from dataclasses import dataclass

import numpy as np

from .motion import Pose, describe_pose

MAX_AGE_NS = 550_000_000
MAX_SKEW_NS = 50_000_000
NAMES = [f"{side}_{joint}" for joint in ("shoulder", "elbow", "wrist", "hip")
         for side in ("left", "right")]


@dataclass(frozen=True)
class Observation:
    person: int
    rgb_ns: int
    depth_ns: int
    deadline: int
    pose: Pose
    wrist_forward_m: list


def decode(data, wall_ns, now):
    if not isinstance(data, dict) or not isinstance(data.get("depth"), dict):
        raise ValueError("need_rgbd_skeleton")
    depth = data["depth"]
    if depth.get("state") != "ok":
        raise ValueError("depth_not_ready")
    if (depth.get("frame") != "rgb_optical" or depth.get("joint_origin") != "position_3d_m"
            or data.get("keypoint_names", [])[5:13] != NAMES):
        raise ValueError("wrong_skeleton_frame")
    stamps = [depth.get(name) for name in ("rgb_stamp_ns", "depth_stamp_ns")]
    if not all(isinstance(s, str) and s.isdecimal() and len(s) <= 20 for s in stamps):
        raise ValueError("invalid_stamp")
    rgb, z = map(int, stamps)
    age = wall_ns - min(rgb, z)
    if (min(rgb, z) <= 0 or abs(rgb - z) > MAX_SKEW_NS
            or max(rgb, z) > wall_ns or age >= MAX_AGE_NS):
        raise ValueError("stale_or_unpaired")
    persons = data.get("persons")
    if not isinstance(persons, list) or len(persons) != 1:
        raise ValueError("need_one_person")
    person = persons[0]
    if not isinstance(person, dict) or type(person.get("id")) is not int or person["id"] < 0:
        raise ValueError("invalid_track")
    pixels, metric = person.get("keypoints"), person.get("keypoints_3d_m")
    if not (isinstance(metric, list) and len(metric) == 17
            and isinstance(pixels, list) and len(pixels) >= 17):
        raise ValueError("need_coco17")
    for i in range(5, 13):
        for row in (metric[i], pixels[i]):
            if not (isinstance(row, list) and len(row) == 3
                    and all(type(v) in (float, int) and np.isfinite(float(v)) for v in row)):
                raise ValueError(f"missing_{NAMES[i - 5]}")
        if not .5 <= pixels[i][2] <= 1:
            raise ValueError(f"low_confidence_{NAMES[i - 5]}")
    body = np.asarray(metric[5:13], dtype=float)
    # Positive when the wrist is closer to the camera than its shoulder.
    forward = np.round(body[:2, 2] - body[4:6, 2], 3).tolist()
    return Observation(person["id"], rgb, z, now + MAX_AGE_NS - age,
                       describe_pose(body), forward)
