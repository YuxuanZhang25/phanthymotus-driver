# Adapted from 4paradigm/phanthymotus-driver #693 (zichunHU, 9be59903).
"""Retarget COCO shoulder and elbow directions in a body-relative frame."""

from dataclasses import dataclass
from math import atan2

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

SIDES = ("left", "right")
# Maximum excursion relative to the operator's neutral calibration, in radians.
EXCURSION = np.array([.55, .55, .20, .55, 0.] * 2)


def unit(vector):
    length = np.linalg.norm(vector)
    if not np.isfinite(length) or length < 1e-6:
        raise ValueError("degenerate_direction")
    return vector / length


def align(a, b):
    cross = np.cross(a, b)
    sine = np.linalg.norm(cross)
    cosine = np.clip(np.dot(a, b), -1.0, 1.0)
    if sine > 1e-6:
        return Rotation.from_rotvec(cross * (atan2(sine, cosine) / sine))
    if cosine > 0:
        return Rotation.identity()
    basis = np.eye(3)[np.argmin(abs(a))]
    return Rotation.from_rotvec(unit(np.cross(a, basis)) * np.pi)


@dataclass(frozen=True)
class Arm:
    upper: np.ndarray
    forearm: np.ndarray


@dataclass(frozen=True)
class Pose:
    arms: dict[str, Arm]
    lengths: np.ndarray


def describe_pose(body):
    """Rows 5..12 of the COCO skeleton, in metres relative to position_3d_m."""
    shoulders, elbows, wrists, hips = np.split(body, 4)
    vertical = shoulders.mean(axis=0) - hips.mean(axis=0)
    up = unit(vertical)
    across = shoulders[0] - shoulders[1]
    lateral = across - up * np.dot(across, up)
    upper, lower = elbows - shoulders, wrists - elbows
    lengths = np.linalg.norm(np.vstack((vertical, lateral, upper, lower)), axis=1)
    if not (.15 <= lengths[0] <= .85 and .14 <= lengths[1] <= .75
            and np.all((.09 <= lengths[2:]) & (lengths[2:] <= .58))):
        raise ValueError("implausible_segments")
    left = unit(lateral)
    torso = np.stack((unit(np.cross(left, up)), left, up))
    return Pose({side: Arm(unit(torso @ upper[i]), unit(torso @ lower[i]))
                 for i, side in enumerate(SIDES)}, lengths)


class Retargeter:
    def __init__(self, robot):
        self.robot = robot
        self.baseline = None

    def calibrate(self, pose, measured):
        self.baseline = pose
        self.reference = np.array(measured, dtype=float, copy=True)
        self.offsets = {}
        self.lower = np.maximum(self.reference - EXCURSION, self.robot.limits[:, 0])
        self.upper = np.minimum(self.reference + EXCURSION, self.robot.limits[:, 1])
        if (self.reference.shape != (10,) or not np.isfinite(self.reference).all()
                or np.any(self.reference < self.lower) or np.any(self.reference > self.upper)):
            raise ValueError("reference_out_of_range")
        for side in SIDES:
            upper, forearm = self.robot.arm_directions(side, self.reference)
            human = pose.arms[side]
            self.offsets[side] = align(human.upper, upper), align(human.forearm, forearm)

    def solve(self, pose, previous):
        if np.any(np.abs(pose.lengths - self.baseline.lengths) >
                  np.maximum(.065, .3 * self.baseline.lengths)):
            raise ValueError("segment_length_changed")
        target = self.reference.copy()
        for side in SIDES:
            ix = self.robot.arm_indices[side]
            arm = pose.arms[side]
            upper_offset, forearm_offset = self.offsets[side]
            upper_goal = upper_offset.apply(arm.upper)
            forearm_goal = forearm_offset.apply(arm.forearm)
            near = previous[ix[:4]]

            def error(angles):
                target[ix[:4]] = angles
                upper, forearm = self.robot.arm_directions(side, target)
                return np.concatenate((upper - upper_goal, forearm - forearm_goal,
                                       0.02 * (angles - near)))

            lo, hi = self.lower[ix[:4]], self.upper[ix[:4]]
            result = least_squares(error, np.clip(near, lo, hi),
                                   bounds=(lo, hi), max_nfev=18)
            if not np.isfinite(result.x).all() or not np.isfinite(result.cost):
                raise ValueError("invalid_solution")
            target[ix[:4]] = result.x
        return target
