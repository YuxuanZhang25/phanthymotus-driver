# Adapted from 4paradigm/phanthymotus-driver #693 (zichunHU, 9be59903).
"""Forward kinematics of the G1 shoulder, elbow and wrist in the torso frame."""

from xml.etree import ElementTree

import numpy as np
from scipy.spatial.transform import Rotation

from arm_stream import JOINT_NAMES as JOINTS

from .motion import unit

ARM_NAMES = {"left": JOINTS[:5], "right": JOINTS[5:]}


class G1Kinematics:
    def __init__(self, urdf):
        root = ElementTree.parse(urdf)
        joints = {j.get("name"): j for j in root.findall("joint")}
        self.limits = np.array([[float(joints[name].find("limit").get(key))
                                 for key in ("lower", "upper")] for name in JOINTS])
        self.arm_indices = {}
        self.chains = {}
        for side, names in ARM_NAMES.items():
            self.arm_indices[side] = np.array([JOINTS.index(name) for name in names])
            chain = []
            parent = "torso_link"
            for name in names:
                joint = joints[name]
                if joint.find("parent").get("link") != parent:
                    raise ValueError(f"Unexpected G1 arm chain at {name}")
                parent = joint.find("child").get("link")
                origin = joint.find("origin")
                xyz = np.fromstring(origin.get("xyz"), sep=" ")
                rpy = np.fromstring(origin.get("rpy"), sep=" ")
                axis = unit(np.fromstring(joint.find("axis").get("xyz"), sep=" "))
                chain.append((xyz, Rotation.from_euler("xyz", rpy).as_matrix(), axis))
            self.chains[side] = chain

    def _frames(self, side, angles):
        rotation, position = np.eye(3), np.zeros(3)
        points = []
        for idx, (offset, origin, axis) in zip(self.arm_indices[side], self.chains[side]):
            position = position + rotation @ offset
            rotation = rotation @ origin
            points.append(position)
            rotation = rotation @ Rotation.from_rotvec(axis * angles[idx]).as_matrix()
        return points

    def arm_directions(self, side, angles):
        points = self._frames(side, angles)
        return unit(points[3] - points[0]), unit(points[4] - points[3])
