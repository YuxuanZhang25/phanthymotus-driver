# Adapted from 4paradigm/phanthymotus-driver #693 (zichunHU, 9be59903).
"""One operator, a calibrated preview and an optional supervised run."""

import secrets
import time

import numpy as np

from arm_stream import JOINT_NAMES, MOTOR_IDS
from .motion import Retargeter
from .observation import decode


class Session:
    def __init__(self, robot, low_state, control=None, *,
                 clock=time.monotonic_ns, wall=time.time_ns):
        self.robot, self.feedback, self.control = robot, low_state, control
        self.clock, self.wall = clock, wall
        self.last_rgb = self.last_depth = self.frames = 0
        self.observation = self.target = self.mapper = self.confirmation = None
        self.reason = "waiting_for_skeleton"
        self.last_stop = None
        self.gaps = low_state.gaps

    def _measured(self):
        sample = self.feedback.snapshot()
        if sample is None or not 0 <= self.clock() - sample.sampled_ns <= 200_000_000:
            raise ValueError("need_fresh_g1_feedback")
        motors = sample.message.motor_state
        q = np.array([motors[i].q for i in MOTOR_IDS], dtype=float)
        if q.shape != (10,) or not np.isfinite(q).all():
            raise ValueError("invalid_feedback")
        return q

    def pause(self, reason="paused"):
        if self.mapper:
            self.last_stop = reason
        self.mapper = self.target = self.observation = self.confirmation = None
        self.reason = reason
        if self.control:
            self.control.release()

    def _check(self):
        obs = self.observation
        if obs is None or self.clock() >= obs.deadline:
            raise ValueError("target_stale")
        if self.feedback.gaps != self.gaps:
            raise ValueError("feedback_gap")
        return self._measured()

    def observe(self, data):
        now = self.clock()
        obs = decode(data, self.wall(), now)
        if obs.rgb_ns <= self.last_rgb or obs.depth_ns < self.last_depth:
            raise ValueError("out_of_order")
        self.last_rgb, self.last_depth = obs.rgb_ns, obs.depth_ns
        if self.mapper:
            self._check()
            if self.observation.person != obs.person:
                raise ValueError("person_changed")
            target = self.mapper.solve(obs.pose, self.target)
            if self.clock() >= obs.deadline:
                raise ValueError("late_solution")
            self.target = target
        else:
            self.gaps = self.feedback.gaps
            self._measured()
        self.observation = obs
        self.frames += 1
        self.reason = None

    def calibrate(self):
        if self.control and (self.control.active or self.control.pending):
            raise ValueError("stop_control_first")
        measured = self._check()
        mapper = Retargeter(self.robot)
        mapper.calibrate(self.observation.pose, measured)
        self.mapper = mapper
        self.last_stop = None
        self.target = measured.copy()
        self.calibrated_frame = self.frames
        self.confirmation = None
        if self.control and self.control.epoch is not None:
            self.confirmation = secrets.token_hex(3)
            self.confirm_until = self.clock() + 30_000_000_000

    def engage(self, code):
        if not self.control or not self.confirmation or self.clock() >= self.confirm_until:
            raise ValueError("prepare_and_calibrate_first")
        if code != self.confirmation:
            raise ValueError("confirmation_required")
        if self.frames <= self.calibrated_frame:
            raise ValueError("wait_for_next_skeleton")
        self._check()
        self.confirmation = None
        self.control.engage(self.target, self.observation.deadline)

    def tick(self):
        if self.control:
            self.control.poll()
        if self.observation:
            self._check()
        if self.control and self.control.active:
            self.control.tick(self.target, self.observation.deadline, self.frames)

    def status(self):
        control = self.control
        phase = "calibrate" if self.observation else "waiting"
        if self.mapper:
            phase = "preview"
        if control and control.active:
            phase = "following"
        if control and control.pending:
            phase = "releasing"
        result = {"phase": phase, "reason": self.reason, "last_stop": self.last_stop,
                  "accepted_frames": self.frames,
                  "profile": "supervised" if control else "preview_only"}
        if self.observation:
            result.update(person_id=self.observation.person,
                          wrist_forward_m=self.observation.wrist_forward_m)
        if self.target is not None:
            result.update(target_rad=dict(zip(JOINT_NAMES, self.target.tolist())))
        if self.confirmation and self.clock() < self.confirm_until:
            result["confirm_code"] = self.confirmation
        if control:
            state = control.arm.status()
            result.update(ownership_held=state["ownership_held"],
                          executor_state=state["state"], applied_sequence=state["applied_sequence"],
                          execution_error=control.error or state.get("reason"),
                          prepared=control.epoch is not None)
        return result
