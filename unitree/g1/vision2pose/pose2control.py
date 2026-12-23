# Adapted from 4paradigm/phanthymotus-driver #693 (zichunHU, 9be59903).
"""Bounded joint execution through the current G1 operator session.

The mapper and executor share a process. No public command subscription, SDK
writer, lease or alternate replay path is exposed by this card.
"""

import numpy as np

from common.motion.envelope import IDENTITY, MotionEnvelope
from common.motion.protocol import envelope

SPEED_RAD_S = .35
RUN_NS = 20_000_000_000


class JointExecution:
    def __init__(self, motion):
        self.motion = motion
        self.arm = motion.executor
        self.active = False
        self.pending = False
        self.error = None
        self.epoch = None

    def _dispatch(self, action):
        result = self.motion.dispatch(action, {})
        if result.get("error"):
            raise ValueError(result.get("code", "motion_error"))
        return result

    def prepare(self):
        if self.active or self.arm.status()["ownership_held"]:
            raise ValueError("motion_owned")
        self.epoch = None
        self._dispatch("calibrate")
        self._dispatch("prepare_operator_session")
        self.epoch = self.arm.feedback_epoch
        self.error = None

    def engage(self, target, deadline):
        now = self.arm.clock()
        if self.active or self.pending or self.arm.status()["ownership_held"]:
            raise ValueError("motion_owned")
        if self.epoch != self.arm.feedback_epoch:
            raise ValueError("prepare_required")
        if now >= deadline:
            raise ValueError("target_stale")
        state, measured = self.motion._fresh()
        if (max(map(abs, state["feedback"]["dq"])) > .08
                or np.max(np.abs(target - measured)) > .12):
            raise ValueError("return_to_neutral")
        try:
            self._dispatch("claim")
        except Exception:
            # The SDK may have acquired authority before the reply failed.
            if self.arm.status()["ownership_held"]:
                self.active = True
                self.release()
            raise
        self.active = True
        self.last = now
        self.until = now + RUN_NS
        self.seq = 0
        self.commanded = np.array(measured)
        try:
            current, actual = self.motion._fresh()
            if (self.arm.clock() >= deadline or self.epoch != self.arm.feedback_epoch
                    or np.max(np.abs(self.commanded - actual)) > .04
                    or max(map(abs, current["feedback"]["dq"])) > .08):
                raise ValueError("changed_during_claim")
            self.commanded = np.array(actual)
        except Exception:
            self.release()
            raise

    def tick(self, goal, deadline, source_seq):
        if not self.active:
            return
        now = self.arm.clock()
        if now >= min(self.until, deadline) or self.epoch != self.arm.feedback_epoch:
            raise ValueError("tracking_expired")
        state, measured = self.motion._fresh()
        if state["state"] not in ("ready", "active") or state["release_requested"]:
            raise ValueError("control_interrupted")
        if goal.shape != (10,) or not np.isfinite(goal).all():
            raise ValueError("invalid_joint_target")
        if np.max(np.abs(self.commanded - measured)) > .18:
            raise ValueError("tracking_error")
        step = SPEED_RAD_S * min(.05, max(0., (now - self.last) / 1e9))
        command = self.commanded + np.clip(goal - self.commanded, -step, step)
        previous = state["commanded_q"] or measured
        bounds = self.motion.solver.joint_envelope(measured, previous, command.tolist())
        self.seq += 1
        packet = envelope(self.motion._lease(), seq=self.seq, source_seq=source_seq,
                          mapping_epoch=0, generated_ns=now,
                          valid_until_ns=min(deadline, self.until, now + 120_000_000),
                          mode="joint_position", values=command.tolist(), dof=10,
                          **self.motion.versions)
        record = {**{k: packet[k] for k in IDENTITY}, "schema": "motus.motion.envelope/1",
                  **bounds, "measured_ns": state["feedback"]["arm_ns"]}
        proof = MotionEnvelope.from_record(record, dof=10)
        with self.arm.lock:
            current = self.arm.status()
            if (current["state"] not in ("ready", "active")
                    or self.epoch != self.arm.feedback_epoch
                    or not proof.contains(current["feedback"]["q"])
                    or not proof.contains(current["commanded_q"])):
                raise ValueError("feedback_changed")
            self.arm.install_motion_envelope(record)
            if not self.arm.accept_control(packet):
                raise ValueError("command_declined")
        self.commanded, self.last = command, now

    def release(self):
        self.epoch = None
        if self.active:
            self.active = False
            self.pending = True
            self.arm.hold("vision2pose_stopped", release=True)
        self.poll()

    def poll(self):
        if not self.pending:
            return
        state = self.arm.status()
        if not state["ownership_held"]:
            self.pending = False
            self.error = None
            return
        op = state.get("release")
        if op and op.get("state") in ("unknown", "failed"):
            self.error = "release_unconfirmed"
            return
        if not op:
            reply = self.arm.dispatch("end_operator_session", {})
            self.error = reply.get("code") if reply.get("error") else None
