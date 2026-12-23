"""Offline tests, with synthetic skeletons and no transport to a robot."""

import copy
import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS

import numpy as np
import pytest
import yaml

DRIVER = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(DRIVER))

from arm_stream import ArmStreamExecutor, MOTOR_IDS
from motion_control import MotionControl
from vision2pose.card import VisionCard, build_control
from vision2pose.kinematics import G1Kinematics
from vision2pose.motion import EXCURSION, Retargeter, describe_pose
from vision2pose.observation import NAMES, decode
from vision2pose.pose2control import JointExecution
from vision2pose.session import Session

NOW = 1_800_000_000_000_000_000
TOPIC = "/ubuntu/camera/rgb/poses/skeleton"


def skeleton(stamp=NOW, *, who=7, reach=0.0):
    # Same 2D pixels for all test frames. Only wrist depth changes.
    points = [None] * 17
    points[5:13] = [[.18, -.2, 0], [-.18, -.2, 0], [.22, .05, 0], [-.22, .05, 0],
                    [.25, .28, 0], [-.25, .28, -reach], [.14, .2, 0], [-.14, .2, 0]]
    return {"keypoint_names": [""] * 5 + NAMES + [""] * 4,
            "depth": {"state": "ok", "frame": "rgb_optical", "joint_origin": "position_3d_m",
                      "rgb_stamp_ns": str(stamp), "depth_stamp_ns": str(stamp)},
            "persons": [{"id": who, "keypoints": [[100., 200., .9] for _ in range(17)],
                         "keypoints_3d_m": points}]}


def robot():
    return G1Kinematics(DRIVER / "motion/models/body23.urdf")


def test_rgbd_changes_right_arm_only_and_is_translation_invariant():
    baseline = decode(skeleton(), NOW, NOW)
    mapper = Retargeter(robot())
    reference = np.array([0., 0., 0., 0., .2] * 2)
    mapper.calibrate(baseline.pose, reference)
    np.testing.assert_allclose(mapper.solve(baseline.pose, reference), reference, atol=1e-5)
    data = skeleton(reach=.125)
    obs = decode(data, NOW, NOW)
    target = mapper.solve(obs.pose, reference)
    assert np.max(np.abs(target[5:9])) > .1
    assert obs.wrist_forward_m == [0, .125]
    assert np.all(np.abs(target - reference) <= EXCURSION + 1e-6)
    np.testing.assert_allclose(target[:5], reference[:5], atol=1e-5)
    assert target[9] == reference[9]
    pts = np.array(data["persons"][0]["keypoints_3d_m"][5:13])
    shifted = describe_pose(pts + [.5, -.15, 2.])
    np.testing.assert_allclose(mapper.solve(shifted, reference), target, atol=1e-5)


def test_both_arms():
    neutral = decode(skeleton(), NOW, NOW)
    mapper = Retargeter(robot())
    mapper.calibrate(neutral.pose, np.zeros(10))
    data = skeleton(reach=.1)
    data["persons"][0]["keypoints_3d_m"][9][2] = -.1
    q = mapper.solve(decode(data, NOW, NOW).pose, np.zeros(10))
    assert np.max(abs(q[:4])) > .1 and np.max(abs(q[5:9])) > .1


@pytest.mark.parametrize("change", [
    lambda d: d.pop("depth"),
    lambda d: d["depth"].update(state="unregistered"),
    lambda d: d["depth"].update(joint_origin="camera"),
    lambda d: d["depth"].update(depth_stamp_ns=str(NOW - 50_000_001)),
    lambda d: d["depth"].update(rgb_stamp_ns=str(NOW + 1)),
    lambda d: d["persons"].append(d["persons"][0]),
    lambda d: d["persons"].clear(),
    lambda d: d["persons"][0]["keypoints_3d_m"].__setitem__(10, None),
    lambda d: d["persons"][0]["keypoints_3d_m"].__setitem__(5, [0, np.nan, 0]),
    lambda d: d["persons"][0]["keypoints_3d_m"].__setitem__(6, [.18, -.2, 0]),
    lambda d: d["persons"][0]["keypoints"][9].__setitem__(2, .2),
    lambda d: d["keypoint_names"].reverse(),
])
def test_bad_input_never_yields_target(change):
    data = skeleton()
    change(data)
    with pytest.raises(ValueError):
        decode(data, NOW, NOW)


def fixture_session(control=None, clock=None):
    clock = clock or [NOW]
    msg = NS(motor_state=[NS(q=0.) for _ in range(max(MOTOR_IDS) + 1)])
    low = NS(snapshot=lambda: NS(message=msg, sampled_ns=clock[0]), gaps=0)
    return Session(robot(), low, control, wall=lambda: clock[0], clock=lambda: clock[0])


class Node:
    def __init__(self, *args, **kw):
        self.messages = {}

    def create_publisher(self, typ, topic, qos):
        return NS(publish=lambda msg: self.messages.update({topic: json.loads(msg.data)}))

    def create_timer(self, dt, tick):
        self.tick = tick

    def create_subscription(self, typ, topic, callback, qos):
        self.callback = callback
        return callback

    def destroy_subscription(self, sub):
        self.callback = None


def make_card(monkeypatch):
    for name, replacement in {
        "rclpy.node": NS(Node=Node), "std_msgs.msg": NS(String=NS),
        "rclpy.qos": NS(QoSProfile=NS, ReliabilityPolicy=NS(BEST_EFFORT=1))
    }.items():
        monkeypatch.setitem(sys.modules, name, replacement)
    config = yaml.safe_load((DRIVER / "config.yaml").read_text())
    session = fixture_session()
    card = VisionCard(config, "ubuntu", NS(context=None, add_node=lambda n: None),
                      None, session.feedback)
    assert card.control is None
    card.session = session
    card.start()
    return card


def test_canvas_ports_lifecycle_no_default_motor_access(monkeypatch):
    card = make_card(monkeypatch)
    tool = card.get_tool()
    assert tool["topic_in"][0]["format"] == "sensor/pose2d"
    assert "engage" not in tool["inputSchema"]["properties"]["action"]["enum"]
    assert card.dispatch("engage", {}) is None
    assert card.dispatch("unknown", {}) is None
    assert "error" in card.dispatch("start", {"input_topic": "/poses"})
    assert card.dispatch("start", {"input_topic": TOPIC})["state"] == "running"
    callback = card.node.callback
    callback(NS(data=json.dumps(skeleton())))
    assert card.dispatch("calibrate", {})["phase"] == "preview"
    for i in range(3):
        card.node.tick()
    assert len(card.node.messages["/ubuntu/vision2pose/target_preview"]["joints"]) == 10
    assert card.node.messages["/ubuntu/vision2pose/tracking"]["profile"] == "preview_only"
    assert card.dispatch("start", {"input_topics": [TOPIC]})["phase"] == "preview"
    assert "error" in card.dispatch("start", {"input_topic": "/other/poses/skeleton"})
    assert card.dispatch("stop", {})["state"] == "idle"
    card.dispatch("start", {"input_topic": TOPIC})
    callback(NS(data=json.dumps(skeleton())))
    assert card.session.observation is None
    card.stop()


@pytest.mark.parametrize("fault", ["stale", "switch", "duplicate", "feedback", "invalid", "gap"])
def test_loss_clears_target_and_cannot_rearm(monkeypatch, fault):
    card = make_card(monkeypatch)
    clock = [NOW]
    card.session = fixture_session(clock=clock)
    card.dispatch("start", {"input_topic": TOPIC})
    card.node.callback(NS(data=json.dumps(skeleton())))
    card.dispatch("calibrate", {})
    clock[0] += 600_000_000 if fault in ("stale", "gap") else 40_000_000
    if fault == "feedback":
        card.session.feedback.gaps += 1
    if fault == "invalid":
        card.node.callback(NS(data="invalid"))
    elif fault == "stale":
        card.node.tick()
    else:
        data = skeleton(NOW if fault == "duplicate" else clock[0], who=9 if fault == "switch" else 7)
        card.node.callback(NS(data=json.dumps(data)))
    assert card.session.target is None
    assert card.session.status()["reason"]
    clock[0] += 40_000_000
    card.node.callback(NS(data=json.dumps(skeleton(clock[0]))))
    assert card.session.status()["phase"] == "calibrate"
    assert card.session.target is None


def test_exclusive_profile():
    config = yaml.safe_load((DRIVER / "deploy/vision2pose/supervised.yaml").read_text())
    assert config["safety_harness"]["enabled"]
    assert build_control(config, "g1", None, NS(gaps=0)).active is False
    for conflict in ("arm", "servo", "servo_eef", "loco", "teleop_control"):
        changed = copy.deepcopy(config)
        section = changed if conflict == "teleop_control" else changed["plugins"]
        section[conflict] = {"enabled": True}
        with pytest.raises(ValueError, match="exclusive"):
            build_control(changed, "g1", None, NS(gaps=0))


class Channel:
    def __init__(self):
        self.writes = []

    def open(self):
        pass

    def close(self):
        pass

    def forget_target(self):
        pass

    def publish_servo_position(self, q, *, weight):
        self.writes.append((list(q), weight))
        return True


class Solver:
    def __init__(self, path, velocity):
        import hashlib
        self.profile = json.loads(Path(path).read_text())
        self.profile_sha256 = hashlib.sha256(Path(path).read_bytes()).hexdigest()
        self.velocity = velocity

    def self_test(self, q):
        assert len(q) == 10

    def render(self, *args):
        return {"poses": None, "visualization": {}}

    def joint_envelope(self, measured, previous, target):
        samples = np.array([measured, previous, target])
        return {"lower": (samples.min(axis=0) - .002).tolist(),
                "upper": (samples.max(axis=0) + .002).tolist()}


def rig(monkeypatch):
    # Use the actual session, motion protocol, executor and limiter. Substitute
    # the numerical worker, clock, feedback and final SDK transport only.
    from arm_stream import LOCKED_NAMES
    now = [NOW]
    cfg = {"live_enabled": True, "servo_position": True,
           "calibration_path": str(DRIVER / "motion/body23_fixed_hand.json")}
    channel = Channel()
    def feedback():
        return {"arm_ns": now[0], "q": channel.writes[-1][0] if channel.writes else [0.] * 10,
                "dq": [0.] * 10, "locked_joints": dict.fromkeys(LOCKED_NAMES, 0.)}
    arm = ArmStreamExecutor(cfg, "ubuntu", None, snapshot=feedback,
                            clock=lambda: now[0], channel=channel)
    motion = MotionControl(cfg, arm, solver_factory=Solver)
    monkeypatch.setattr(motion, "start", lambda: None)  # manual ticks
    control = JointExecution(motion)
    session = fixture_session(control, now)
    card = make_card(monkeypatch)
    card.control, card.session = control, session
    card.dispatch("start", {"input_topic": TOPIC})
    assert card.dispatch("prepare", {})["prepared"]
    card.node.callback(NS(data=json.dumps(skeleton())))
    code = card.dispatch("calibrate", {})["confirm_code"]
    assert not arm.session_id and not channel.writes
    now[0] += 40_000_000
    card.node.callback(NS(data=json.dumps(skeleton(now[0]))))
    return card, arm, code, now, channel


def test_confirmation_is_manual_and_single_use(monkeypatch):
    card, arm, code, now, channel = rig(monkeypatch)
    assert "error" in card.dispatch("engage", {"confirm_code": "wrong"})
    assert "error" in card.dispatch("engage", {"confirm_code": code})
    assert not arm.session_id and not channel.writes


@pytest.mark.parametrize("reason", ["pause", "expired", "bad_input", "lost_feedback", "limit", "no_proof"])
def test_limit_faults_and_handback(monkeypatch, reason):
    card, arm, code, now, channel = rig(monkeypatch)
    report = card.dispatch("engage", {"confirm_code": code})
    assert report["phase"] == "following", report
    assert "confirm_code" not in report and "secret" not in json.dumps(report)
    for i in range(5):
        now[0] += 40_000_000
        card.node.callback(NS(data=json.dumps(skeleton(now[0], reach=.1))))
        card.node.tick()
        arm.tick()
        assert arm.status()["applied_sequence"] == i + 1, card.session.status()
    assert arm.status()["output_active"]
    assert 0 < max(map(abs, channel.writes[-1][0])) <= .35 * .2
    assert all(q[4] == q[9] == 0 for q, _ in channel.writes)
    if reason == "pause":
        card.dispatch("pause", {})
    elif reason == "expired":
        now[0] += 555_000_000
    elif reason == "limit":
        card.control.until = now[0]
    elif reason == "lost_feedback":
        card.session.feedback.gaps += 1
    elif reason == "no_proof":
        monkeypatch.setattr(card.control.motion.solver, "joint_envelope", lambda *a: {})
    else:
        card.node.callback(NS(data="{}"))
    card.node.tick()
    assert card.control.pending and arm.release_requested
    assert card.session.target is None
    for _ in range(70):
        now[0] += 40_000_000
        arm.tick()
        card.node.tick()
    assert not card.control.active and not card.control.pending
    assert arm.status()["release"]["authority_released"]
    assert not arm.status()["ownership_held"]
    assert channel.writes[-1][1] == 0
    card.node.callback(NS(data=json.dumps(skeleton(now[0]))))
    assert card.session.target is None
    assert "error" in card.dispatch("engage", {"confirm_code": code})


@pytest.mark.parametrize("fault", ["late_claim", "changed_mode", "moved", "late_confirmation"])
def test_no_motion_when_conditions_change(monkeypatch, fault):
    card, arm, code, now, channel = rig(monkeypatch)
    if fault == "late_claim":
        claim = arm._claim

        def late_claim():
            result = claim()
            now[0] += 600_000_000
            return result

        monkeypatch.setattr(arm, "_claim", late_claim)
    elif fault == "changed_mode":
        arm._feedback_epoch += 1
    elif fault == "moved":
        now[0] += 40_000_000
        card.node.callback(NS(data=json.dumps(skeleton(now[0], reach=.12))))
    else:
        now[0] += 31_000_000_000
    result = card.dispatch("engage", {"confirm_code": code})
    assert result.get("error")
    assert not card.control.active and not channel.writes
    assert not arm.session_id or arm.release_requested


def test_default_driver_image_contains_preview_and_profile():
    dockerfile = (DRIVER / "Dockerfile").read_text()
    assert "COPY vision2pose/ /work/vision2pose/" in dockerfile
    assert "COPY deploy/" in dockerfile
    cards = yaml.safe_load((DRIVER / "driver.yaml").read_text())["cards"]
    assert {"name": "vision2pose", "type": "processor"} in cards
