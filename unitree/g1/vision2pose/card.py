# Adapted from 4paradigm/phanthymotus-driver #693 (zichunHU, 9be59903).
"""Canvas adapter. Binding the skeleton stream never acquires the robot."""

import json
from pathlib import Path
from threading import RLock

from common.vendor_runtime import action_schema, tool

from .kinematics import G1Kinematics
from .session import Session

ROOT = Path(__file__).resolve().parents[1]


def port(topic, fmt):
    return {"topic": topic, "format": fmt}


def build_control(cfg, namespace, arm_client, feedback):
    if cfg["plugins"]["vision2pose"].get("allow_execution", False) is not True:
        return None
    if (cfg.get("teleop_control", {}).get("enabled")
            or any(settings.get("enabled") for name, settings in cfg["plugins"].items()
                   if name not in ("vision2pose", "state", "camera"))):
        raise ValueError("vision2pose_requires_exclusive_profile")
    from arm_stream import ArmStreamExecutor
    from motion_control import MotionControl
    from .pose2control import JointExecution
    options = {"live_enabled": True, "servo_position": True,
               "calibration_path": str(ROOT / "motion/body23_fixed_hand.json")}
    arm = ArmStreamExecutor(options, namespace, arm_client, low_state=feedback)
    arm.public_motion_topics = False
    motion = MotionControl(dict(options), arm)
    arm.motion_control = motion
    return JointExecution(motion)


class VisionCard:
    def __init__(self, cfg, namespace, executor, arm_client, feedback):
        from rclpy.node import Node
        from rclpy.qos import QoSProfile, ReliabilityPolicy
        from std_msgs.msg import String
        if feedback is None:
            raise ValueError("vision2pose_requires_state")
        self.lock = RLock()
        self.message = String
        self.topic = self.subscription = None
        self.generation = self.ticks = 0
        self.closed = False
        self.control = build_control(cfg, namespace, arm_client, feedback)
        self.session = Session(G1Kinematics(ROOT / "motion/models/body23.urdf"), feedback, self.control)
        self.node = Node("motus_vision2pose", context=executor.context)
        self.qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        root = f"/{namespace}/vision2pose"
        self.outputs = [port(root + "/target_preview", "sensor/skeleton"),
                        port(root + "/tracking", "data/json")]
        self.preview, self.tracking = [self.node.create_publisher(String, p["topic"], 1)
                                       for p in self.outputs]
        executor.add_node(self.node)

    def get_tool(self):
        actions = {"calibrate": ([], "以当前人体姿态和 G1 实测关节为基准，开始预览"),
                   "pause": ([], "停止跟随，清除标定并交还控制权"),
                   "info": ([], "查看跟踪状态"),
                   "start": (["input_topic"], "接入 pose 的 skeleton，仅观察"),
                   "stop": ([], "停止并断开输入")}
        fields = {"input_topic": {"type": "string"}}
        if self.control:
            actions.update(prepare=([], "专用配置下检查关节控制模型，不接管"),
                           engage=(["confirm_code"], "现场监督确认后跟随双臂，最多 20 秒"))
            fields["confirm_code"] = {"type": "string", "title": "本轮标定确认码"}
        schema = action_schema(actions, fields)
        if self.control:
            schema["x-resource"] = ["arm_l", "arm_r"]
        return tool("vision2pose", "processor", "G1 双臂模仿，接入 pose 的 RGB-D 骨架",
                    schema,
                    topic_in=[port("", "sensor/pose2d")], topic_out=self.outputs)

    def start(self):
        if self.control:
            self.control.arm.start()
        self.node.create_timer(.04, self._tick)

    def stop(self):
        import time
        with self.lock:
            self._unbind()
            self.closed = True
        if self.control:
            end = time.monotonic() + 5
            while self.control.pending and time.monotonic() < end:
                self.control.poll()
                time.sleep(.02)
            result = self.control.arm.stop()
            if not result.get("authority_released"):
                raise RuntimeError("vision2pose_release_unconfirmed")
            self.control.motion.stop()

    def _unbind(self):
        self.generation += 1
        self.session.pause("stopped")
        self.session.last_rgb = self.session.last_depth = self.session.frames = 0
        self.topic = None
        if self.subscription is not None:
            self.node.destroy_subscription(self.subscription)
            self.subscription = None

    def _observe(self, msg, generation):
        with self.lock:
            if generation != self.generation or self.closed or not self.topic:
                return
            try:
                self.session.observe(json.loads(msg.data))
            except Exception as exc:
                self.session.pause(str(exc)[:100] if isinstance(exc, ValueError) else "invalid_skeleton")

    def _publish(self, publisher, value):
        publisher.publish(self.message(data=json.dumps(value, allow_nan=False)))

    def _tick(self):
        with self.lock:
            if self.closed:
                return
            try:
                self.session.tick()
                self.ticks += 1
                if self.ticks % 3 == 0 and (self.topic or self.control and self.control.pending):
                    report = self.session.status()
                    self._publish(self.preview, {"joints": [
                        {"name": k, "q": v} for k, v in report.get("target_rad", {}).items()]})
                    self._publish(self.tracking, report)
            except Exception as exc:
                self.session.pause(str(exc)[:100] if isinstance(exc, ValueError) else "controller_error")

    def _reply(self):
        state = "running" if self.topic else "idle"
        if self.control and self.control.pending:
            state = "releasing"
        return {"state": state, "topic_out": self.outputs, **self.session.status()}

    def dispatch(self, action, args):
        with self.lock:
            if action not in self.get_tool()["inputSchema"]["x-action-params"]:
                return None
            if self.closed:
                return {"error": "card_closed"}
            try:
                if action == "start":
                    topics = args.get("input_topics") or [args.get("input_topic")]
                    if (not isinstance(topics, list) or len(topics) != 1
                            or not isinstance(topics[0], str)
                            or not topics[0].endswith("/poses/skeleton")
                            or args.get("input_topic") not in (None, topics[0])):
                        return {"error": "connect_pose_skeleton"}
                    topic = topics[0]
                    if self.topic and self.topic != topic:
                        return {"error": "stop_before_rebinding"}
                    if not self.topic:
                        generation = self.generation
                        self.subscription = self.node.create_subscription(
                            self.message, topic, lambda msg: self._observe(msg, generation), self.qos)
                        self.topic = topic
                elif action == "stop":
                    self._unbind()
                    self._publish(self.preview, {"joints": []})
                    self._publish(self.tracking, self.session.status())
                elif action == "pause":
                    self.session.pause()
                elif action == "info":
                    pass
                elif not self.topic:
                    return {"error": "start_required"}
                elif action == "calibrate":
                    self.session.calibrate()
                elif action == "prepare":
                    if self.control.active or self.control.pending:
                        return {"error": "stop_control_first"}
                    self.session.pause("waiting_for_skeleton")
                    self.control.prepare()
                elif action == "engage":
                    self.session.engage(args.get("confirm_code"))
                return self._reply()
            except Exception as exc:
                reason = str(exc)[:100] if isinstance(exc, ValueError) else "action_failed"
                self.session.pause(reason)
                return {"error": reason, **self._reply()}
