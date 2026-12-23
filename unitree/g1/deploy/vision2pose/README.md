# 用 RGB-D 骨架预览 G1 双臂动作

`vision2pose` 读取同机 Pose 的三维骨架。它按人体左右侧分别映射肩和肘，腕滚转目标保持标定值。它不控制腰、手指、腿或底盘，也不做全身平衡或避碰规划。仅面向 G1_23 固定手模型。使用其他型号前需要重新验证模型和控制接口。

本实现改编自 [#693 的 9be59903](https://github.com/4paradigm/phanthymotus-driver/pull/693)，保留躯干坐标系、骨段方向标定、有限位的逆解和关节限速思路。输入改为 [Pose #526](https://github.com/4paradigm/phanthymotus/pull/526) 的 COCO-17，执行走本仓 `MotionControl` 和 `ArmStreamExecutor`。不替换相机驱动代码，不需要 MediaPipe、额外的 Skill 或第二个 G1 进程。

## 默认预览

画布上将 `camera_rgb` 和 `camera_depth` 分别接到 `pose` 的对应输入。把 `pose` 的 `skeleton` 输出接到 `vision2pose`。只需要这四张卡。输入格式为 `sensor/pose2d`，话题以 `/poses/skeleton` 结尾。这个通道也携带三维数据，不受 `poses` 精简输出开关的影响。仅有二维数据时原 Pose 照常工作，模仿卡等待有效深度。驱动内部读取实测关节，无须接入 `joints`。

1. 启动项目，在监控选择 `tracking` 的最新一帧。默认 `profile=preview_only`。单人正对相机，让两侧肩、肘、腕和髋都在画面内，双臂自然放松，手腕与身体轮廓错开。
2. 看到 `phase=calibrate` 后，在 `vision2pose` 上选择 `calibrate` 并执行一次。它记录当前人体骨段和 G1 当前实测关节的对应关系。随后显示 `phase=preview`。
3. 看 `target_preview` 的模型和 `tracking`。小幅屈肘、抬臂、向镜头伸腕再收回，分别检查左右侧。先保持二维手腕位置大致不变，只改变深度，观察同侧肘目标角是否变化。目标角和机器人实测角是两种数据。
4. `pause` 清空标定和目标。`stop` 还会取消订阅。换线前先停卡。失去跟踪后不会自行续接，恢复后需重新标定。

## 数据和故障

- `target_preview` 为 `sensor/skeleton`。每个具名关节的 `q` 单位为弧度，顺序沿用 G1 双臂 10 轴定义，无可用目标时发送空关节列表。
- `tracking` 为 `data/json`。`wrist_forward_m` 按人体左、右顺序给出肩的光轴深度减去腕的光轴深度，单位米。正值表示腕更靠近相机。它只用于解释前后变化。映射实际使用肩肘腕完整 XYZ 和两髋构建的躯干坐标系。`target_rad` 是具名关节角目标。`accepted_frames` 是本次订阅采纳的帧数。
- `need_rgbd_skeleton` 或 `depth_not_ready` 时检查两路输入、同步、相机内参和配准声明。禁止靠假造配准绕过。两路采集时间差最多 50 ms，较早一帧距现在必须小于 550 ms。要求同机时钟和持续更新的机器人反馈。
- `need_one_person`、`missing_*`、`low_confidence_*` 时检查人数和遮挡。要求 COCO 下标 5–12 的 8 个点都有效，二维置信度至少 0.5。`target_stale` 表示上游中断或延迟过大。`last_stop` 保留上一轮中止原因到下次标定。旧时间戳、换人、骨段异常和反馈断流都会撤销跟随。

## 专用受监督配置

实机动作需由现场负责人确认 G1_23 设备、控制权独占、支撑与急停条件、手臂活动范围和周围人员位置。必须先验证默认预览。此功能没有外部进程互斥保证，不得同时运行另一份驱动、遥操、示教或其他运动程序。若不具备条件，保留默认配置。

使用同一镜像的 [supervised.yaml](supervised.yaml) 作为唯一 G1 服务的 `CONFIG_PATH=/deploy/vision2pose/supervised.yaml`。该配置只加载状态、相机和模仿卡，保留安全监控进程。它会使其他 G1 卡暂不可用，需要在约好的独占时段使用。退出后恢复原配置与镜像。不要修改共享默认配置或并行启动第二份驱动。

- 项目启动只订阅数据。先手动执行 `prepare`，等待关节模型检查通过和有效骨架，再执行 `calibrate`。保持人和机器人在标定姿态，先核对预览。仅在现场监督员许可后，由操作者输入本轮 `tracking.confirm_code` 并执行 `engage`。确认码 30 秒有效，只能使用一次。不要接入决策卡或自动触发。
- 单轮最多 20 秒，目标相对标定位置各肩俯仰、侧摆与肘屈伸最多 0.55 rad，肩偏航最多 0.20 rad。目标指令变化上限 0.35 rad/s，腕滚转不做动作映射。关节指令有效期最多 120 ms。存在机械限位、跟踪误差和动作延迟，不能视为碰撞保护。
- `phase=following` 表示请求正在处理，`applied_sequence` 表示驱动执行进度。实际动作还须观察实测关节和机器人。主动结束用 `pause`。失去目标、反馈异常、超时或项目停止时撤销此次跟随并请求交还。等待 `ownership_held=false`，现场确认设备静止后才能切换配置。若卡在 `releasing` 或出现 `release_unconfirmed`，交由现场负责人按设备流程处理，不要重试接管或重启服务。再次跟随需要新一轮准备、标定和确认。

## 离线验证

在仓库根目录运行 `python3 -m pytest -q unitree/g1/tests/test_vision2pose.py`。测试用合成骨架、模拟反馈、数值工作进程替身和 SDK 传输替身检查接口与状态机。没有验证真实力矩、机械干涉、现场控制权交还或整机跟随效果。
