# Agent 操作协议

本工具链由外层 Codex/VLM 操作。Python 提供固定操作目录、证据和验收，不内置 LLM，不开启后台无人值守 agent。

## 唯一主线

照片 → Pi4 静态基线 → 视频取帧/检测/分割/深度 → 相机注册与 mesh 融合 → 头/腕/手指与刚体运动 → 运动学任务路径 → 完整手/物体联合接触拟合 → 原生验收 → 独立 demo。

同一时刻只运行选定阶段，不同时加载全部模型。模型分工和本地文件检查见 `python -m ego_sim models`。主线只保留 Pi4、MoGe-3、EgoHSI3R、GroundingDINO、SAM2；MANO 是形状资产。桌椅/容器等几何先验须由请求明确声明，不能称为观察到的表面。

## 工作循环

1. 看原图和视频 contact sheet，确定同一物理场景、移动物体及独立 fit/validation 视频。
2. 新场景从 `configs/scene-bootstrap.example.json` 开始。其他通用请求分别为 `three-point.example.json`、`full-hand.example.json`、`rigid-motion.example.json` 和 `surface-contact.example.json`。它们的路径是待填写的模板，不是现成数据。
3. 通过 `python -m ego_sim workflow status/diagnose/next --run <run>` 检查状态。`workflow catalog` 列出允许操作。
4. 配置变动使用 `workflow fork` 创建新运行。冻结源数据、代码快照和已接受证据不得原地修改；重用仅限哈希依赖检查通过的阶段。
5. 用 `workflow step --operation <operation>` 执行。失败先读日志；显式 retry 前检查输入。文件锁有效即视为有写入者，不依赖 PID 是否可见。
6. 原生对照图需由外层 agent 检查，review 明确绑定图像和指标 SHA256。门槛失败必须拒绝或补证据，不能自动降低门槛。
7. 每次修复调查最多三套科学配置。没有足够视角或尺度证据时记录缺失项，不反复试参数。
8. 通过 `preview prepare/render` 制作逐段参考；`demo export/status` 将最终结果导出为独立包。播放完整性和重建验收是不同结论。

## 保留的流程

| pipeline | 职责 |
|---|---|
| background | 取帧、分割、深度、相机注册、融合、背景验收 |
| three_point / full_hand | 视频相机与头/腕、MANO 关节与手部朝向 |
| container / rigid_motion | 独立容器形状与交互刚体轨迹 |
| task_trajectory / surface_contact | 运动学路径和完整手/物体接触 |
| event_observations | 源视频事件与手别证据 |
| interaction_audit / camera_audit / support_audit / trajectory_audit | 独立诊断，不修改或自动接受重建 |

当前目录不含机器人桥接、全身 IK、策略训练、自由抓握验收、3DGS 训练、旧圆柱手部修复器或备用照片推理后端。`end_to_end` 保留对这些不支持请求的拒绝检查。

## 当前结果与清理

公开源码不附带私人 demo。用自己的请求生成 preview，再导出自包含 demo；交互查看用 `bash scripts/view_mesh_scene.sh <demo-path>`。包内相对路径、mesh、轨迹、RGB 与源绑定证据不依赖旧运行。

未通过的候选可以导出以便检查，但继续保留失败状态。参考回放不等于自由动力学，采样几何通过不等于连续碰撞证明，模型尺度不等于实测尺度。

生成运行使用 `python -m ego_sim cleanup plan/apply`。默认保留已接受版本与依赖，保护文件锁。用户明确授权仅保留最终 demo 时，必须先导出/验证独立包，再记录具体退役名单和原因；apply 重查哈希。原视频、照片、模型和环境不属于该运行清理工具的范围。

模型、原始素材、第三方 checkout 和本地维护记录不随源码发布。发布范围和第三方使用条款见根目录 README 与 THIRD_PARTY_NOTICES。
