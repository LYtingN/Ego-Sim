# G1/Dex3 任务参考导出

`ego_sim.motion.retarget` 同步 Ego-Joint `stage2.video` 新增的 task 模式核心约束：保留抓握中心的世界 XYZ，在所有有效帧上换算腕部，不按身高缩放双腕，也不降低搬运高度。

```text
R_wrist(t) = R_task_palm(t) * R_palm_to_wrist
p_wrist(t) = p_task_grasp(t) - R_wrist(t) * Dex3_grip_offset[side]
```

左／右 Dex3 偏移为 `(0.133, -0.060, 0)`／`(0.133, 0.060, 0)` 米，`palm_to_wrist` 为 wxyz 四元数 `(0.5, 0.5, 0.5, 0.5)`，与 Ego-Joint 相同。几何换算不乘 `contact_weight`；接近和撤离阶段也保持任务路径。

方法参考 [Workhorse §IV-A.1](https://hybridrobotics.github.io/workhorse/static/workhorse.pdf) 的固定刚体对齐原则。本工具仍使用 head + 双腕接口，并可调整 head 高度，不是该工作的五点控制器。

当前范围是 **抓握中心保真与 G1/Dex3 腕姿参考**，head 可选。逐指开合、手指控制和全身控制暂不纳入实现或完成条件；已有 MANO 观测与接触修复继续作为源参考。

## 输入和命令

完整主线可直接在根计划的 `delivery` 中声明 `"g1": {"output": "g1-references"}`。`plan run` 从已核验的最终 demo 导出全部片段到 `g1-references/<episode-id>`，默认只处理手部；可在 `g1.settings` 使用下列参数。重复执行只复用来源、参数和哈希都匹配的完整导出。该设置不改变重建验收，也不自动执行下方的原生视频／几何诊断。以下独立命令继续支持手动选取场景。

推荐请求只填写 `scene`，指向片段的 `mjlab` 目录。`motion/reference.py` 是离屏回放、交互回放与 G1 导出的共用入口：修复区间内选择 `hand-object-trajectory.npz`，区间外使用 `task-trajectory.npz`；原始观测保留在 `episode.npz` 和 `source-reference.npz`。G1 使用修复手关节定义的抓握中心、修复掌姿和物体位姿，不再误读修复前的任务参考。

源时间轴与播放时间分开；导出采样包括任务和接触参考的全部时间点。缺失掌姿保持无效，接触修复没有覆盖的区间不会向外延伸。`grasp_center_joints` 随新产物保存，历史文件沿用 `[4, 8]`。导出报告的 `reference_selection` 和逐帧 `reference_kind` 记录实际来源，候选不会自动获得验收。

直接从源数据初始化的接触修复也可导出，无需补跑 task 阶段或生成占位文件。此时只导出接触修复覆盖的时间点，保留该参考的播放时间；源手支持由 `episode.npz` 的规范关节读取，视觉补充手不参与。缺失的另一只手保持无效。已有 task 的场景仍要求原 `source-reference.npz`，文件损坏或丢失不会触发回退。

旧 `reference_npz` / `task_npz` 接口保留。标准场景目录内的这对文件也走同一选择入口；独立命名的文件对按显式输入处理，并标记 `explicit_files`，不会假定存在未提供的接触修复。

复制并填写 [configs/g1-retarget.example.json](../configs/g1-retarget.example.json)。路径相对请求 JSON 所在目录解析，也可使用绝对路径。模板中的素材路径需要替换。

```bash
python -m ego_sim retarget export configs/my-g1.local.json runs/my-g1-reference
python -m ego_sim retarget status runs/my-g1-reference
```

输出必须是源片段目录之外的新目录。工具不改写源 NPZ、已有 demo、代码快照或已接受证据；重复输出会被拒绝。新参考的场景描述绑定上游运动、相机、手别、抓握中心定义、单位和文件哈希；不一致直接报错。历史无绑定文件继续可读，在报告中列为 `legacy_unbound_roles`。

## 头部与缺失数据

- 只处理手部时设置 `include_head: false`（示例已采用）。不读取或要求 head 数据，也不要求地面／身高测量；为兼容三点接口，head 槽保留为 NaN、有效性为 false。已有调用默认仍导出 head；只有 `include_head: true` 时下列头部参数才参与计算。
- `floor_height_m` 是源场景世界坐标中的地面 Z，默认 0。若场景原点在桌面等位置，必须填写实际地面高度；头部身高在地面以上计算，再转换回原世界坐标，手和物体不平移。
- `head_standing_height_m` 默认 1.234；`head_height_offset_m` 默认 0。如果需对齐 Ego-Joint 的特定 head 拟合，可填其截距 b；斜率 a 在身高归一化后抵消，不需要私有 mocap bank。
- `begin_time_s` 可填写源时间轴上的接入时刻，默认首帧；`head_ease_s` 默认 1 秒，仅对 head 高度平滑接入。head 的水平路径及朝向由源参考提供。
- `max_reference_gap_s` 默认 0.5 秒。头部和空闲手只在连续有效支持区间内插值，不外推或跨越显式缺失样本。工作手使用任务阶段已经修复的掌姿；不另从 mocap 库猜测手腕朝向。
- 无效任务帧保持无效；有效但由物体推断的抓握中心可以产生机器人参考，但不会因此变成观测到的人手。

这些是 Ego-Sim 数据接口的适配：同步的是抓握中心保真、Dex3 偏移及 head 独立适配；Ego-Joint 的训练、mocap 朝向查表和旧 body/own 对照分支不复制进来。相同有效输入及 head 参数下，两边的几何转换数值一致。

## 输出

| 文件／字段 | 含义 |
|---|---|
| `g1-reference.npz: poses [T,3,7]` | head、左腕、右腕；世界位置米 + wxyz；无效目标为 NaN |
| `visible [T,3]` | 参考目标有效性，不是相机可见性 |
| `source_supported [T,3]` | 源参考支持，与任务推断有效性分开 |
| `task_position / task_quat_wxyz / task_valid` | 保留的输入任务参考 |
| `object_pose [T,7] / object_valid` | 输入物体位置和旋转原样保留 |
| `target_instance`（可选标量） | 命名接触目标；缺省为主物体 `object`。`object_pose` 此时表示该目标，不能覆盖主物体轨迹 |
| `source_time_s / playback_time_s` | 源时间与可选播放时间，不混用 |
| `target_convention / robot_retargeted` | 已转换标记；不能再次作为人体输入 retarget |
| `manifest.json` | 源文件与算法哈希、机器人几何常量、输出文件哈希 |
| `validation.json` | 抓握中心误差、有效帧数及验证范围 |

`validation_scope: grasp_center_alignment` 表示只验证抓握中心几何，`hand_contact_verified: false` 保留实际接触未验证的边界。`complete` 表示导出文件完整。

轻量检查不依赖模型、私有素材、Torch 或 MuJoCo：

```bash
python -m unittest discover -s tests -p 'test_retarget.py'
```

## 原生 3D 视频

在独立的 `robot` 环境中，填写 [视频请求模板](../configs/g1-retarget-video.example.json)。`reference` 指向上述导出目录；`scene` 指向输入场景；`dex3_xml` 指向实际 Unitree Dex3 模型及其相邻 meshes，不随本工具下载。所有路径相对请求文件解析。`floor_height_m` 与导出请求保持一致，镜头位置和可选 `time_window_s` 均在请求中配置。

```bash
python3.11 -m venv .venv-robot
.venv-robot/bin/python -m pip install -e '.[robot]'
```

此环境只需 CPU 渲染依赖，不要求 mjlab、Torch 或 MANO；3DGS 外观仍需对应 CUDA 环境。MuJoCo 固定为 3.12.0，包含 [上游网格距离修复](https://github.com/google-deepmind/mujoco/issues/3383)。当前 mjlab 绑定 3.11，不能在同一环境合并 `robot` 与 `sim/contact`；既有接触环境保持不变。旧环境仍可渲染，遇到距离与最近点不一致时，诊断记录 `distance_error_frames` 和未测量值，不报告为接触。

```bash
MUJOCO_GL=egl PYOPENGL_PLATFORM=egl .venv-robot/bin/python -m ego_sim.viewer.retarget_video \
  configs/my-g1-video.local.json runs/my-g1-preview --preview
# 检查关键帧后，使用新的视频目录：
MUJOCO_GL=egl PYOPENGL_PLATFORM=egl .venv-robot/bin/python -m ego_sim.viewer.retarget_video \
  configs/my-g1-video.local.json runs/my-g1-video
```

视频左侧显示场景、任务路径、原始／G1 head，右侧为跟随工作手的近景。输出包含 MP4、关键帧和绑定源文件哈希的 `render.json`。场景使用原资产的视觉 mesh；头与手是参考几何，没有生成全身 IK。手指开合为接触权重驱动的示意模板，不是逐指 retarget 或抓握动力学验证。

同一入口还输出 `geometry.json`：使用 Dex3 文件声明的掌部／手指碰撞体，以及场景资产的独立凸碰撞部件，检查视频时间范围内全部原始参考采样。记录工作手到物体、静态与其他运动物体的有符号距离、最深穿透部件和缺失几何；不因视频帧率降低而漏掉中间参考采样。凹物体不合并为一个凸包，视觉网格不代替碰撞体。报告针对当前示意指姿，不调整手腕、物体或接触中心。

`camera_mode: "source"` 的相机参考已包含内参和图像尺寸时，直接使用这些标定值，无需再填写 `head_camera`。只有头部挂载模式需要头部外参；旧源相机缺少内参时仍需显式提供视场角。

这是指定姿态下的几何诊断，不是抓握验收：不测腕壳／前臂、自碰撞、未知背景、力闭合或全身可达性，也不证明采样间无碰撞。`hand_contact_verified` 仍为 false。缺少碰撞资产或有效参考时记录未测量，不能以零穿透代替。距离报告与视频共用源哈希；旧参考和导出验收状态保持不变。

每个视频帧的双手、主要物体、其他运动物体和相机使用同一个源采样时刻。未建立地面时可用 `render_floor: false`；手部模式下不再需要填写地面高度。

手部模式不显示 head 标记。第一视角仍可使用原始相机轨迹（`camera_mode: source`）；只有选择机器人 head 相机时才需要导出有效 head。
