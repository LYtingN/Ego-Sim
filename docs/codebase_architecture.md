# 架构

| 入口 | 使用场景 | 产物 |
|---|---|---|
| `bootstrap`、`workflow`、`plan` | [从照片和视频分阶段重建](guide.md#用自己的场景运行) | 场景、轨迹、审阅记录 |
| `world build` | [运行自定义场景程序](agent_workflow.md#自主编写场景) | MJCF、依赖和来源记录 |
| `world compose` | 从已有回放装配房间 | 可编辑场景和独立碰撞体 |
| `world replay`、`preview`、`demo` | 渲染和打包 | 视频、轨迹和检查结果 |
| `retarget` | [映射到 G1 / Dex3](g1_retarget.md) | 任务参考与有效性标记 |

## 受管流程

`workflow` 管理请求、依赖、快照与审阅。`perception` 提供观测，`geometry` 构建资产，`motion` 和 `contact` 生成参考，`validation` 执行独立检查。

| pipeline | 职责 |
|---|---|
| background | 取帧、分割、深度、相机注册、融合、背景验收 |
| scan_registration | 独立扫描与录制点云的刚体配准、原生对照 |
| appearance | 固定观测表面的 3DGS 外观训练、原生对照与独立外观检查 |
| assembly | 从请求组装任务资产，原生渲染候选，保留观察网格与补全先验 |
| three_point / full_hand | 视频相机与头/腕、MANO 关节与手部朝向 |
| container / rigid_motion | 独立容器形状与交互刚体轨迹 |
| task_trajectory / surface_contact | 运动学路径和完整手/物体接触 |
| event_observations | 源视频事件与手别证据 |
| interaction_audit / camera_audit / support_audit / trajectory_audit | 独立诊断，不修改或自动接受重建 |

## 输出与坐标

| 文件 | 内容 |
|---|---|
| `scene.json` | 对象、静态碰撞场景、资产引用、回放与来源配置 |
| `episode.npz` | 原始／导出时间轴、相机、头、双手、物体、有效性与源帧索引 |
| `full-hand.npz` | 完整手部解码产物，具体字段以阶段输出为准 |
| `task-trajectory.npz` | 任务空间位置与朝向、计划手腕、接触权重、支持标记及时间调整 |
| `hand-object-trajectory.npz` | 联合拟合后的完整手、物体位姿、接触标记与保留的原始参考 |
| `review.json` / `comparison.jpg` | 独立数值与原生视觉证据 |

- 世界位置以米表示，但未经实测校准的米制尺度仍是估计。所有几何须处在同一注册坐标系。
- `camera` 使用 OpenCV camera-to-world 4×4 矩阵。图像内参以像素为单位。
- 名称含 `quat_wxyz` 的四元数按 **w, x, y, z** 排列。矩阵字段不要按四元数解读。
- `hands` 通常为 `[T, 2, 21, 3]`，左右手槽位为 0／1。`hand_vertices` 为 `[T, 2, 778, 3]`。
- 接触拟合文件通常只包含当前动作手，`joints` 为 `[T, 21, 3]`，由 `side` 指明左右手。
- 各文件可有不同采样率。按 `t`、`source_time_s` 和 `playback_time_s` 对齐，不使用相同数组下标代替同步。
- 缺失值与 `hand_valid`、`source_hand_supported`、`object_valid` 等支持标记需要保留。插值不变成观测真值。

下游通过 `motion/reference.py` 读取参考。接触区间使用修复轨迹，其余时间沿用任务轨迹。源观测和插值标记一并保留。

## 物体支持矩阵

“有测试覆盖”指有专门的几何、流程或端到端测试。“能运行未验证”指存在通用实现，缺少该类物体的专项验证。表中的规划指单个刚体的运动学轨迹，接触指表面拟合。所有行都没有机器人自由抓握成功率认证。

| 物体类型 | 资产与装配 | 轮廓位姿拟合 | 任务规划与回放 | 表面接触 |
|---|---|---|---|---|
| 回转体中的直圆柱 | 有测试覆盖 | 有测试覆盖 | 有测试覆盖 | 能运行未验证 |
| 盒体 | 有测试覆盖 | 有测试覆盖 | 能运行未验证 | 有测试覆盖 |
| 其他通用凸网格 | 能运行未验证 | 能运行未验证 | 能运行未验证 | 能运行未验证 |
| 带把手等非凸网格 | 有测试覆盖 | 有测试覆盖 | 有测试覆盖 | 能运行未验证 |
| 关节物体 | 有测试覆盖，仅单铰链场景障碍物 | 不支持 | 不支持作为任务物体 | 不支持 |
| 可变形物体 | 不支持形变 | 不支持 | 不支持 | 不支持 |

圆柱需要直径和高度，轴向转角无法由轮廓确定。其他刚体使用定尺度网格和 `shape_backend=mesh`。拟合用凸包轮廓，评分用三角面掩码。非凸碰撞须分解为多个凸部件，多部件不适用 `ray_chord`。单铰链仅支持未指定轨迹的 `moving` 实例。

## 从冻结回放构建可编辑的房间

安装 `.[worlds]` 和 Noto Sans CJK。准备[回放请求](../examples/point-review.json)引用的本地源文件，按拟合画面编辑[房间描述](../examples/interiors.json)。路径相对请求文件。每次使用新输出目录。

- `anchor` 指定坐标锚点，`retain` 列出保留的静态资产，`attach` 将零件绑定到运动体。长度用米，角度用弧度，圆柱用半径和高度。
- `fit_episode` 和 `fit` 限定外观拟合的片段与采集编号。镜像纹理、不可见面和补全家具须标为推断。

```bash
export MUJOCO_GL=egl EGL_PLATFORM=surfaceless LIBGL_ALWAYS_SOFTWARE=1
python -m ego_sim world compose examples/interiors.json runs/rooms
python -m ego_sim world verify runs/rooms/chair
python -m ego_sim world replay runs/rooms/replay.json runs/rooms-review
```

保留 `scene.xml` 同目录的网格和纹理。`provenance.json` 记录来源与假设，`appearance.json` 记录颜色校正。`checks.json` 记录两秒自由静置漂移和超过 1 cm 的初始跨装配体穿透。运动中碰撞和抓取需另测。

## 跨场景回放和几何检查

已有独立回放包或配套的 `scene` 和 `environment` 时，可直接渲染。输出包含源画面，分享时遵守原始素材许可。

```bash
MUJOCO_GL=egl python -m ego_sim world replay examples/point-review.json runs/my-review
```

打开 `index.html` 查看对照，`frames.json` 记录采样时间差和覆盖率。`--preview` 抽四帧检查构图。`points.csv` 按秒记录相机光心和左右掌心的世界坐标及来源。无效坐标留空。相机光心仅作为头部代理。

要检查稠密几何，对明确标为拟合的片段运行平面扫描。用资产转台对照视觉网格与碰撞体。

```bash
MUJOCO_GL=egl python -m ego_sim.worlds.episode_depth runs/rooms/replay.json chair \
  path/to/manifest.json runs/rooms-depth
MUJOCO_GL=egl python -m ego_sim.viewer.asset_turntable path/to/asset.npz runs/my-asset
```
