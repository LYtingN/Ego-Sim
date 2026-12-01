# Ego Sim

**由 agent 操作、以证据验收的照片与第一视角视频 → mesh 场景和手物参考轨迹工具链。**

Agent-operated reconstruction of mesh scenes and hand–object references from
photos and egocentric videos, with versioned workflows and native mjlab checks.

项目展示名为 **Ego Sim**，Python 包名保持 `ego_sim`。适合将一个静态场景的多张照片、多个任务视频整理为可检查、可迭代、可在 mjlab 中回放的重建结果。

项目仓库：[LYtingN/Ego-Sim](https://github.com/LYtingN/Ego-Sim)。

> 当前发布范围是重建工具、运动学参考、接触拟合与验收协议。完整 RL 训练任务、机器人全身 retarget、真实抓握动力学验证和无人值守 LLM 服务不在当前实现范围。公开源码不包含个人场景、视频、照片、模型权重或预生成 demo。

## 目录

- [功能与适用范围](#功能与适用范围)
- [Agent 如何工作](#agent-如何工作)
- [快速开始](#快速开始)
- [模型与运行环境](#模型与运行环境)
- [用自己的场景运行](#用自己的场景运行)
- [验收与迭代](#验收与迭代)
- [mjlab 可视化与 demo](#mjlab-可视化与-demo)
- [输出数据与训练接口](#输出数据与训练接口)
- [代码结构与扩展](#代码结构与扩展)
- [测试与当前验证范围](#测试与当前验证范围)
- [常见问题](#常见问题)
- [许可证与致谢](#许可证与致谢)

## 功能与适用范围

| 能力 | 当前实现 |
|---|---|
| 照片重建 | Pi4 推理、点图／相机检查、多视角观察表面 mesh、原图纹理 |
| 视频背景融合 | 取帧、检测、分割、深度、相机注册、仅使用拟合视角融合；独立验证视角检查 |
| 静态物体 | 参数化资产与独立碰撞几何；可配置家具和容器形状先验 |
| 三点轨迹 | 头部代理点与双腕；有界缺口插值、分段平滑、原始估计保留 |
| 完整手 | MANO 手指、根部朝向、关节和表面 mesh；观测有效性单独保存 |
| 交互物体 | 单个选定刚体的观测、已知形状位姿拟合、轨迹导出与原生检查 |
| 手物优化 | 完整手和物体联合拟合；接触、穿透、图像一致性与时间平滑约束 |
| Agent 工具 | 固定操作目录、JSON CLI、JSONL stdin/stdout 接口、依赖检查、日志、快照、文件锁 |
| 验收 | 原生渲染、留出图像、几何与轨迹指标、绑定图像和指标哈希的视觉审阅 |
| 交付 | 逐段参考视频、mjlab 交互回放、独立 demo 包、依赖闭包保护的运行清理 |

换场景时复用工具，在 JSON 中替换素材、对象标签、尺寸先验、时间窗口和验证划分。当前几何分支仍包含家具、容器及圆柱等形状假设，不能仅凭更换标签就保证重建任意物体。复杂关节物体、可变形物体、严重遮挡及无法注册的视角可能需要新算法。

背景中的未观察表面可以保留缺失，也可以使用明确标注的补全先验；不会将先验称为实测几何。视觉 mesh 和碰撞几何具有不同用途。

## Agent 如何工作

系统由一个**外层 agent**与一套**可审计的执行工具**组成。外层可以是当前 Codex/VLM，也可以由人手动执行相同协议。仓库不包含 LLM API 客户端，不需要设置 LLM API key，也不会自行启动 MCP server 或后台 agent。

```mermaid
flowchart TD
    A[照片、ego 视频与任务描述] --> B[外层 agent 检查素材与事件]
    B --> C[编写场景请求 JSON]
    C --> D[status / diagnose / next]
    D --> E[选择 allowlisted step]
    E --> F[模型推理、几何或数值优化]
    F --> G[原生渲染与独立指标]
    G --> H[外层 agent 看图审阅]
    H -->|通过| I[提交绑定 SHA256 的 review]
    I --> J[下游阶段或独立 demo]
    H -->|可修复| K[修改请求并 fork 新运行]
    K --> D
    H -->|缺证据或达到候选预算| L[记录失败与缺失证据]
```

- `status` 检查阶段状态、源文件和依赖哈希；有效文件锁代表仍有写入者。
- `diagnose` 汇总失败证据和已知诊断项；不是调用 LLM 做视觉推理。
- `next` 根据依赖与执行状态给出可执行步骤；不是自动生成新算法。
- `step` 执行目录中已定义的操作，输出日志和可复核产物。
- `fork` 从新请求建立新运行，保留历史证据；不是任意修改冻结结果。
- `review` 绑定实际看过的对照图与指标文件哈希，提交限定范围的接受／拒绝结论。

单条 pipeline 由 [scene_workflow.py](ego_sim/scene_workflow.py) 管理。多阶段计划由 [end_to_end.py](ego_sim/end_to_end.py) 根据请求依赖推进，下游需要匹配的上游来源与验收状态；不会自动接受一个失败候选。

给外层 agent 的任务可以这样写：

```text
阅读 AGENTS.md 和 docs/agent_workflow.md。
检查 data/my-room 中的照片和视频联系表，明确移动物体及独立验证视频。
从通用模板创建场景请求；用 status、diagnose、next 和 allowlisted step 推进。
保持观察表面与补全先验分开；参数变动 fork 新运行。
检查原生对照后提交绑定哈希的 review。一次调查最多三套候选；
若视角或尺度证据不足，记录缺失项，不通过放宽验收门槛消除失败。
```

完整协议见 [docs/agent_workflow.md](docs/agent_workflow.md)。

## 快速开始

建议 Linux、Python 3.11。以下只安装轻量工作流依赖，**不下载权重，不运行重建，不要求 GPU**。从本仓库根目录运行；使用 editable checkout，保留 `configs/`、`scripts/`、许可证及源快照所需文件。当前没有承诺脱离源码目录的独立 wheel 或 PyPI 安装。

```bash
git clone https://github.com/LYtingN/Ego-Sim.git
cd Ego-Sim
python3.11 -m venv .venv-map
source .venv-map/bin/activate
python -m pip install -e '.[test]'

python -m ego_sim --help
python -m ego_sim models
python -m ego_sim workflow catalog
python -m ego_sim workflow catalog --pipeline surface_contact

# 无私有数据、无权重、无 GPU 的核心合约检查
python -m pytest -q tests/test_repository_contract.py tests/test_end_to_end.py
```

安装后也可以使用 `ego-sim`，与 `python -m ego_sim` 是同一个入口。`models` 检查的是文件是否存在，不会加载模型；新 checkout 报告缺失权重是预期行为。

统一命令：

| 子命令 | 用途 |
|---|---|
| `models` | 查看主线模型资产清单 |
| `inventory` | 视频元信息、采样与联系表 |
| `photos` | 照片推理、mesh 和静态预览 |
| `bootstrap` | 照片背景基线与视频融合请求初始化 |
| `workflow` | 单条 pipeline 的状态、执行、分叉与验收 |
| `plan` | 根据跨阶段计划推进已声明的依赖 |
| `assets` | 参数化资产拟合／构建；Blender 与 preview 后端显式区分 |
| `preview` | 逐段原生视频和交互回放 |
| `demo` | 导出与检查独立 demo 包 |
| `cleanup` | 生成运行的依赖感知清理 |

各子命令均支持 `--help`。环境完整安装与模型来源见 [docs/installation.md](docs/installation.md)。

## 模型与运行环境

模型按阶段使用；五组模型不等于五个 agent，也不表示只有五个内部网络。

| 组件 | 职责 | 默认资产位置 |
|---|---|---|
| Pi4 | 无序照片几何 | `models/pi4/model.safetensors` |
| MoGe-3 | 视频关键帧深度 | `models/moge-3-vitl/model.pt` |
| EgoHSI3R（含检测器） | 视频相机与手部估计 | `models/egohsi3r/` |
| GroundingDINO | 文本条件检测 | `models/hf/` 中的固定 revision 缓存 |
| SAM2 | 实例遮罩与跟踪 | `models/sam2/sam2.1_hiera_tiny.pt` |
| MANO 参数化资产 | 手部几何与关节 | `models/mano/MANO_RIGHT.pkl` |

[configs/model-stack.json](configs/model-stack.json) 声明所需文件；[third_party.lock.json](third_party.lock.json) 记录上游 revision、已知 checkpoint 哈希及本地补丁。模型文件存在检查不等于权重内容验证或 CUDA 可运行性证明。

运行时通过请求中的 `runtimes` 配置。建议将工作流／视觉、Pi4、MoGe、手部和 mjlab 分环境安装，避免上游的 Torch、Transformers 和 NumPy 版本相互覆盖。当前 Pi4 wrapper **要求 CUDA**；MoGe 的 CPU 路径仅在 `refine_steps=0` 时运行基础网络。GPU 拟合使用一个 worker；不会自动向远端 GPU 集群提交任务。

接触阶段使用 MANO 几何和数值优化，没有额外加载 ContactOpt／CPF／HOMan 接触预测网络。已导出的 demo 回放不需要推理权重，但仍需要 mjlab／MuJoCo 等运行库。

## 用自己的场景运行

### 1. 准备素材与划分

```text
data/my-room/
├── photos/                  # 至少两张有重叠的静态场景照片
└── video/
    ├── a.mp4                # 拟合视频
    ├── b.mp4                # 独立的另一段拟合视频
    └── c.mp4                # 验证视频
```

保留原始文件。先确认相机朝向、时间戳、是否 HDR、裁剪、变焦、可见的静态结构以及哪些物体移动。当前 motion decoder 对 HDR／非直角旋转会要求明确的预处理；不要将未经记录的预处理当成原始观测。

```bash
python -m ego_sim inventory data/my-room/video runs/my-room-inventory --samples 16
```

打开输出目录中的联系表并检查。背景融合请求要求至少两个不同的拟合视频和一个验证视频；同一源视频不能同时承担独立的拟合与验证证据。其他 pipeline 的划分要求有所不同，详见请求规范与检查报错。

真实尺寸已知时写入请求；未知时保留 `metric_scale_measured: false`。相机光心是当前头部轨迹的代理，未经头戴相机外参标定不能当作精确头骨坐标。

### 2. 建立静态基线与融合请求

复制模板到同一目录后编辑，保留相对路径的解释基准：

```bash
cp configs/scene-bootstrap.example.json configs/my-room.local.json
# 编辑 photos、videos、runtimes、标签及 checkpoint 路径后运行：
python -m ego_sim bootstrap configs/my-room.local.json runs/my-room-bootstrap
```

Bootstrap 运行照片流程、导出静态基线、采样视频并初始化背景工作流。它不会自动添加完整交互资产或推断所有手物事件。输出包括 `bootstrap.json`、`photo/`、`baseline/`、`inventory/`、`fusion-request.json` 和 `workflow/`。

```bash
python -m ego_sim workflow status --run runs/my-room-bootstrap/workflow
python -m ego_sim workflow diagnose --run runs/my-room-bootstrap/workflow
python -m ego_sim workflow next --run runs/my-room-bootstrap/workflow
python -m ego_sim workflow step --run runs/my-room-bootstrap/workflow --operation views.prepare
```

也可以只运行照片阶段：

```bash
python -m ego_sim photos data/my-room/photos runs/my-room-photo \
  --inference-python .venv-pi4/bin/python \
  --mesh-python .venv-map/bin/python \
  --sim-python .venv-sim/bin/python \
  --no-render
```

背景阶段的依赖顺序是：

```text
views.prepare → masks.segment / depth.infer → camera.register
              → surface.fuse → background.compose → scene.review
```

并列阶段表示依赖关系，不表示默认同时占用多个 GPU。`workflow run --max-steps N` 可以推进已准备好的步骤，但会停在失败或待审阅处。

### 3. 人体与物体轨迹

先建立包含任务对象和碰撞几何的 baseline，再按需要创建各阶段请求：

| pipeline | 模板 / 输入 | 主要步骤 |
|---|---|---|
| `three_point` | [three-point.example.json](configs/three-point.example.json) | 推理 → 注册 → 有界插值／平滑 → 导出 → 原生检查 |
| `rigid_motion` | [rigid-motion.example.json](configs/rigid-motion.example.json) | 物体观测 → 位姿拟合 → 导出 → 原生检查 |
| `full_hand` | [full-hand.example.json](configs/full-hand.example.json) | 解码视频 MANO 朝向和手指 → 导出 → 检查 |
| `task_trajectory` | 带场景、事件及全部片段的任务请求 | 无机器人参与的任务空间路径拟合与检查 |
| `surface_contact` | [surface-contact.example.json](configs/surface-contact.example.json) | 准备证据 → 手物联合拟合 → 独立验收 |

例如，编辑好完整手物请求后：

```bash
python -m ego_sim workflow init \
  --request configs/my-contact.local.json --run runs/my-room-contact
python -m ego_sim workflow next --run runs/my-room-contact
python -m ego_sim workflow step \
  --run runs/my-room-contact --operation surface_contact.prepare
```

模板中的 `runs/my-*`、视频路径和事件文件都是**待提供的输入**；模板本身不是可直接执行的示例数据集。下游的 `hand_geometry`、`hand_decoded`、registration 等路径须取自真实上游产物。物体遮罩、事件和完整手估计缺失时，不能仅靠一个空模板启动接触拟合。

当前形状拟合包含圆柱等特定分支。复杂新物体需要提供合适的形状／资产和对应算法支持，不能把背景孔洞用一个任意实体填满后直接宣称物体恢复完成。

### 4. 接触约束

`surface_contact` 联合调整手腕、手指与物体位姿，保留原始估计。目标包含接触区域、表面距离、穿透、图像一致性和时间平滑。旋转在适当的旋转表示中插值，长遮挡保持缺失；遮罩不是数值轨迹，不能用插值制造观测。

ContactOpt 的解析胶囊接触由一个带署名的适配器提供；CPF 区域约束和 HOMan 联合目标是方法参考。没有声称运行其完整训练／预测系统。实现范围见 [docs/contact_workflow.md](docs/contact_workflow.md)。

## 验收与迭代

程序执行结束、自动指标通过、视觉接受、参考可回放和动态抓握成功是不同状态。

1. 检查 `status`／`diagnose` 返回的日志、缺失依赖与失败项。
2. 查看具体候选的原生对照图和独立指标。包括留出图像投影／轮廓、接触间隙、穿透、滑移、速度及源数据保留。
3. 填写 [examples/review.json](examples/review.json)，使用实际文件的 SHA256 和具体观察；示例默认拒绝，不能原样当成通过证明。
4. 自动检查失败时不能提交接受；证据不足时记录缺失视角／尺度，不降低门槛。

```bash
# 路径从当前运行的状态/产物中取得，不能照抄某次旧运行的哈希。
sha256sum <review-folder>/comparison.jpg <review-folder>/review.json
python -m ego_sim workflow review \
  --run runs/my-room-contact --feedback inputs/my-room/review.json
```

接受决策按组件限定，例如 `accept_background_patch`、`accept_three_point_estimates`、`accept_full_hand_estimates`、`accept_rigid_motion_estimates`、`accept_task_trajectory`、`accept_surface_contact_reference`；`reject` 明确保留失败。诊断类 pipeline 不提供重建接受接口。

改变参数时建立新请求与新运行：

```bash
python -m ego_sim workflow fork \
  --from-run runs/my-room-contact \
  --request configs/my-contact-v2.local.json \
  --run runs/my-room-contact-v2
```

一次修复调查最多三套科学配置，由外层 agent 遵守候选预算。执行重试与科学配置变更是两回事；失败先读日志，禁止把不断重试当成新的证据。冻结输入、快照、已接受证据不原地编辑，阶段重用需要依赖哈希匹配。

不需要网络服务的 JSONL 工具接口：

```bash
python -m ego_sim workflow serve
```

每行一个 JSON 请求；每行返回 `{"ok": true, "result": ...}` 或错误对象。例如：

```json
{"action":"catalog","pipeline":"surface_contact"}
{"action":"status","run":"runs/my-room-contact"}
{"action":"next","run":"runs/my-room-contact"}
```

这是 stdin/stdout 服务协议，不是 MCP server，也不包含 agent 的思考循环。

## mjlab 可视化与 demo

公开源码**不附带**维护者的私有场景包。以下命令需要先完成自己的 surface-contact 运行，或取得有权使用的独立 demo。

```bash
# 按实际片段 ID 编辑 examples/gallery.json 的副本。
python -m ego_sim preview prepare examples/gallery.json runs/my-preview

# 原生离屏渲染：不需要 localhost 端口。
MUJOCO_GL=egl EGL_PLATFORM=surfaceless LIBGL_ALWAYS_SOFTWARE=1 \
  .venv-sim/bin/python -m ego_sim preview render runs/my-preview --workers 1
python -m ego_sim preview status runs/my-preview

# 导出自包含包：收集所需 mesh、轨迹、RGB 和审阅证据。
python -m ego_sim demo export runs/my-preview runs/my-final-demo
python -m ego_sim demo status runs/my-final-demo
```

`index.html` 提供逐段视频，左侧原视频观测、中间原生第一视角、右侧场景视角。**导出成功只证明播放包完整，未验收候选仍保留未验收标记。**

交互式 3D viewer：

```bash
MJLAB_PYTHON="$PWD/.venv-sim/bin/python" \
  bash scripts/view_mesh_scene.sh runs/my-final-demo 8788 task-01
```

按终端打印的地址打开页面，可切换片段、时间和视角。交互服务需要允许 localhost socket 的终端；受限环境中的 `Operation not permitted` 不是模型加载失败。可改用离屏视频查看。

清理生成运行前先检查计划：

```bash
python -m ego_sim cleanup plan --root . \
  --keep runs/my-final-demo --output /tmp/ego-sim-cleanup.json
# 阅读计划，确认保留的依赖和删除列表，再执行：
python -m ego_sim cleanup apply /tmp/ego-sim-cleanup.json
```

默认保护已接受版本、依赖闭包和活动文件锁；原始照片、视频、模型和环境不属于运行清理范围。自包含播放包不包含重新拟合所需的所有缓存，删除上游后重建需要重新执行相应阶段。

## 输出数据与训练接口

典型片段包含：

| 文件 | 内容 |
|---|---|
| `scene.json` | 对象、静态碰撞场景、资产引用、回放与来源配置 |
| `episode.npz` | 原始／导出时间轴、相机、头、双手、物体、有效性与源帧索引 |
| `full-hand.npz` | 完整手部解码产物，具体字段以阶段输出为准 |
| `task-trajectory.npz` | 任务空间位置与朝向、计划手腕、接触权重、支持标记及时间调整 |
| `hand-object-trajectory.npz` | 联合拟合后的完整手、物体位姿、接触标记与保留的原始参考 |
| `review.json` / `comparison.jpg` | 独立数值与原生视觉证据 |

主要约定：

- 世界位置以米表示，但未经实测校准的米制尺度仍是估计；所有几何须处在同一注册坐标系。
- `camera` 使用 OpenCV camera-to-world 4×4 矩阵；图像内参以像素为单位。
- 名称含 `quat_wxyz` 的四元数按 **w, x, y, z** 排列；矩阵字段不要按四元数解读。
- `hands` 通常为 `[T, 2, 21, 3]`，左右手槽位为 0／1；`hand_vertices` 为 `[T, 2, 778, 3]`。
- 接触拟合文件通常只包含当前动作手，`joints` 为 `[T, 21, 3]`，由 `side` 指明左右手。
- 各文件可有不同采样率；按 `t`、`source_time_s` 和 `playback_time_s` 对齐，不使用相同数组下标代替同步。
- 缺失值与 `hand_valid`、`source_hand_supported`、`object_valid` 等支持标记需要保留；插值不变成观测真值。

```python
from pathlib import Path
import numpy as np

path = Path("runs/my-final-demo/episodes/task-01/mjlab/hand-object-trajectory.npz")
with np.load(path, allow_pickle=False) as data:
    time_s = data["t"]
    hand_joints = data["joints"]
    object_xyz = data["object_position"]
    object_rotation = data["object_rotation"]
    observed_hand = data["source_hand_supported"]
```

这些结果可以作为状态／任务空间跟踪参考。它们没有直接给出目标机器人的控制动作，也不是可原样塞进任意 BC 或 mjlab 全身 tracking loader 的数据集。训练端仍需实现观察、动作、奖励、重置和终止条件，处理采样率、坐标与支持标记。

对状态训练，图像轮廓门槛失败不必一概阻塞试验，但要保留数据质量记录；对视觉策略，相机和外观误差更相关。动态抓取训练必须让物体由仿真接触运动，不能每帧强制参考物体位姿后报告抓取成功。当前仓库没有完整训练入口。

## 代码结构与扩展

```text
ego_sim/
  __main__.py               统一、延迟导入的 CLI
  scene_workflow.py         操作目录、运行状态、快照与审阅
  end_to_end.py             跨阶段计划与依赖约束
  scene_bootstrap.py        照片基线和融合初始化
  photo_*.py                照片几何与纹理
  fusion_*.py / video_*.py  视频观察、注册、背景融合
  motion_*.py / hand_*.py   三点与完整手
  rigid_*.py                选定刚体的观测和运动
  surface_contact*.py      完整手物接触拟合与独立验收
  reference_gallery.py     逐段原生回放
  demo_bundle.py            独立包导出与验证
  asset_maintenance.py      运行清理与依赖保护
configs/                    通用请求与模型清单
examples/                   回放请求和审阅反馈模板
scripts/                    viewer、测试和环境辅助入口
tests/                      合约、数值、几何与集成测试
patches/ / licenses/         明确标注的上游补丁与声明
docs/                       安装、架构及 agent 协议
```

添加新后端时保留共同的数据约定和来源记录；添加新 operation 时声明依赖、运行时、影响配置与验收证据。不要复制一整套场景专用脚本。请阅读 [CONTRIBUTING.md](CONTRIBUTING.md) 和 [架构说明](docs/codebase_architecture.md)。

## 测试与当前验证范围

公开 CI 只执行轻量合约测试，不下载模型或素材，不代表完整推理、原生渲染或真实场景精度已通过。完整测试需要准备好的依赖环境：

```bash
EGO_SIM_TEST_PYTHON=/path/to/prepared/bin/python bash scripts/test.sh
```

本地已有的验证记录：281 项测试通过；一个未公开的 12 段场景在代码精简前后各抽取一个时刻做原生渲染，像素一致。该记录说明精简保留了回放行为，不是通用重建 benchmark，也不是新 checkout 全量模型推理的复现结果。

同一私有案例中，11/12 通过采样几何检查，只有 2/12 通过全部自动检查；其余失败主要来自物体图像对齐，另有一个片段约 3.35 mm 物体／场景穿透。整体仍未接受。公开仓库没有附带这些私有测量证据，因此不将它们作为公开可复现性能声明。

## 常见问题

**是不是自动调用 Codex API 的 agent 框架？** 外层 agent 执行工具协议，代码本身没有 LLM 客户端。关闭外层会话不会留下自主重建服务。

**是否做 3DGS 或每次都用 Blender？** 当前主线是 mesh。参数化资产可以明确选择 Blender；默认重建流程不等于 Blender 手工建模，也没有 3DGS 训练入口。

**只有 CPU 能否运行？** 合约检查、已有 demo 回放和部分几何／接触阶段可以。当前 Pi4 推理必须用 CUDA；MoGe CPU 路径需要关闭 sparse refinement，且仍须安装其依赖。

**为什么出现 `stale_outputs` 或 `stale_dependency`？** 产物或依赖与冻结哈希不一致。检查修改来源，使用新请求／新运行，不删除哈希来绕过检查。

**为什么 PID 看不到但显示运行中？** 跨进程命名空间可能看不到 worker。文件锁有效时仍视为有写入者。

**为什么优化完成但还标为候选？** 运行完成、自动指标与视觉接受是三个层次。距离变小可能同时造成图像对齐退步，因此需要独立验收。

**是不是模型越多越好？** 当前只维护五组明确分工的模型；推理缓存经哈希检查后可复用，回放不需要推理模型。

**新 checkout 为什么没有默认 demo？** 私人素材和生成资产不公开。请提供自己的输入，或在获得授权后放入一个独立 demo，并向 viewer 显式传入路径。

## 许可证与致谢

自有代码采用 [MIT](LICENSE)。适配代码、上游补丁、外部模型和资产的边界见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。尤其是 Pi4 和 MANO 的使用条款不能由本项目的 MIT 许可证替代。

感谢 [Pi4](https://github.com/yyfz/Pi4)、[MoGe](https://github.com/microsoft/MoGe)、[EgoHSI3R](https://github.com/pmz-enterprise/egohsi3r)、[GroundingDINO](https://github.com/IDEA-Research/GroundingDINO)、[SAM2](https://github.com/facebookresearch/sam2)、[MANO](https://mano.is.tue.mpg.de/)、[mjlab](https://github.com/mujocolab/mjlab)、[DexAgent](https://github.com/dexagent1/DexAgent)、[ContactOpt](https://github.com/facebookresearch/ContactOpt)、[CPF](https://github.com/lixiny/CPF)、[HOMan](https://github.com/hassony2/homan) 和 [CoACD](https://github.com/SarahWeiii/CoACD)。

[agent-real2sim2real](https://github.com/YanjieZe/agent-real2sim2real) 是相关研究索引与阅读入口；本项目并非该仓库的代码分支或完整复现。
