# Ego Sim 使用手册

[返回首页](../README.md) · [快速开始](#快速开始) · [演示说明](demos/README.md)

项目展示名为 **Ego Sim**，Python 包名保持 `ego_sim`。适合将一个静态场景的多张照片、多个任务视频整理为可检查、可迭代、可在 mjlab 中回放的重建结果。

项目仓库：[LYtingN/Ego-Sim](https://github.com/LYtingN/Ego-Sim)。

从自己的照片和视频运行到接触参考，使用 [完整请求集](../examples/contact-pipeline/plan.json) 和 [运行步骤](contact_workflow.md#从新素材运行完整主线)。计划自动绑定上游产物；回放与 G1 导出共用参考选择入口，优先读取已存在的表面接触修复，并保留原始观测。

> 当前发布范围是重建工具、运动学参考、接触拟合与验收协议。完整 RL 训练任务、机器人全身 retarget、真实抓握动力学验证和无人值守 LLM 服务不在当前实现范围。公开演示包含经授权的搬罐回放，以及 EgoHumanoid 和 HOT3D 的片段。完整采集数据、模型权重、场景资产和可执行的回放包需单独准备。

## 目录

- [三段演示](demos/README.md)
- [功能与适用范围](#功能与适用范围)
- [Agent 如何工作](#agent-如何工作)
- [快速开始](#快速开始)
- [模型与运行环境](#模型与运行环境)
- [用自己的场景运行](#用自己的场景运行)
- [验收与迭代](#验收与迭代)
- [mjlab 可视化与 demo](#mjlab-可视化与-demo)
- [输出数据与训练接口](#输出数据与训练接口)
- [代码结构与扩展](#代码结构与扩展)
- [检查与当前验证范围](#检查与当前验证范围)
- [已知结果与限制](#已知结果与限制)
- [常见问题](#常见问题)
- [许可证与致谢](#许可证与致谢)

## 功能与适用范围

| 能力 | 当前实现 |
|---|---|
| 可编辑世界 | 从可信场景模块或冻结回放组装 MJCF，分别检查默认穿透、自由静置与参考轨迹 |
| 照片重建 | Pi4 推理、点图／相机检查、多视角观察表面 mesh、原图纹理 |
| 视频背景融合 | 取帧、检测、分割、深度、相机注册、仅使用拟合视角融合；独立验证视角检查 |
| 背景 3DGS | 可选 gsplat 外观训练；固定观测表面，原生物体遮挡，独立于碰撞和轨迹；需 CUDA |
| 场景资产 | 参数化构建或导入拟合网格；独立凸碰撞部件、保留已有轨迹的组装、逐实例源视角检查 |
| 三点轨迹 | 人体与 G1 接口采用头部代理点和双腕。场景回放单独导出相机光心和双掌，缺失点保留为空 |
| 完整手 | MANO 手指、根部朝向、关节和表面 mesh；观测有效性单独保存 |
| G1 任务参考 | 保持抓握中心 XYZ，用 Dex3 几何反算腕部；独立导出头／双腕参考，不求全身 IK |
| 交互物体 | 单个选定刚体的观测、已知形状位姿拟合、轨迹导出与原生检查 |
| 手物优化 | 完整手和物体联合拟合；接触、穿透、图像一致性与时间平滑约束 |
| Agent 工具 | 固定操作目录、JSON CLI、JSONL stdin/stdout 接口、依赖检查、日志、快照、文件锁 |
| 验收 | 原生渲染、留出图像、几何与轨迹指标、绑定图像和指标哈希的视觉审阅 |
| 交付 | 逐段参考视频、mjlab 交互回放、独立 demo 包、依赖闭包保护的运行清理 |

换场景时复用工具，在 JSON 中替换素材、对象标签、尺寸先验、时间窗口和验证划分。当前几何分支仍包含家具、容器及圆柱等形状假设，不能仅凭更换标签就保证重建任意物体。复杂关节物体、可变形物体、严重遮挡及无法注册的视角可能需要新算法。

背景中的未观察表面可以保留缺失，也可以使用明确标注的补全先验；不会将先验称为实测几何。视觉 mesh 和碰撞几何具有不同用途。

### 物体支持矩阵

“有测试覆盖”指有专门的几何、流程或端到端测试。“能运行未验证”指存在通用实现，缺少该类物体的专项验证。表中的规划指单个刚体的运动学轨迹，接触指表面拟合。所有行都没有机器人自由抓握成功率认证。

| 物体类型 | 资产与装配 | 轮廓位姿拟合 | 任务规划与回放 | 表面接触 |
|---|---|---|---|---|
| 回转体中的直圆柱 | 有测试覆盖 | 有测试覆盖 | 有测试覆盖 | 能运行未验证 |
| 盒体 | 有测试覆盖 | 有测试覆盖 | 能运行未验证 | 有测试覆盖 |
| 其他通用凸网格 | 能运行未验证 | 能运行未验证 | 能运行未验证 | 能运行未验证 |
| 带把手等非凸网格 | 有测试覆盖 | 有测试覆盖 | 有测试覆盖 | 能运行未验证 |
| 关节物体 | 有测试覆盖，仅单铰链场景障碍物 | 不支持 | 不支持作为任务物体 | 不支持 |
| 可变形物体 | 不支持形变 | 不支持 | 不支持 | 不支持 |

- 圆柱后端要求已知直径和高度。其余回转体、盒体和一般刚体需要提供已定尺度的网格并选 `shape_backend=mesh`。轴对称轮廓无法确定绕轴转角。网格拟合使用凸包轮廓目标，最终掩码按三角面评分，孔洞可能影响精度。
- 非凸碰撞用独立凸部件。单凸网格专用的 `ray_chord` 抓握中心不能用于多部件。铰链只可挂在装配请求的 `moving` 实例上，同一实例不能再指定已有轨迹。入口会检查声明和已提供的基线资产，依赖实际编译和图像质量的检查仍在各阶段执行。
- 依据见[合成例子](../examples/synthetic/README.md)、[装配测试](../tests/test_scene_assets.py)、[盒体拟合、铰链和接触测试](../tests/test_contact_pipeline.py)、[非凸间隙测试](../tests/test_retarget.py)和[初始化拒绝测试](../tests/test_object_support.py)。

## Agent 如何工作

系统由一个**外层 agent**与一套**可审计的执行工具**组成。外层可以是当前 Codex/VLM，也可以由人手动执行相同协议。仓库不包含 LLM API 客户端，不需要设置 LLM API key，也不会自行启动 MCP server 或后台 agent。

```mermaid
flowchart TD
    A[照片、ego 视频与任务描述] --> B[外层 agent 检查素材与事件]
    B --> W[编写或修改 Python 场景程序]
    W --> X[world build 与原生碰撞检查]
    X --> H
    B --> C[编写场景请求 JSON]
    C --> D[status / diagnose / next]
    D --> E[选择 allowlisted step]
    E --> F[模型推理、几何或数值优化]
    F --> G[原生渲染与独立指标]
    G --> H[外层 agent 看图审阅]
    H -->|通过| I[提交绑定 SHA256 的 review]
    I --> J[下游阶段或独立 demo]
    H -->|修正场景程序并新建候选| W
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
- `plan compare comparison.json` 比较两个冻结运行，逐片段报告改善、退化和不可比原因；模板见 [comparison.example.json](../configs/comparison.example.json)，不会自动接受候选。

单条 pipeline 由 [scene_workflow.py](../ego_sim/scene_workflow.py) 管理。多阶段计划由 [workflow/plan.py](../ego_sim/workflow/plan.py) 推进：`mode: "candidate"` 使用来源验证过的候选完成组装、渲染和独立包导出；`mode: "validated"` 要求上游验收。两者均检查来源绑定，不自动接受失败候选。单视频配准失败保留为诊断，不中断其他可用视频的导出。

外层 agent 检查 `continuation.task_complete`，按 `pending_stages` 继续视觉验收和修复；`delivery.complete` 只代表包已生成。用户要求的操作轨迹、接触和验证片段必须列为计划中的必需阶段，不能在首个候选包生成后结束。

给外层 agent 的任务可以这样写：

```text
阅读 AGENTS.md 和 docs/agent_workflow.md。
检查 data/my-room 中的照片和视频联系表，明确移动物体及独立验证视频。
从通用模板创建场景请求；用 status、diagnose、next 和 allowlisted step 推进。
保持观察表面与补全先验分开；参数变动 fork 新运行。
检查原生对照后提交绑定哈希的 review。一次调查最多三套候选；
若视角或尺度证据不足，记录缺失项，不通过放宽验收门槛消除失败。
```

完整协议见 [docs/agent_workflow.md](agent_workflow.md)。

## 快速开始

用合成录制演示圆柱和带把手物体的搬运，无需模型权重或私人素材。完成环境安装后，选择[生成可编辑场景](#生成可编辑场景)或[完整审阅流程](#完整审阅流程)。

在 Linux x86-64 上使用 Python 3.11、Bash 和 [uv](https://docs.astral.sh/uv/)。Ubuntu 需要 Mesa EGL 和中文字体。请在源码目录安装，配置和示例随源码提供。

```bash
sudo apt-get install -y libegl1 libegl-mesa0 libgl1 libgl1-mesa-dri libglib2.0-0 fonts-noto-cjk
git clone https://github.com/LYtingN/Ego-Sim.git
cd Ego-Sim
uv venv --python 3.11 .venv-sim
source .venv-sim/bin/activate
uv pip install --torch-backend cpu -e '.[sim]'
export CUDA_VISIBLE_DEVICES="" MUJOCO_GL=egl EGL_PLATFORM=surfaceless LIBGL_ALWAYS_SOFTWARE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
python -m ego_sim models --preflight synthetic
```

### 生成可编辑场景

在同一终端运行下面的命令。首次 CPU 编译可能需要几分钟。再次运行时请更换 `out` 目录。

```bash
out=runs/public
python examples/synthetic/generate.py "$out" --small
python examples/synthetic/fit.py "$out"
python -m ego_sim plan run "$out/plan.json"
python examples/synthetic/score.py "$out"
python -m ego_sim world compose "$out/worlds.json" "$out/worlds"
python -m ego_sim world verify "$out/worlds/cylinder"
python -m ego_sim world verify "$out/worlds/handle"
python -m ego_sim world replay "$out/worlds/replay.json" "$out/replay"
```

打开 **`runs/public/replay/index.html`** 对照四段录制。合成数据只有右手关键点，左掌缺失是预期结果。

| 想检查什么 | 在 `runs/public/` 下打开 |
|---|---|
| 可编辑场景、视觉网格与碰撞体 | `worlds/handle/scene.xml` 或 `worlds/cylinder/scene.xml`，保留同目录的网格与纹理 |
| 初始穿透、自由静置漂移和几何来源 | 各场景的 `checks.json` 和 `provenance.json` |
| 位姿误差、三点轨迹和机器人参考 | `errors.json`、`replay/handle/handle-validation/points.csv` 和 `g1/` |

精简流程只运行自动检查。评分打印 `Scoped acceptance: False` 表示候选尚未经过人工审阅。`world verify` 校验产物哈希。完整的两次视觉审阅见[完整审阅流程](#完整审阅流程)。

### 完整审阅流程

在上方环境中用新目录生成完整分辨率的样例，分别审阅装配和轨迹。

```bash
out=runs/synthetic
python examples/synthetic/generate.py "$out"
```

查看 `runs/synthetic/inputs.jpg`。两块支撑面固定，四段各有一个物体从左向右移动。继续使用同一终端。

```bash
python examples/synthetic/fit.py "$out"
python -m ego_sim plan run "$out/plan.json"
for op in status diagnose next; do python -m ego_sim workflow "$op" --run "$out/assembly"; done
```

计划停在装配审阅。查看 `runs/synthetic/assembly/operations/assembly.review/000/comparison.jpg` 和同目录的 `review.json`，对比物体、把手与两块支撑面的投影。确认自动门槛通过且图像符合声明范围后，执行下组命令。在提示处输入审阅者名称和实际观察。若不符合，给 review.py 加 `--reject` 并停止。

```bash
python examples/synthetic/review.py "$out" assembly
python -m ego_sim plan run "$out/plan.json"
for op in status diagnose next; do python -m ego_sim workflow "$op" --run "$out/task"; done
```

查看 `runs/synthetic/task/operations/trajectory.review/000/` 下的 `comparison.jpg`、四张分段对照图及 `review.json`。按时间戳辨认各帧，最右列可能是 0 秒。旧版图注中的 can 指当前搬运物体，带把手的方块也会显示这个词。确认起始静置、抬升、放置与代理碰撞检查，按同样原则提交轨迹审阅。

```bash
python examples/synthetic/review.py "$out" task
python -m ego_sim plan run "$out/plan.json"
python examples/synthetic/score.py "$out"
python -m ego_sim demo status "$out/demo"
python -m ego_sim plan status "$out/plan.json"
```

在浏览器打开 `runs/synthetic/demo/index.html`，或直接播放 `runs/synthetic/demo/movies/handle-validation.mp4`。检查最后一条 `plan status` 的 `ready_for_use` 和 `delivery.complete` 均为 true。前一条 `demo status` 核对回放包完整性，预期 `complete=true`、`reference_only=true`、`reconstruction_accepted=false`。本例的验收范围只到装配和运动学轨迹。G1 参考在 `runs/synthetic/g1/`，真值误差在 `errors.json`。重跑请使用新的输出目录。合成例子验证几何约定、阶段衔接和验收协议，不能证明真实感知精度、手部接触或机器人抓取。[输入、留出和评分范围](../examples/synthetic/README.md)

安装后也可以使用 `ego-sim`，与 `python -m ego_sim` 是同一个入口。`models` 检查的是文件是否存在，不会加载模型；新 checkout 报告缺失权重是预期行为。

统一命令：

| 子命令 | 用途 |
|---|---|
| `world` | 编写或组装 MuJoCo 场景、核对产物、回放相机与双掌 |
| `models` | 查看主线模型资产清单 |
| `inventory` | 视频元信息、采样与联系表 |
| `photos` | 照片推理、mesh 和静态预览 |
| `bootstrap` | 照片背景基线与视频融合请求初始化 |
| `workflow` | 单条 pipeline 的状态、执行、分叉与验收 |
| `plan` | 根据跨阶段计划推进已声明的依赖 |
| `assets` | 参数化资产拟合／构建；Blender 与 preview 后端显式区分 |
| `preview` | 逐段原生视频和交互回放 |
| `demo` | 导出与检查独立 demo 包 |
| `retarget` | 导出与检查保持任务轨迹的 G1/Dex3 三点参考 |
| `cleanup` | 生成运行的依赖感知清理 |

各子命令均支持 `--help`。环境完整安装与模型来源见 [docs/installation.md](installation.md)。

## 模型与运行环境

公开样例 [HOT3D 的 CPU 安装步骤](../examples/public-loco/hot3d/README.md#cpu-setup-from-a-fresh-checkout)使用已标注的相机、手和物体轨迹，需单独申请 [MANO](https://mano.is.tue.mpg.de/)。预期能导出候选回放，装配与接触质量检查仍会失败。

按[三档安装说明与环境矩阵](installation.md#choose-an-installation-tier)选择依赖。运行 `python -m ego_sim models --preflight synthetic` 检查当前解释器，`--preflight public` 检查 [HOT3D](../examples/public-loco/hot3d/README.md)，`--preflight own` 检查自有视频的标准流程。后两档可用 `--runtimes 文件路径` 替换示例配置。退出码 1 表示相应阶段缺少依赖，逐项查看 errors、actions 和 access。

| 组件 | 职责 | 默认资产位置 |
|---|---|---|
| Pi4 | 无序照片几何 | `models/pi4/model.safetensors` |
| MoGe-3 | 视频关键帧深度 | `models/moge-3-vitl/model.pt` |
| EgoHSI3R（含检测器） | 视频相机与手部估计 | `models/egohsi3r/` |
| GroundingDINO | 文本条件检测 | `models/hf/` 中的固定 revision 缓存 |
| SAM2 | 实例遮罩与跟踪 | `models/sam2/sam2.1_hiera_tiny.pt` |
| SAM 3 / SAM 3D Objects / FoundationPose | 可选物体分割、补全网格与位姿初值；官方 GPU 冒烟、真实罐子全流程和共同评测完成；最终候选 28/50 帧通过，低于原基线 34/50，保持原默认后端 | [适配器与证据限制](object_model_adapters.md) |
| MANO 参数化资产 | 手部几何与关节 | `models/mano/MANO_RIGHT.pkl` |

[configs/model-stack.json](../configs/model-stack.json) 声明所需文件；[third_party.lock.json](../third_party.lock.json) 记录上游 revision、已知 checkpoint 哈希及本地补丁。模型文件存在检查不等于权重内容验证或 CUDA 可运行性证明。

运行时通过请求中的 `runtimes` 配置。建议将工作流／视觉、Pi4、MoGe、手部和 mjlab 分环境安装，避免上游的 Torch、Transformers 和 NumPy 版本相互覆盖。当前 Pi4 wrapper **要求 CUDA**；MoGe 的 CPU 路径仅在 `refine_steps=0` 时运行基础网络。GPU 拟合使用一个 worker；不会自动向远端 GPU 集群提交任务。

接触阶段使用 MANO 几何和数值优化，没有额外加载 ContactOpt／CPF／HOMan 接触预测网络。已导出的 demo 回放不需要推理权重，但仍需要 mjlab／MuJoCo 等运行库。

## 用自己的场景运行

公开输入的选择和实际失败记录见 [loco-manipulation 资源对比](public_loco_resources.md)。[EgoHumanoid RGB 主线](../examples/public-loco/egohumanoid/README.md) 和 [HOT3D 标定接触主线](../examples/public-loco/hot3d/README.md) 提供固定素材、相对路径请求及从原始数据到视频／G1 参考的运行步骤，不依赖维护者的旧结果。单条录制不能冒充独立的场景／接触验证集。

### 1. 准备素材与划分

需要实测尺度和独立验证集时，先看[采集与入库规范](capture_protocol.md)和[一页拍摄清单](capture_checklist.html)。封存的验证视频只核对文件哈希，不能交给下方的抽帧命令。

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

并列阶段表示依赖关系，不表示默认同时占用多个 GPU。`workflow run --max-steps N` 推进单条 pipeline；`plan run <plan.json>` 默认推进已声明的跨阶段依赖并执行 `delivery`。原生候选可先交付检查，验证不通过的结论继续保留；运行时失败须检查日志后显式重试。任务资产由 `assembly` 请求声明，观察网格、补全几何与碰撞部件分别保留。

### 3. 人体与物体轨迹

先建立包含任务对象和碰撞几何的 baseline，再按需要创建各阶段请求：

| pipeline | 模板 / 输入 | 主要步骤 |
|---|---|---|
| `three_point` | [three-point.example.json](../configs/three-point.example.json) | 推理 → 注册 → 有界插值／平滑 → 导出 → 原生检查 |
| `rigid_motion` | [rigid-motion.example.json](../configs/rigid-motion.example.json) | 物体观测 → 位姿拟合 → 导出 → 原生检查 |
| `full_hand` | [full-hand.example.json](../configs/full-hand.example.json) | 解码视频 MANO 朝向和手指 → 导出 → 检查 |
| `task_trajectory` | 带场景、事件及全部片段的任务请求 | 无机器人参与的任务空间路径拟合与检查 |
| `surface_contact` | [surface-contact.example.json](../configs/surface-contact.example.json) | 准备证据 → 手物联合拟合 → 独立验收 |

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

ContactOpt 的解析胶囊接触由一个带署名的适配器提供；CPF 区域约束和 HOMan 联合目标是方法参考。没有声称运行其完整训练／预测系统。实现范围见 [docs/contact_workflow.md](contact_workflow.md)。

## 验收与迭代

程序执行结束、自动指标通过、视觉接受、参考可回放和动态抓握成功是不同状态。

1. 检查 `status`／`diagnose` 返回的日志、缺失依赖与失败项。
2. 查看具体候选的原生对照图和独立指标。包括留出图像投影／轮廓、接触间隙、穿透、滑移、速度及源数据保留。
3. 填写 [examples/review.json](../examples/review.json)，使用实际文件的 SHA256 和具体观察；示例默认拒绝，不能原样当成通过证明。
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

默认只检查运行子目录。若还需检查散落在 `runs/` 根目录的生成网格，可在 `cleanup plan` 中用 `--include-npz mesh-a.npz mesh-b.npz` 逐个指定文件名。清理前会复核内容哈希和依赖关系。新运行引用了待删项时，需重新生成清单。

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

G1/Dex3 可使用独立的任务参考导出，逻辑与 Ego-Joint 的 `task` 模式一致：保持抓握中心完整 XYZ 和物体轨迹，腕部按手部固定偏移换算，只有 head 高度适配。填好 [请求模板](../configs/g1-retarget.example.json) 后运行：

```bash
python -m ego_sim retarget export configs/my-g1.local.json runs/my-g1-reference
python -m ego_sim retarget status runs/my-g1-reference
```

新目录中的 `g1-reference.npz` 是已转换的机器人参考，不能再次作为人体轨迹 retarget。它不改写输入 demo，仍保留来源、缺失值和时间轴。字段、头部参数及与 Ego-Joint 的输入接口差异见 [G1 参考导出](g1_retarget.md)。

对状态训练，图像轮廓门槛失败不必一概阻塞试验，但要保留数据质量记录；对视觉策略，相机和外观误差更相关。动态抓取训练必须让物体由仿真接触运动，不能每帧强制参考物体位姿后报告抓取成功。当前仓库没有完整训练入口。

## 代码结构与扩展

```text
ego_sim/
  __main__.py                统一、延迟导入的 CLI
  io.py                      公共读写、哈希与独立场景副本
  scene_workflow.py          agent 操作目录、状态与验收协议
  workflow/                  初始化、跨阶段计划、快照、模型清单和清理
  perception/                照片/视频输入、模型推理与检测分割
  geometry/                  相机、mesh、融合、参数化资产与容器
  motion/                    三点、完整手、刚体、任务轨迹与采样
  contact/                   手物联合拟合、接触目标与几何
  validation/                相机、接触、支撑、轨迹和融合独立检查
  viewer/                    mjlab 场景、渲染、回放与 demo 包
  worlds/                    可编辑 MJCF、相机绑定、外观校正与静置检查
  reference_gallery.py      旧 demo 启动脚本的兼容入口
configs/                    通用请求与模型清单
examples/                   合成示例、数据集请求、Aura 场景程序与审阅模板
scripts/                    viewer、资产构建和环境辅助入口
patches/ / licenses/         明确标注的上游补丁与声明
docs/                       安装、架构及 agent 协议
```

从 `scene_workflow.py` 看操作链，再进入相应目录。小型辅助函数和同一对象的拟合/审阅放在所属模块，例如 `motion/hands.py`、`motion/rigid.py` 和 `geometry/container.py`；拟合与验收仍是独立函数、操作和证据。

添加新后端时保留共同的数据约定和来源记录；添加新 operation 时声明依赖、运行时、影响配置与验收证据。不要复制一整套场景专用脚本。请阅读 [CONTRIBUTING.md](../CONTRIBUTING.md) 和 [架构说明](codebase_architecture.md)。

## 检查与当前验证范围

按[贡献指南](../CONTRIBUTING.md#checks)在本地使用 Python 3.11 构建源码包，核对测试文件和固定样本，再从解包目录安装并运行全部 unittest。此过程无需下载模型或录制数据。在已有开发环境里可直接运行以下检查。

```bash
python -m pip install -e '.[geometry,captures,robot]'
python -m pip check
python -m compileall -q ego_sim scripts
python -m unittest discover -s tests -p 'test_*.py' -v
ego-sim --help
python -m ego_sim --help
python -m ego_sim plan --help
python -m ego_sim demo --help
python -m ego_sim retarget --help
python -m ego_sim workflow catalog
python -m ego_sim workflow catalog --pipeline surface_contact
python -m ego_sim workflow catalog --pipeline assembly
```

测试覆盖接口、几何约定、工作流和旧运行的源码快照。请单独记录跳过项，在对应的 Torch、原生仿真或 CUDA 环境补测。真实数据的检查入口见 [公开样本说明](public_loco_resources.md)。模型替身测试只覆盖接口。用 `python -m ego_sim demo status /path/to/demo` 核验回放包完整性。重建验收另需 workflow 数值报告、独立留出视频和原生对照图。

## 已知结果与限制

| 数据与检查范围 | 结果 | 解释 |
|---|---|---|
| [合成双支撑面搬运](../examples/synthetic/README.md) | 20/20 个原生投影比较通过，4/4 段轨迹通过，完成两次视觉审阅、回放和 G1 参考导出 | 已知几何、受扰动的相机与掩码。每段只使用自身非留出帧拟合，验证坐标约定、阶段衔接和验收协议。无法推断真实感知精度或跨视频泛化。 |
| 桌面完整交付包 | 11/12 段通过采样几何检查，2/12 段通过全部自动检查 | 主要失败项为物体图像对齐。另有一段约 3.35 mm 物体与场景穿透。整包未接受。 |
| 同一桌面的规划前物体投影 | 共同开发集 34/50 帧达到 IoU 0.65 | 统计单位为帧，独立于上面的整包逐段检查。这批图像已反复用于诊断。 |
| [HOT3D 标注片段](../examples/public-loco/hot3d/README.md) | 能导出回放，装配和接触自动检查均未通过 | 个别实例轮廓、滑移及开放网格的穿透证据不足，且缺少独立录制。 |

桌面、罐子及标记的尺度尚未实测，原始素材与测量证据未公开。各场景的运动学回放和抓握中心映射都没有验证机器人自由动力学抓取。合成物体的规划误差可能大于拟合误差，请同时查看 `errors.json` 中的中位数和 P90。

## 常见问题

**是不是自动调用 Codex API 的 agent 框架？** 外层 agent 执行工具协议，代码本身没有 LLM 客户端。关闭外层会话不会留下自主重建服务。

**是否做 3DGS 或每次都用 Blender？** 场景与碰撞使用显式 mesh；可选 `appearance` 流程训练固定观测表面的 3DGS 外观，见 [公开示例](../examples/public-loco/egohumanoid/README.md#gaussian-background-appearance)。参数化资产可明确选择 Blender，默认不需要它。

**只有 CPU 能否运行？** CLI 检查、已有 demo 回放和部分几何／接触阶段可以。当前 Pi4 推理必须用 CUDA；MoGe CPU 路径需要关闭 sparse refinement，且仍须安装其依赖。

**为什么出现 `stale_outputs` 或 `stale_dependency`？** 产物或依赖与冻结哈希不一致。检查修改来源，使用新请求／新运行，不删除哈希来绕过检查。

**为什么 PID 看不到但显示运行中？** 跨进程命名空间可能看不到 worker。文件锁有效时仍视为有写入者。

**为什么优化完成但还标为候选？** 运行完成、自动指标与视觉接受是三个层次。距离变小可能同时造成图像对齐退步，因此需要独立验收。

**是不是模型越多越好？** 当前只维护五组明确分工的模型；推理缓存经哈希检查后可复用，回放不需要推理模型。

**新 checkout 为什么没有默认 demo？** 私人素材和生成资产不公开。请提供自己的输入，或在获得授权后放入一个独立 demo，并向 viewer 显式传入路径。

## 许可证与致谢

自有代码采用 [MIT](../LICENSE)。适配代码、上游补丁、外部模型和资产的边界见 [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md)。尤其是 Pi4 和 MANO 的使用条款不能由本项目的 MIT 许可证替代。

感谢 [Pi4](https://github.com/yyfz/Pi4)、[MoGe](https://github.com/microsoft/MoGe)、[EgoHSI3R](https://github.com/pmz-enterprise/egohsi3r)、[GroundingDINO](https://github.com/IDEA-Research/GroundingDINO)、[SAM2](https://github.com/facebookresearch/sam2)、[MANO](https://mano.is.tue.mpg.de/)、[mjlab](https://github.com/mujocolab/mjlab)、[DexAgent](https://github.com/dexagent1/DexAgent)、[ContactOpt](https://github.com/facebookresearch/ContactOpt)、[CPF](https://github.com/lixiny/CPF)、[HOMan](https://github.com/hassony2/homan) 和 [CoACD](https://github.com/SarahWeiii/CoACD)。

[agent-real2sim2real](https://github.com/YanjieZe/agent-real2sim2real) 是相关研究索引与阅读入口；本项目并非该仓库的代码分支或完整复现。
