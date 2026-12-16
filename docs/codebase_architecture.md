# 架构与通用范围

仓库是一套配置驱动的重建工具链，由外层 agent 看图和决策；没有嵌入式 LLM 或无人值守自动修代码服务。

本次公开移动操作实跑暴露的主要问题是任务世界没有被完整构建：未分割的照片面片被作为静态背景，物体级几何、支撑和运动阶段被跳过。可播放头手轨迹不能弥补这些缺失。主线应输出可编辑的任务世界，然后将 ego 参考接入该世界。

参考 [Agentic Real2Sim](https://github.com/agentic-real2sim/agentic_real2sim) 的视觉处理、几何先验、场景修复和仿真反馈阶段，以及 [WorldMirror](https://arxiv.org/abs/2610.31834) 的相机锚定背景／支撑／交互资产分层。其机器人数据通常还带标定或机器人状态；单目 ego 的尺度、相机和手部不确定性需要单独处理。保留 [Real2Worlds2Real](https://github.com/real2worlds2real/real2worlds2real/blob/main/end_to_end/docs/reconstruction.md) 的可编辑物体、原生拟合与检查闭环，机器人策略开发不属于当前终点。

后续收敛按以下顺序验证，不用更多状态文件代替几何修复：

1. **背景分离**：同一套源图排除同时用于融合、贴图和相机静态匹配；agent 审查误检后修提示。照片路径已接入这一流程。
2. **任务资产**：按源图清单独立建桌面／地面支撑、物体、容器及运动部件；复用 `assets.build → scene.assemble → assembly.review`，加入通用拟合工具时直接服务这些资产。每个参与者必须有轮廓观测，缺面用标注先验补全。
3. **共享运动**：在固定坐标、时间和像素约定中恢复物体位姿及抓取／释放事件；相机失败回到配准，物体失败回到资产／跟踪。背景换外观不应改变 ego 参考。
4. **接触与交付**：接触中心依赖经过修复的物体参考，G1 导出保留其世界 XYZ；逐指控制和全身策略仍不扩入主线。固定同一源片段比较原生渲染、几何接触和参考保真。

背景 3DGS 通过 `geometry/appearance.py` 拟合与检查，`viewer/splats.py` 对接原生相机和可见性。默认 `appearance.mode: "surface"` 保留固定网格锚点；`"reconstruction"` 从配准深度初始化跨视角一致的点，优化位置、方向、尺度与外观，并自适应增密／裁剪。训练只使用 fit 视角，深度仍是单目预测；它不改桌面碰撞、容器、运动部件或接触参考，也不代表未观察表面已恢复。

| 层 | 代码/配置 | 职责 |
|---|---|---|
| 外层 agent | AGENTS.md、agent_workflow.md | 看证据、诊断、选择操作与新请求、提交 scoped review |
| 工作流 | scene_workflow.py、workflow/plan.py | 固定操作目录、依赖、文件锁、快照、哈希、失败状态与验收 |
| 数值模块 | 照片/视频、MANO、刚体、surface_contact | 重建与拟合，不自行加载 LLM |
| 交付 | viewer/gallery.py、viewer/bundle.py | 原生回放、独立资源包、逐文件验证 |

统一入口是 `python -m ego_sim`。它按子命令延迟导入组件；`--help` 和 `models` 不导入推理或仿真库。以统一 CLI 和 workflow 操作目录作为维护接口；内部模块可以随收敛调整。旧运行继续使用其冻结的源码快照，不把旧命令改指向新实现。

根目录只放包入口、公共 IO 和 agent 协议；其余实现分成七组。先按职责找目录，再按对象或阶段找模块：

| 目录 | 内容 |
|---|---|
| `workflow/` | 场景 bootstrap、跨阶段计划、快照、模型清单及运行清理 |
| `perception/` | 输入整理、神经模型适配、照片和视频推理、检测分割 |
| `geometry/` | 相机注册/修正、mesh、背景融合、参数化物体与碰撞资产 |
| `motion/` | 头/手/物体恢复、缺失数据处理、轨迹规划、连续采样与 G1 任务参考导出 |
| `contact/` | MANO、接触目标、手物联合拟合和事件输入 |
| `validation/` | 独立证据和数值/原生检查；不自动接受拟合 |
| `viewer/` | mjlab 场景、离屏渲染、交互回放、demo 包 |

同一功能的过细拆分已合并：手和刚体各自的拟合/审阅归入 `motion/hands.py`、`motion/rigid.py`，容器归入 `geometry/container.py`；连续回放采样统一在 `motion/playback.py`。这些文件仍保留独立的拟合与 review 函数，使用原来的操作名及验收数据。

接触拟合和独立验证共用的线性／旋转先验插值也归入 `motion/playback.py`，验证器不再为了采样去导入拟合器。先验插值可以夹到端点；观测相机回放仍禁止外推，缺口与观测语义没有合并。

`motion/reference.py` 负责跨阶段参考选择与语义检查，离屏回放、交互回放和 G1 导出使用同一入口。task/contact 文件保持分开；修复区间内使用表面接触结果，其他区间沿用任务参考。新产物绑定源运动、相机、手别、抓握中心定义及坐标／单位／时间约定。旧文件兼容读取并标记缺少新绑定的范围。

完整示例在 `examples/contact-pipeline/`。计划从已验证的 scene/operation 输出填入缺省的下游路径，显式错误路径不会被替换，冻结请求不重写。`endpoint: contact` 防止交付提前结束于 task 或 assembly。跨阶段 CPU 测试覆盖参考传递，外部神经推理及接触精度仍需用实际数据验证。

照片坐标来源随场景的 `background.photo_reference` 传递；需要照片定位的阶段自动继承，显式冲突在根计划和 workflow 初始化前失败。手部、物体、任务和接触阶段不再要求它们不使用的照片输入。旧场景没有来源记录时，定位阶段仍需显式参考，不能推测坐标关系。

逐视频 operation 绑定支持 `videos.*.<field>` 与 `{episode}`，按片段 ID 选择完成的操作输出。示例的手部与接触输入不再逐视频重复下标绑定；视频重排和推理重试不会改变对应关系。入口同时检查源视频、划分和可用时间范围，错误的显式路径仍失败。

交付也沿用同一上游：默认从最后一个必需阶段读取 scene、review 和 sim runtime，并使用根计划的片段清单。示例不再另写重复的 gallery 文件或依赖 `operations/.../000`。显式旧请求仍校验上游与交付哈希；导出成功不改变验收状态。

`io.py` 只管理 JSON/NPZ、哈希和独立场景副本；严格 JSON 与原子写入各自保留原有语义。跨目录使用显式包导入，模型加载保留在需要推理的操作内。

新快照递归保存包目录和相对路径哈希。执行旧运行时，使用旧快照的命令构造器，不改写旧源文件或证据。根目录的 `reference_gallery.py` 仅兼容已导出且不可修改的 demo 启动脚本；新导出使用统一 CLI。

重复的旧罐子拟合、摆放修复、视频注册入口和早期预览器已移除。拟合、独立验证和来源检查各自执行。[本地检查](../CONTRIBUTING.md#checks)包括编译、CLI 检查和标准库 unittest，覆盖 retarget 几何、逐视频失败隔离、候选依赖绑定与组装时原轨迹不变。

场景构建参考 [Real2Worlds2Real](https://github.com/real2worlds2real/real2worlds2real/blob/main/end_to_end/docs/reconstruction.md) 的资产构建、组装、对照修复分工。`geometry/parametric.py` 构建局部资产，`kind: "reconstruction"` 通过 `geometry/object_reconstruction.py` 用固定相机和物体参考拟合有界 visual hull、投影可见纹理并保留原碰撞体；`geometry/assembly.py` 将资产放入已有坐标系并保留运动；`validation/assembly.py` 以固定源相机评估逐实例掩码。已有参数化模型和独立拟合网格共用同一构建清单，旧罐子场景导出及专用家具拟合入口已移除。新运行冻结操作目录及 Blender 导出脚本，旧运行保持原操作依赖。房间参数全部留在请求里；没有新调度框架。`workflow/plan.py` 将候选构建、质量验收和最终交付分开，支持一次运行推进并导出。一个片段缺少配准证据不会丢弃其他片段，完整请求清单及失败原因继续保留。

计划的 `continuation` 明确报告未完成阶段和缺失片段，外层 agent 继续执行／审图／修复。静态匹配可选择带双向与纹理检查的近视角光流，仍使用相同 PnP 门槛。任务参考保留物体坐标中的抓握偏移，支撑规划使用场景重力；接触距离查询复合碰撞部件的实体并集。原生凸距离出现负值时，只有严格的分离投影证明才可排除误报，不按经验阈值隐藏穿透。

`motion/retarget.py` 同步 Ego-Joint 的任务空间对齐原则，用 NumPy/SciPy 实现，不引入训练包或模拟器依赖。它以明确的任务参考为输入，保持抓握中心与物体路径，按 Dex3 偏移生成腕部目标，仅调整 head 高度；独立输出已有转换标记和来源哈希。它不替换人手接触拟合，也不执行全身 IK 或动态抓取验收。

## 通用的部分

场景素材、标签、几何参数、事件时间、fit/validation 划分、运行预算与验收阈值来自 JSON。共用同一套相机/mesh/手物轨迹接口和证据检查。新场景不会生成一份专用 Python 修复脚本。

当前支持的是静态背景、选定的刚体和 MANO 手模型。照片 bootstrap 仅生成背景基线；交互资产、手物事件和尺度仍需配置或观察。复杂关节物体、可变形物体、严重遮挡和无法注册的视频可能需要扩展算法；不保证只改配置就能自动重建任意场景。

## 模型边界

只保留一套主线模型，见 `configs/model-stack.json`。EgoHSI3R 内含其手部检测器，五组模型不等于只有五个内部网络。MANO 是参数化几何，接触拟合使用解析几何与数值优化，未再加载 ContactOpt/CPF/HOMan 的预测网络。实际接入范围见 `contact_workflow.md`。

最终 demo 是预计算结果，播放不需要推理权重。Python/mjlab/Viser 等运行库仍需要安装。软件环境保留隔离，避免为了少一个目录破坏 Torch/CUDA 兼容性。

本次删除了未用于当前主线的 MapAnything、ViDiHand、Hunyuan3D 权重及旧 GPU overlay；保留 Pi4、MoGe、EgoHSI3R、SAM2、GroundingDINO 和单独的 MANO 资产。旧机器人和早期重复修复器已退出活跃代码；当前 3DGS 使用独立 gsplat runtime，不恢复旧训练分支。原始素材及最终 demo 不改写。

## 与相关工作的定位比较（2026-12-04）

从 [Agent × Real2Sim2Real 文献清单](https://github.com/YanjieZe/agent-real2sim2real) 选取与本仓库最接近的八项工作，查阅其原论文。以下是功能与证据范围比较；没有在相同输入、预算和评价器上复现这些方法，不能据此声称效果领先。清单是论文索引，本身不是可运行的 agent 框架。

| 工作 | 已展示的 workflow / 能力 | Ego Sim 对照与应吸收的部分 |
|---|---|---|
| [DexAgent](https://arxiv.org/abs/2609.35318) | 从 ego 视频做语义解析、按物性重建、机器人轨迹优化、数据生成；阶段验证和可复用工具积累 | 我们的阶段工具与反馈属于相近范式；可追溯记录是工程长处，不能单凭“agent + verifier”作为创新。当前没有其完整机器人数据生成与真实操作验证链。 |
| [Agentic Real2Sim](https://arxiv.org/abs/2607.19190) | 视频转可仿真的事件数字孪生，覆盖几何、状态、物理参数、运动体、相机与轨迹；用于策略微调与替代评价 | 我们保留原始观测、单独标识先验和审阅范围；但当前主要处理刚体与 MANO，物理参数辨识及可变形物体能力不足。 |
| [Agentic RSR](https://arxiv.org/abs/2610.10479) | 工作区视频重建 MuJoCo 场景，编码 agent 基于执行反馈开发策略，通过共同任务接口转移到真实机器人 | 我们有参考播放与几何检查，没有同等的动作执行、策略和真实反馈闭环。应复用统一任务接口，而非继续增加相似调度层。 |
| [ReContact](https://arxiv.org/abs/2611.02968) | 物体坐标中的分阶段接触对、锚点、受力方向、粘着／滑动模式；接触约束 retarget 与全身残差控制，验证到 G1 | 我们保留抓握中心并反算腕部的方向合理，但它不是新的完整 retarget 方法。缺接触模式／支撑转换表示、全身可行性和接触力控制；单个中心 XYZ 不足以覆盖这些。 |
| [ActiveAlign](https://arxiv.org/abs/2610.36859) | 主动手部运动与可微渲染做手眼校准，再通过触觉接触对齐物体，在 G1 上做精细操作 | 我们的模型尺度与单目估计不能替代这些测量。应先取得标定、尺度和独立接触证据，再讨论真实毫米精度。 |
| [PhysCodeGym](https://arxiv.org/abs/2610.17288) | 156 个视频重建任务，用程序／场景检查与反事实干预暴露接触、支撑错误 | 当前单元测试与参考轨迹检查不构成物理 benchmark。新增统一结果比较能防止遗漏退化，后续仍需自由滚动、扰动和支撑移除等真正的物理实验。 |
| [Zero-HLM](https://arxiv.org/abs/2610.35075) | 手机采集的 Gaussian 引导重建，利用 rollout 反馈共同修正全身运动与交互几何，生成 G1 训练演示 | 这是“外观 + 物理场景 + 可执行动作”更完整的参照。我们仅有固定表面的 3DGS 外观候选，没有全身执行或策略训练结果。 |
| [MOMASPLAT](https://arxiv.org/abs/2611.08372) | 分别重建静态场景和动态物体，用 3DGS 与运动学动作变换合成新视点演示，验证移动操作策略 | 当前背景 Gaussian 复用相机／世界坐标，与碰撞 mesh 分开；动态物体仍用显式 mesh，没有其新视点泛化或策略结果。 |

现有可复用的基础是：不可变输入与代码快照、依赖追踪、限定范围验收、原始观测保留，以及接触中心优先的 G1 任务参考。这些能力在仓库中有实现或测试；尚没有证据证明它们比上述方法更准确、更快、更便宜或更自动化。用户仍需提供的测量、配置和人工审阅应计入成本，不能把外层 agent 的工作隐去。

此次收敛将改进循环放在现有 `plan` 入口下：修复播放包漏片段仍可完成任务的问题，增加 `validation/comparison.py` 比较冻结结果，并合并采样依赖。没有增加第二个 agent 框架或房间专用修复器。比较器列出逐片段指标、失败检查和不可比原因，保留旧基线；最终接受仍由原生证据审阅决定。

当前主线按用户要求保持为 **场景与源手部接触参考 → 抓握中心保真 → G1/Dex3 腕姿导出与回放**。逐指开合、手指控制、全身 IK 和策略训练暂不扩展；head 可选。代码优先合并重复计算、移除无用导入和重复说明，保留坐标、缺失数据、来源与验收约定。

现阶段评价固定输入上的中心漂移、源观测一致性、片段覆盖和修复成本。G1 导出仅验证中心对齐，手指仍为示意；三段杯子开发素材不足以证明普适优势。

旧 `shared_world` 独立入口已移除。掩码像素变换统一在 `perception/texture.py`，物体观察检查统一在 `validation/assembly.py`；物体重建仍通过 `assets.build → scene.assemble → assembly.review`。独立 demo 将历史 provenance 存入证据归档，运行时只依赖包内资产和轨迹。

物体模型的可选接缝：`perception/sam3.py` 统一图像和视频分割接口；`geometry/generation.py` 生成带证据的补全网格；`motion/frozen_sources.py` 从冻结包读取源采样；`motion/pose_initialization.py` 复用 MoGe 深度并产生 FoundationPose 初值。只在现有 `rigid_motion` 操作目录按请求插入 depth/track，轮廓拟合、导出和验收继续共用原入口。接口范围与证据限制见 [物体适配器](object_model_adapters.md)。真实罐子全流程已完成共同评测，最终候选未超过冻结 source 基线，保留原默认路径；执行成功不构成重建验收。

## 跨场景回放和几何检查

`ego_sim.motion.landmarks` 统一了三点轨迹的时间、单位、顺序和来源。Aura 037 的场景程序和通用回放器都导出同一份 CSV 格式。每行是秒、相机光心与左右掌心的世界坐标（米），以及三列来源。常规手关节数据用腕点和四个非拇指掌指关节均值的中点估计掌心。无效坐标留空，保留插值、接触修正与先验标记。相机光心不能直接用作机器人的头部关节目标。

安装 `.[worlds]` 和 Noto Sans CJK 字体。下列本地例子要求已持有对应回放包。示例 JSON 中的路径相对 JSON 文件，仓库不附带私人视频。只加载可信的本机场景，使用全新输出目录。

```bash
MUJOCO_GL=egl python -m ego_sim world replay examples/point-review.json runs/my-review
```

- `viewer.point_scene` 读取已校验的 bundle，或同时读取 `scene` 目录及配套的 `environment`。后一种模式需提供带 ego 相机的 scene.xml 和含相同时间、内外参及关节序列的 reference.npz。回放使用记录的关节位置。在已导出的接触区间内，网格包使用其物体修正，仅在有手部支持时应用手部修正。
- `viewer.point_review` 用每个采集时刻最近的轨迹姿态渲染第一视角。原生比较写入 frames.json，逐帧记录时间差、有效画面几何覆盖率和 0–255 RGB 平均绝对差。忽略预处理补边。RGB 差包含光照、手遮挡和材质差异。覆盖率包括先验几何。两者只用于排查。右侧轨迹透过遮挡显示，外部视角由 eye、target、fov 和可选的 up 指定。
- 输出 index.html 可离线切换片段、查看视频、来源 CSV 和指标。加 `--preview` 仅抽四帧用于构图检查。每段至少需要四张采样图。输出含原图，按源数据要求保管。
- `worlds.episode_depth` 对显式标记为 fit 的片段逐段运行 Aura 037 使用的平面扫描。每个文件保存带采集编号的点、RGB、交叉验证票数、仿真可见几何编号和光轴深度绝对差。坐标使用回放相机和估计尺度。未命中仿真表面的误差为空值。移动的手、反光和遮挡可产生误匹配。点不写回资产或碰撞体。

```bash
MUJOCO_GL=egl python -m ego_sim.worlds.episode_depth examples/point-review.json chair \
  runs/model-convergence-20261210-evaluation/manifest.json runs/my-fit-depth
MUJOCO_GL=egl python -m ego_sim.viewer.asset_turntable path/to/asset.npz runs/my-asset
```

最后一条命令在同一视角并排渲染视觉网格和分色碰撞体，姿态以资产本地 Z 轴向上展示。回放、转台和深度一致性均不计入自由动力学或策略验收。

## 从冻结回放构建可编辑的房间

**从公开输入开始**　先跑[合成示例](../README.md#快速开始)，它用普通的回放包生成两个世界和四段对照。下方四场景命令需要自行准备相应的本地包，示例请求里的房间坐标不能直接套用到其他录制。

一个 bundle 可以有多种物体。用视图中的 `episode_ids` 列出使用同一物体和场景的片段，缺省时读取全部。选集会写入输入绑定，重复、空白或未知的片段列表会被拒绝。用 `fit_episode` 指定外观拟合片段，验证片段只做回放检查。

`world compose` 把 Aura 037 使用的 MJCF 构造器、碰撞分离、外观校正和穿透检查应用到已有相机及任务资产。外层 agent 检查拟合画面后，把房间布局、可复用物体、关节、取样范围和结构先验写在 [房间描述](../examples/interiors.json) 中。四个例子共享构造器。任意新场景仍需针对可见证据做布局与建模决策。旧的受管工作流、`world build` 和不指定新世界的回放都可单独使用。

安装 `.[worlds]` 和 Noto Sans CJK 后，在拥有 [原始回放请求](../examples/point-review.json) 所列本地输入的环境运行。两个输出路径均须为新目录。

```bash
export MUJOCO_GL=egl EGL_PLATFORM=surfaceless LIBGL_ALWAYS_SOFTWARE=1
python -m ego_sim world compose examples/interiors.json runs/rooms
python -m ego_sim world verify runs/rooms/chair
python -m ego_sim world replay runs/rooms/replay.json runs/rooms-review
python -m ego_sim.worlds.episode_depth runs/rooms/replay.json chair \
  runs/model-convergence-20261210-evaluation/manifest.json runs/rooms-depth
```

每个子目录中的 scene.xml 都可独立运行。保留同目录内的网格和纹理。进入 MuJoCo 后可切到 overview 相机，关闭几何组 0 查看房间剖面。第一视角比较始终显示完整几何。重放原动作另外依赖原始输入和 replay.json。

| 模块 | 责任 |
|---|---|
| `worlds.builder`、`worlds.interior` | 构建房间和局部零件，保留指定资产与独立碰撞体。面板、网格排列与零件列表用米和弧度，箱体尺寸为全长。曲面椅背由一系列切向板和细肋近似。 |
| `worlds.compose` | 读取校验后的场景，按锚点统一坐标，设置可自由移动的物体或被动铰链。对拟合视角渲染分割，排除轮廓边缘和补边，用 `worlds.palette.correction` 汇总每个表面的颜色残差。 |
| `viewer.point_scene` | 把相机、物体和掌心变换到新世界。仅参考回放载入逐帧 qpos。铰链参考按秒线性插值。 |
| `worlds.clearance`、`worlds.episode_depth` | 检查默认姿态下跨装配体的穿透。深度扫描保持原相机系中的输入和配对，在新世界坐标导出点云并对照同一时刻的仿真深度。 |

房间描述中，`fit_episode`、`fit` 指定用于外观拟合的片段与采集编号。`anchor` 为源资产名，`retain` 列出继续使用的静态资产。附属零件可用 `attach` 绑定到已有运动体。局部零件依次给出位置、尺寸、颜色和可选复制参数。圆柱尺寸为半径和高度。纹理样本用拟合画面的四个像素角点定义，镜像平铺的区域属于先验。原始观测网格留在冻结包中。HOT3D 依赖数据集标注，冰箱继承先前的被动铰链。桌面与纸盒例子沿用已有的单目配准。

`provenance.json` 记录输入、版本和假设，`appearance.json` 记录多视角颜色修正。启用 `settle` 的自由物体先执行两秒无控制积分，取静置后的初值装配。随后所有世界都独立执行两秒静置测试。漂移和超过 1 cm 的初始跨装配体穿透写入 checks.json。回放中仍可能发生穿透，静置检查不覆盖运动、手部接触或策略执行。打包时保持上游数据访问范围，私有采集及贴图不入库。
