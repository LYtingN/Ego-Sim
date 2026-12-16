# Aura 037 从 RGB 到可执行的房间

这是基于一条[仿真头戴回放](https://k1000dai.github.io/aura-real2sim/#view=ego&t=0)编写的场景程序。原站发布的是装配后的场景与离线运动，详见[来源说明](https://k1000dai.github.io/aura-real2sim/credits.txt)。这里未分发原站媒体。示例在本地使用已经采集的 RGB 帧。真实第一视角采集、独立视频验证、全身移动操作和 G1 实机迁移仍未完成。

## 选择入口

首次使用请先运行[公开合成示例](../../docs/guide.md#快速开始)。这个目录记录特定录像的建模过程。公开源码不带 564 张输入图、相机解、评分缓存或已生成的房间，空仓库中不能直接运行下方的 verify 命令。

| 想做什么 | 先读哪些文件 | 需要的输入 |
|---|---|---|
| 重建相机和第一版房间 | [帧准备](prepare.py)、[相机细化](refine.py)、[装配入口](program.py) | [一组同源 PNG](#从已有第一视角帧重建) |
| 复查连续开门取瓶 | [房间修订](revision.py)、[动作序列](sequence.py) | [第二版房间和策略](#第二版实验室与连续开门取瓶) |
| 导出稠密几何与三点轨迹 | [双目深度](densify.py)、[多视角检查](sweep.py)、[支撑面拟合](surfaces.py)、[轨迹](triplet.py) | [相机解和第二版地图](#稠密几何与三点轨迹) |

复现实验时保留模块名和相邻文件。构建记录会对作者目录的 Python 和 JSON 文件计算哈希。新场景的通用构建入口见 [worlds](../../docs/codebase_architecture.md#从冻结回放构建可编辑的房间)。

## 开始

在源码根目录运行 `python -m pip install -e ".[worlds]"` 安装依赖。需要 Python 3.11、NumPy、SciPy、Pillow、OpenCV、MuJoCo 和 imageio-ffmpeg。此次使用 MuJoCo 3.11.0 和 PyCOLMAP 3.13.0 CPU。原生视频另需 Mesa EGL 和 DejaVu 字体。命令显式选择当前 Python 解释器，已有本地环境可先设置 `source .venv-interaction-cpu/bin/activate`。

已有构建产物时，可直接打开 `world/scene.xml`，让 `floor.png` 保持在同一目录。MuJoCo 原生可视化需要桌面会话。

```bash
R=runs/agent037
python -m ego_sim world verify "$R/world"
python -m mujoco.viewer --mjcf="$R/world/scene.xml"
```

放入自己的新任务时，建议用新目录记录滚动试验。示例中 `ArmTask` 为可单独加载的固定式三关节机械臂。控制周期为 40 ms，输出依次为关节角与角速度、门角及门角速度。输入是三个目标关节角，通过限矩电机执行。每次 reset 从初始姿态开始，step 内不直接写入门、瓶或机械臂位姿。

```python
from pathlib import Path
import numpy as np
from examples.agent037.scara import ArmTask
from examples.agent037.arm_policy import rollout

r = Path("runs/agent037")
env = ArmTask(r / "world/scene.xml")
policy = np.load(r / "arm/policy.npz")
result, trace = rollout(env, policy["inputs"], policy["targets"], seed=211)
print(result)
```

## 从已有第一视角帧重建

使用 564 张 768 × 432 PNG，编号 00000 到 00563，频率 5 Hz。避免使用二次压缩的 MP4 复现特征点。输入准备只复制拟合帧并为全部图片记录哈希。余数为 3 的帧留作同路线检查。前期诊断已看过这个场景，不能宣称盲测。

```bash
R=runs/rebuild037
python -m examples.agent037.prepare runs/aura037/ego "$R"
python -m examples.agent037.register "$R"
python -m examples.agent037.global_map "$R"
python -m examples.agent037.refine "$R"
python -m examples.agent037.axes "$R/fit" "$R/refined/0" "$R/refine.npz"
python -m ego_sim world build examples.agent037.program "$R" "$R/world"
python -m ego_sim world verify "$R/world"
python -m ego_sim.worlds.clearance "$R/world/scene.xml"
```

- 先用顺序匹配估计各局部地图焦距，再用中位数共享内参进行全局匹配。仅使用 226 帧解相机。沿轨迹检查时发现前段高程跳变及若干异常位置，refine.py 重新定位这些视图，仍然要求整组齐全。平行特征匹配可能产生不同的地图编号和数值。检查是否形成单图、相机跳变和轴向。原运行的 `refine.npz` 可用于复现同一个几何解。
- 多帧线段估计房间主轴，取第一帧相机正下方为水平原点。单目尺度采用首帧相机高 1.804 米的假设，桌面高约 74 厘米仅供一致性检查。画面无法独立证明这个尺度。
- `observed.npz` 是特征轨迹三角化的稀疏证据和相机估计。所有实体由 agent 参考拟合画面、点云平面和像素射线交点编写。房间尺寸、墙体延伸、不可见面、重复家具、质量与关节阻力均有先验。程序中的固定坐标只适用于本条录像。没有通用自动场景理解模型。
- `program.py` 组合 `room.py`、`furniture.py` 和 `fridge.py`。组 0 表示房间外壳，1 表示推断物体，2 预留给观测几何，3 表示独立碰撞体。可视几何质量为零且不触发接触。多数家具固定。衣物、头像、连杆附件和零散物件未完整建模。原视频中的手臂和衣物运动没有恢复。
- 运行可信的本地 Python 模块需与普通代码同等权限。world build 检查拟合清单、构建前后哈希及 MJCF 可加载性，记录作者模块目录中的源文件、输入和输出哈希。相邻进程与参考数据没有操作系统级隔离。verify 只校验产物完整性。默认姿态穿透检查仅统计不同顶层装配体之间超过 1 厘米的碰撞形状重叠，同一装配体内部仍需专用测试。

## 物理验证、学习和视频

```bash
export MUJOCO_GL=egl EGL_PLATFORM=surfaceless LIBGL_ALWAYS_SOFTWARE=1
python -m examples.agent037.probe "$R/world" "$R/physics"
python -m examples.agent037.imitate "$R/world" "$R/learning"
python -m examples.agent037.arm_policy "$R/world" "$R/arm"
python -m examples.agent037.arm_video "$R/world" "$R/arm" "$R/arm/open-door.mp4"
python -m examples.agent037.tour "$R/world/scene.xml" "$R/tour.mp4"
```

平面探头任务和旋转机械臂任务独立于场景评分。机械臂用三条模拟示范拟合最近邻回归器，读取本体三关节角和仿真门角。目标经过一阶滤波。成功要求门角至少 1.35 弧度，发生过挂钩和把手的真实仿真接触，机器人没有其他意外接触，终点瓶子仍由门架支撑。种子 200–209 仅扰动初始关节 ±0.002 弧度。另运行无动作对照。录像播放器读取已经完成的动力学记录，结果以训练和评测程序输出为准。该任务不能证明视觉控制、任意物体抓取或真实机器人成功率。

## 独立评分程序

评分器另外需要先前保留的本地参考缓存 `runs/aura037/{ego,layers,score-only-depth}` 和时间索引 `data/aura-ego/measure.json`。模型创建过程不引用这些标签、深度或参考位姿。只在冻结场景后运行。没有缓存仍能构建场景、运行控制器并做接触检查。

```bash
python -m examples.agent037.evaluate "$R/world" "$R/evaluation"
python -m examples.agent037.windows "$R/world" "$R" "$R/windows.json"
python -m examples.agent037.diagnose "$R/world" "$R/layers.json"
```

原路线按秒取 112 帧，缺相机按零覆盖计，深度误差对全部像素计算。两个密集窗口复核覆盖率，留帧复核使用插值相机，缺失的末帧计失败。颜色分层诊断仅对非混色像素归组，主分数不删帧、不删像素。第一视角诊断渲染仅设置估计门角，其余自由物体按初始姿态显示，包括水瓶。它不能代表抓取和开门时的接触关系。物理回合另行执行。

## 首次运行的复核结果

| 检查 | 结果 |
|---|---|
| 纯 RGB 相机解 | 226/226 个抽样视角进入同一地图，平均特征重投影误差 0.372 像素 |
| 原路线 112 帧 | 任意几何覆盖率 100%，深度在 10 cm 内的像素占 40.12% |
| 几何误差 | 中位绝对误差 15.41 cm，平均绝对误差 52.03 cm |
| 参考前景被外壳替代 | 26.72%，前景含原画面中的机器人 |
| 开门模仿策略 | 初版 0/10，修正目标平滑后原起点 10/10，换一组起点 10/10 |
| 底座偏移 2 cm | 四次单方向偏移检查通过两次 |

用下列命令在内存副本中扰动底座和门轴摩擦。每个条件只运行一次。改变底座正 X 或负 Y 方向位置时，挂钩接触了门板，均判失败。只有位置、方向、尺度和物理参数均可信时，才能评估向真实机器人的迁移。

```bash
python -m examples.agent037.sensitivity "$R/world" "$R/arm" "$R/stress.json"
```

后续需要独立视角、至少一个真实尺度锚点、把手和铰链尺寸、机器人基座外参，以及运动态下的关节或接触测量。仅使用原来的头戴画面，整体等比例缩放场景与相机平移仍会得到相同投影。

## 第二版实验室与连续开门取瓶

[原站](https://k1000dai.github.io/aura-real2sim/)提供的是头戴视角的仿真回放。第二版仍只用该视角的 RGB 拟合。环境、第一视角对照、接触控制各自独立。原站的相机、网格、动作和评分深度未作为建模输入。录像中的背面、质量、摩擦和真实尺度都无法靠这一个视角确认。

**复现**　复用上面准备好的 fit、split.json、refine.npz。先设置上文的 EGL 环境变量。运行前验证输入哈希，选择不存在的输出目录。初次拟合采用的相机解哈希为 `a7b688c6937d81585708b16368a6ea632f4572e4c893bcaa1cf9223a04e1ee28`，划分文件哈希为 `69a5daed7bca62d315ab97d90a2fa1831da49dd85f2a4e643231cd3ecb3b6297`。

```bash
R=runs/agent037
D=runs/office-reproduction
sha256sum "$R/refine.npz" "$R/split.json"
python -m ego_sim world build examples.agent037.revision "$R" "$D/assembled"
python -m ego_sim world build examples.agent037.materials "$R" "$D/world"
python -m ego_sim world verify "$D/world"
python -m ego_sim.worlds.clearance "$D/world/scene.xml"
python -m examples.agent037.arm_policy "$D/world" "$D/arm"
python -m examples.agent037.sensitivity "$D/world" "$D/arm" "$D/stress.json"
python -m examples.agent037.pickup "$D/world" "$D/grasp" --video
python -m examples.agent037.sequence "$D/world" "$D/arm" "$D/chain"
python -m examples.agent037.sequence_video "$D/world" "$D/arm" "$D/chain" "$D/pull-lift.mp4"
python -m examples.agent037.textile "$D/world" "$R" "$D/cloth.json"
python -m examples.agent037.stride "$D/world" "$D/cloth.json" "$D/stride.json"
python -m examples.agent037.exhibit "$D/world" "$D/arm" "$D/chain" "$D/cloth.json" "$D/index.html" --local-fit "$R"
```

导出页面使用 Three.js r180，默认从本地 Pi4 checkout 的 `viewer/vendor/` 加载。也可以用 `--vendor` 指定含 `three.core.min.js` 与 `three.module.min.js` 的目录。页面打包后可在支持 WebGL 2 的浏览器离线打开。可切换自由视角、跟随、第一视角及连续取瓶回放。可选参数 `--local-fit` 将 112 张源帧预览嵌入“对照”视图，仅在本地使用。省略后隐藏对照按钮。画面资料和生成物不随仓库发布。载入 MJCF 时请保留 world 目录中的所有纹理。

**房间误差**　复用上一版评分命令，将场景换为 `$D/world` 并使用新输出路径。评价仍包含被遮挡物、缺失表面与原站人形角色。评分器冻结位置和可视化使用的运动学示意有区别。动态服装与人形示意未加入评分。

| 同一路线 112 帧 | 10 cm 内 | 深度绝对误差中位数 | 平均绝对误差 | RGB 平均绝对误差 / 255 | 前景被外壳替代 |
|---|---:|---:|---:|---:|---:|
| 第一版 | 40.12% | 15.41 cm | 52.03 cm | 51.50 | 26.72% |
| 仅更新分区及照明，入口有碰撞，已弃用 | 42.27% | 13.68 cm | 42.32 cm | 49.67 | 27.61% |
| 重新装配三个区域 | 51.72% | 9.53 cm | 31.42 cm | 42.40 | 18.83% |
| 加入多视角材质校正 | 51.72% | 9.53 cm | 31.42 cm | 39.17 | 18.83% |

按原有几何可见性剔除投影边缘，逐视图计算图像残差，以中位数和离散程度限制每个几何体的单一漫反射修正。937 个几何体得到修正。与第一版相比，106 个时刻的 10 cm 内像素比例提高。另有 113 张同路线相邻留帧的 RGB 误差由 56.31 降到 49.79，最后一帧仍缺相机。90 分位深度误差为 88.58 cm，说明部分区域仍严重错位。主要盲区包括手、衣物及其后方设备。房间整体尺度使用首帧相机高度假设。将点和相机平移同时等比例放大，投影不会变化。

**示意轨迹**　相机解保持固定。手臂和躯干姿态按拟合帧推断，允许连杆伸缩。服装由色块轮廓约束的薄片近似，缺少布料和抓取动力学。身体路线先在静态障碍投影上规划，再按 25 Hz 采样检查转身和绕障。门和瓶按可视化轨迹更新。检查只覆盖躯干、骨盆、双腿和脚的代理形状与场景的重叠，不覆盖双臂、自碰撞、平衡、支撑力或采样间连续碰撞。5 Hz 的 563 次检查从 282 个姿态穿透超过 1 cm 降至零。25 Hz 的 2,811 个姿态仍有 6 个超过 1 cm，发生在 38.44、38.68、63.88、69.52、73.72、73.76 秒，最深约 3.74 cm。不能将这条轨迹用于人形控制器验收。

**接触实验**　仿真频率 500 Hz。第一套固定装置用已训练的关节回归器勾开冰箱门，要求门角至少 1.35 弧度且瓶子仍由门架支撑。第二套装置用仿真瓶位对准平行夹爪。夹爪最后一秒必须持续双侧受力，瓶子全程至少抬高 10 cm，不能有额外支撑。两套装置均限制电机输出并检查非预期接触。整个回合只重置一次，未强制设置门或瓶子轨迹。

标准起点及 10 个小扰动起点都通过了，最后 500 步最低抬升 21.02 cm，两侧法向力均不低于 6.35 N。仅开门和全静止对照均保留瓶子在门架上。初始机械臂角扰动限于 ±0.002 弧度，瓶子水平偏移限于 ±2 mm。独立的开门底座偏移 2 cm 测试仍仅通过 2/4。夹爪装在简化的直线滑台上。结果依赖位姿反馈和假设的摩擦、质量，不能外推到人形机器人或视觉闭环控制。

## 稠密几何与三点轨迹

本次沿用第二版的 RGB 地图，拟合时不读取参考深度。使用上文的 EGL 环境、OpenCV 4.10、MuJoCo 3.11 和新的输出目录。脚本校验地图哈希，复现需要保留原相机解。渲染中文视频还需要 Noto Sans CJK 字体。

```bash
R=runs/agent037
D=runs/improve037
N=runs/dense037-reproduction
python -m examples.agent037.densify "$R" "$D/world" "$N/mvs"
python -m examples.agent037.sweep "$R" "$D/world" "$N/mvs" "$N/cross"
python -m ego_sim world build examples.agent037.surfaces "$R" "$N/solid2"
python -m ego_sim world verify "$N/solid2"
python -m ego_sim.worlds.clearance "$N/solid2/scene.xml"
python -m examples.agent037.textile "$N/solid2" "$R" "$N/cloth.json"
python -m examples.agent037.triplet "$N/solid2" "$R" "$N/cloth.json" "$N/tracks"
python -m examples.agent037.trails "$N/solid2" "$N/tracks" "$N/movie"
python -m examples.agent037.cloud_view "$N/solid2" "$N/tracks" "$N/three-points.html"
```

打开 `three-points.html` 可以切换实体和点云，拖动旋转，滚轮缩放，按空格播放。与第二版共用 Three.js 依赖及 `--vendor` 选项。`movie/three-points.mp4` 是固定剪辑，头部取相机光心，左右手取估计掌心。三点和短轨迹在遮挡物上方绘制，方便持续跟踪。物体按动作估计回放，未加入全身模型。相机观察方向改变时，局部画面会被隔墙挡住。

**数据来源**　从 226 个 SfM 视角选择不同基线，先做双目校正与 SGBM，在多个邻居之间检验一致性。再在 112 个逆深度平面上搜索，以至少两个邻视角的匹配代价估计深度。保留能通过另一视角重投影检查或两种估计一致的样本。相同录像的重叠视角有相关性。所有样本均为 RGB 推算，动态物体会产生重影。

- `cross/depth.npz` 储存图像坐标系的估计 Z、重投影支持数、双目来源、采样间隔和帧号。`solid2/dense.npz` 储存 2,787,838 个世界坐标样本、RGB 和帧号。网页按 1 cm 体素显示 1,848,535 个点。纹理弱和被遮挡的区域仍有缺口。
- `solid2/planes.json` 记录八处局部支撑面或立面的空间窗口、每个视角的估计和拟合值。实体边界与结构来自场景先验。初版将蓝色抽屉架和边桌混为一处，碰撞检查发现六对穿透。复核第 262、265 帧后分别定位，最终装配无超过 1 cm 的跨组件初始穿透。水瓶、衣领、纸卷、笔帽等细部为视觉近似。
- `tracks/points.csv` 有 563 行数据，按 5 Hz 取样到 112.4 秒，世界坐标以米计，Z 轴朝上，尺度仍基于首帧 1.804 m 的假设。相机有 226 个 SfM 解，其余为插值。掌心标注见 `palms.json`，左手 40 个、右手 64 个，来自拟合画面的人工近似读数。用稀疏标注射线、原动作深度先验与平滑约束拟合。未标注段主要依赖先验。回投到参与拟合的 768×432 画面后，左右手误差中位数分别约 12.3 和 16.0 像素。三维深度、手物接触和抓握均未通过这项检查验证。20 fps 插值不会增加测量信息。

**复测**　以下命令仅用于场景冻结后评分及独立的固定装置实验。

```bash
python -m examples.agent037.evaluate "$N/solid2" "$N/solid2-eval"
python -m examples.agent037.windows "$N/solid2" "$R" "$N/solid2-win.json"
python -m examples.agent037.arm_policy "$N/solid2" "$N/arm"
python -m examples.agent037.sequence "$N/solid2" "$N/arm" "$N/chain"
```

| 同路线诊断 | 第二版 | 稠密拟合 |
|---|---:|---:|
| 112 帧深度误差在 10 cm 内的像素 | 51.72% | 52.48% |
| 前景深度误差在 10 cm 内的像素 | 48.92% | 49.97% |
| 深度绝对误差中位数 | 9.53 cm | 9.31 cm |
| 深度绝对误差第 90 百分位 | 88.58 cm | 87.86 cm |
| 前景被外壳替代 | 18.83% | 18.88% |
| RGB 平均绝对误差 | 39.17 | 39.09 |
| 113 张相邻留帧 RGB 平均绝对误差 | 49.79 | 49.92 |

112 帧中 37 帧的深度达标比例提高，52 帧不变，23 帧降低。典型改善位于第 56、61 秒的沙发区域，回退位于第 34、35 秒的衣架区域。第 43 秒的原生评分沿用静态衣物设置，折衣回放独立展示。留帧末尾仍缺一个相机解，按原规则计入失败。另行重跑的开门取瓶固定装置在 11 个起点都通过，两个负对照符合预期。上述结果不能证明人形机器人成功率、新视角精度或实际尺度。
