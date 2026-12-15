# Aura 037 从 RGB 到可执行的房间

这是基于一条[仿真头戴回放](https://k1000dai.github.io/aura-real2sim/#view=ego&t=0)编写的场景程序。原站发布的是装配后的场景与离线运动，详见[来源说明](https://k1000dai.github.io/aura-real2sim/credits.txt)。这里未分发原站媒体。示例在本地使用已经采集的 RGB 帧。真实第一视角采集、独立视频验证、全身移动操作和 G1 实机迁移仍未完成。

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
