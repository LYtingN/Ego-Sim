# Ego Sim

从第一视角视频和多视角照片构建可编辑的 MuJoCo 场景，回放相机、双手与物体轨迹，并导出 G1 / Dex3 的运动学参考。

Ego Sim turns egocentric recordings into editable MuJoCo worlds and motion references. It tracks which surfaces were observed, which were inferred, and which checks each export passed.

[CPU 快速开始](#快速开始) · [使用手册](docs/guide.md) · [架构](docs/codebase_architecture.md) · [演示来源与许可](docs/demos/README.md)

## 三个场景

### 搬罐 · 从一张桌子走向另一张

[![左侧对照搬罐实拍与仿真，右侧显示相机和双掌轨迹](https://raw.githubusercontent.com/LYtingN/Ego-Sim/main/docs/demos/chair.gif)](https://github.com/LYtingN/Ego-Sim/blob/main/docs/demos/chair.mp4)

左上是作者录制的画面，左下是同视角渲染。右侧黄色为相机光心，青色与玫红色为左右掌心。椅子和帘布等包含推断几何。该片段展示参考回放，原桌面交付包有 **2/12** 段通过全部自动检查。

| 拿起纸盒，走向收纳箱 | 双手倾倒，右手持杯 |
|---|---|
| [![搬运纸盒](https://raw.githubusercontent.com/LYtingN/Ego-Sim/main/docs/demos/carton.gif)](https://github.com/LYtingN/Ego-Sim/blob/main/docs/demos/carton.mp4) | [![双手配合倾倒](https://raw.githubusercontent.com/LYtingN/Ego-Sim/main/docs/demos/mug.gif)](https://github.com/LYtingN/Ego-Sim/blob/main/docs/demos/mug.mp4) |
| [EgoHumanoid](examples/public-loco/egohumanoid/README.md) · 实拍、重建与机械手参考。没有独立验证录制。 | [HOT3D](examples/public-loco/hot3d/README.md) · 使用数据集标注。装配和接触检查未通过。 |

点击动图查看 MP4。Git 副本也可直接打开 `docs/demos/` 中的 `chair.mp4`、`carton.mp4` 和 `mug.mp4`。这些演示没有验证机器人自主抓取。

## 快速开始

用 CPU 生成两个支撑台、一个圆柱和一个带把手的物体。每种物体分别生成拟合与验证录制。使用合成相机、掩码和已知网格，通过轮廓估计物体位姿，再组装场景并检查轨迹。无需模型权重、私人数据或 GPU。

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

精简流程只运行自动检查。评分打印 `Scoped acceptance: False` 表示候选尚未经过人工审阅。`world verify` 校验产物哈希。完整的两次视觉审阅见[验收流程](docs/guide.md#快速开始)。

## 使用自己的数据

| 目标 | 入口 |
|---|---|
| 采集照片、第一视角视频和独立验证片段 | [拍摄清单](docs/capture_checklist.html) · [尺度与同步](docs/capture_protocol.md) |
| 从素材建立场景和手物参考 | [分阶段安装](docs/installation.md) · [请求示例](examples/contact-pipeline/plan.json) · [运行步骤](docs/contact_workflow.md) |
| 用已有回放构建房间 | [场景配置与约束](docs/codebase_architecture.md#从冻结回放构建可编辑的房间) · [四场景配方](examples/interiors.json) |
| 编写场景程序、拟合多视角几何 | [Aura 037 实验](examples/agent037/README.md) · [Agent 工作协议](docs/agent_workflow.md) |
| 了解检查范围、失败案例和策略输入 | [结果与限制](docs/guide.md#已知结果与限制) · [机器人参考](docs/g1_retarget.md) |

Aura 037 使用仿真头戴视角 RGB 和场景先验。复现该实验需要另外准备录像帧。四场景配置也需要各自的本地回放包。公开的搬罐演示包含室内画面、双手及部分估计布局，原始录制、完整场景包和模型权重留在本地。

## 许可与贡献

自有代码采用 [MIT](LICENSE)。[演示媒体](docs/demos/README.md)、[第三方代码与资产](THIRD_PARTY_NOTICES.md)各有使用条款。提交前请阅读[贡献指南](CONTRIBUTING.md)。
