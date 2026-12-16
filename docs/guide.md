# 使用手册

[快速开始](#快速开始) · [自己的数据](#用自己的场景运行) · [公开数据](../examples/public-loco/README.md) · [回放与导出](#回放与导出) · [评测结果](#已知结果与限制)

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

在同一终端运行下面的命令。首次编译可能需要几分钟。再次运行时请更换 `out` 目录。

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

精简流程只做自动检查，`Scoped acceptance: False` 表示还没有人工审阅。`world verify` 只校验产物哈希。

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

查看 `runs/synthetic/assembly/operations/assembly.review/000/` 下的 `comparison.jpg` 和 `review.json`，对照物体、把手和两块支撑面的投影。自动检查通过且画面符合预期时，按提示填写审阅人和观察结果。否则给 `review.py` 加 `--reject` 并停止。

```bash
python examples/synthetic/review.py "$out" assembly
python -m ego_sim plan run "$out/plan.json"
for op in status diagnose next; do python -m ego_sim workflow "$op" --run "$out/task"; done
```

检查 `runs/synthetic/task/operations/trajectory.review/000/` 下的拼图、分段图和指标。按时间戳核对静置、抬升、放置及代理碰撞，再提交轨迹审阅。

```bash
python examples/synthetic/review.py "$out" task
python -m ego_sim plan run "$out/plan.json"
python examples/synthetic/score.py "$out"
python -m ego_sim demo status "$out/demo"
python -m ego_sim plan status "$out/plan.json"
```

打开 `runs/synthetic/demo/index.html`。完整审阅后，`plan status` 的 `ready_for_use` 和 `delivery.complete` 应同时为真。`demo status` 只检查回放包，仍会显示 `reference_only=true` 和 `reconstruction_accepted=false`。详见[合成样例的评分范围](../examples/synthetic/README.md)。

## 用自己的场景运行

1. 按[采集规范](capture_protocol.md)划分录制，按[安装指南](installation.md)配置所需环境。封存批次只用 `python -m ego_sim inventory --check-capture data/batch/request.json` 核对清单。封存视频不得放入普通盘点、拟合或调试目录。
2. 对拟合素材生成联系表，确认方向、尺度、静态背景和移动物体。未实测的尺寸保留 `metric_scale_measured: false`。

```bash
python -m ego_sim inventory data/my-room/fit runs/my-room-inventory --samples 16
```

### 有照片和视频

背景融合需要有重叠的照片、至少两段独立拟合视频和一段独立验证视频。仅在允许使用验证素材时运行。复制[场景请求](../configs/scene-bootstrap.example.json)，按请求文件所在目录填写相对路径。

```bash
cp configs/scene-bootstrap.example.json configs/my-room.local.json
# 编辑 photos、videos、runtimes、标签及 checkpoint 路径后运行：
python -m ego_sim bootstrap configs/my-room.local.json runs/my-room-bootstrap
```

`bootstrap` 生成静态基线和融合请求。按 [Agent 操作协议](agent_workflow.md#工作循环)检查 `runs/my-room-bootstrap/workflow`。要恢复手与物体的交互，继续按[接触流程](contact_workflow.md#从新素材运行完整主线)准备资产、事件和轨迹。可选模型见[物体适配器](object_model_adapters.md)。

### 已有场景或回放包

从[冻结回放构建可编辑的房间](codebase_architecture.md#从冻结回放构建可编辑的房间)，或直接[检查相机和双掌轨迹](codebase_architecture.md#跨场景回放和几何检查)。训练侧可导出 [G1 / Dex3 参考](g1_retarget.md)。

## 回放与导出

完成接触阶段后，复制[预览请求](../examples/gallery.json)，填写运行路径和片段 ID。

```bash
cp examples/gallery.json examples/my-gallery.local.json
# 编辑副本后继续
python -m ego_sim preview prepare examples/my-gallery.local.json runs/my-preview

MUJOCO_GL=egl EGL_PLATFORM=surfaceless LIBGL_ALWAYS_SOFTWARE=1 \
  .venv-sim/bin/python -m ego_sim preview render runs/my-preview --workers 1
python -m ego_sim preview status runs/my-preview

python -m ego_sim demo export runs/my-preview runs/my-final-demo
python -m ego_sim demo status runs/my-final-demo
```

在浏览器打开 `runs/my-final-demo/index.html` 对照原视频和两路渲染。需要交互切换视角时，启动本地查看器。

```bash
MJLAB_PYTHON="$PWD/.venv-sim/bin/python" \
  bash scripts/view_mesh_scene.sh runs/my-final-demo 8788 task-01
```

### 清理运行目录

先检查保留的依赖和待删除项。独立回放包不含全部拟合缓存。保留原始素材、冻结基线、已接受证据和活动锁。

```bash
python -m ego_sim cleanup plan --root . \
  --keep runs/my-final-demo --output /tmp/ego-sim-cleanup.json
# 阅读计划，确认保留的依赖和删除列表，再执行：
python -m ego_sim cleanup apply /tmp/ego-sim-cleanup.json
```

## 已知结果与限制

| 数据 | 已有结果 | 适用范围 |
|---|---|---|
| 合成搬运 | 20/20 项投影比较、4/4 段轨迹通过，完成两次审阅 | 已知几何下的装配与运动学 |
| 桌面交付包 | 11/12 段通过采样几何检查，2/12 段通过全部自动检查 | 主要误差来自物体投影。尺度未经实测 |
| 桌面规划前 | 34/50 帧达到 IoU 0.65 | 反复用于诊断的开发集，按帧计分 |
| [HOT3D](../examples/public-loco/hot3d/README.md) | 可回放，轮廓、滑移与穿透证据不足 | 单段录制，尚无独立验证 |

以上结果均未验证机器人自由抓取。
