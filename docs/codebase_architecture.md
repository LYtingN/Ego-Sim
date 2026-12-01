# 架构与通用范围

仓库是一套配置驱动的重建工具链，由外层 agent 看图和决策；没有嵌入式 LLM 或无人值守自动修代码服务。

| 层 | 代码/配置 | 职责 |
|---|---|---|
| 外层 agent | AGENTS.md、agent_workflow.md | 看证据、诊断、选择操作与新请求、提交 scoped review |
| 工作流 | scene_workflow.py、end_to_end.py | 固定操作目录、依赖、文件锁、快照、哈希、失败状态与验收 |
| 数值模块 | 照片/视频、MANO、刚体、surface_contact | 重建与拟合，不自行加载 LLM |
| 交付 | reference_gallery.py、demo_bundle.py | 原生回放、独立资源包、逐文件验证 |

统一入口是 `python -m ego_sim`。它按子命令延迟导入组件；`--help` 和 `models` 不导入推理或仿真库。旧 `python -m ego_sim.<module>` 接口仍可用于保留模块和冻结命令。

## 通用的部分

场景素材、标签、几何参数、事件时间、fit/validation 划分、运行预算与验收阈值来自 JSON。共用同一套相机/mesh/手物轨迹接口和证据检查。新场景不会生成一份专用 Python 修复脚本。

当前支持的是静态背景、选定的刚体和 MANO 手模型。照片 bootstrap 仅生成背景基线；交互资产、手物事件和尺度仍需配置或观察。复杂关节物体、可变形物体、严重遮挡和无法注册的视频可能需要扩展算法；不保证只改配置就能自动重建任意场景。

## 模型边界

只保留一套主线模型，见 `configs/model-stack.json`。EgoHSI3R 内含其手部检测器，五组模型不等于只有五个内部网络。MANO 是参数化几何，接触拟合使用解析几何与数值优化，未再加载 ContactOpt/CPF/HOMan 的预测网络。实际接入范围见 `contact_workflow.md`。

最终 demo 是预计算结果，播放不需要推理权重。Python/mjlab/Viser 等运行库仍需要安装。软件环境保留隔离，避免为了少一个目录破坏 Torch/CUDA 兼容性。

本次删除了未用于当前主线的 MapAnything、ViDiHand、Hunyuan3D 权重及 GPU overlay；保留 Pi4、MoGe、EgoHSI3R、SAM2、GroundingDINO 和单独的 MANO 资产。旧机器人、3DGS 和早期重复修复器已退出活跃代码；原始素材及最终 demo 不改写。
