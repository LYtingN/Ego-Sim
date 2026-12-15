# 第一视角场景回放

[项目首页](../../README.md) · [演示目录](https://github.com/LYtingN/Ego-Sim/tree/main/docs/demos)

## 桌椅房间搬罐

`chair.mp4` 是作者授权展示的第 01 段实拍与仿真对照，约 23 秒，无音轨。`chair.gif` 选取其中第 6 至 18 秒。左上是实拍画面，左下是同相机视角的渲染，右侧是剖面视角。黄色、青色和玫红色分别标记相机光心、左掌和右掌。缺失时不显示对应点。画面包含房间和双手，公开的[场景配置](../../examples/interiors.json)含部分估计尺寸和布局。

两张桌子和罐子沿用重建资产，椅子、帘布、墙面等含几何先验。整套 12 段中有 2 段通过全部自动检查。视频展示参考运动，未验证自主抓取。未发布原始采集文件、完整纹理包或全部录制。搬罐媒体供展示，其他用途请联系作者取得许可。

## 纸盒与持杯

纸盒和持杯两段 MP4 均以原录制时间对齐。左上为实拍，右上为人手与物体的运动学回放，左下为场景外部视角，右下为同一相机下的 G1/Dex3 参考。动图选取其中三路的短片段，以 6 fps 循环。黑色空白处可能是没有观测到的表面或未建模的背景。

| 场景 | 原录制时间 | 机器人参考点数 | 可以检查的内容 |
|---|---|---:|---|
| 搬运纸盒 | 48–67.50 s | 1,560 | 从桌面拿起、行走、靠近箱子。该版使用重建的纸盒网格，留出轮廓没有改善。没有独立验证录制。 |
| 持杯与倾倒 | 0–4.97 s | 90 | 约 2 s 起有右手参考。左手和倾倒容器仅作交互上下文。没有模拟液体或补出放杯动作。 |

## 机器人能获得什么

机器人参考文件保存手腕位姿、任务点、物体位姿及有效性标记。导出按抓握中心对齐。两个演示均使用已有重建结果及参考文件，重新渲染了机械手。青绿色便于从背景辨识手指，指关节使用接触加权的半闭合模板。视频用原相机外参和内参，无全身逆运动学、策略执行或自由抓取。

纸盒和持杯两段参考的文件与抓握中心对应关系已核验。按规定姿态进行的碰撞距离计算仍有无效帧，纸盒和持杯分别有 267 和 72 个参考时刻无法给出完整距离。两者都无法报告可靠的接触间隙 P90。参考点数指轨迹采样数，与视频帧数不同。

## 来源与使用范围

- **纸盒**使用 OpenDriveLab 的 [EgoHumanoid](https://huggingface.co/datasets/OpenDriveLab/EgoHumanoid) 样例，见[数据清单](../../examples/public-loco/source.json)与 [Apache 2.0](Apache-2.0.txt)。选取原录制的部分时段，重采样并合成多视角画面。人手视角沿用已渲染的高斯背景，机器人视角使用同场景的纹理网格。
- **持杯**使用 Meta Platforms Technologies, LLC 的 [HOT3D](https://facebookresearch.github.io/hot3d/) 数据，经 [BOP HOT3D](https://huggingface.co/datasets/bop-benchmark/hot3d) 获取 Aria 片段 001900。画面经过相机校正、方向调整、重采样和多视角合成。
- 手部几何涉及 [MANO](https://mano.is.tue.mpg.de/) 及数据源提供的手部表示。机器人手外观取自 Unitree [G1 / Dex3-1](https://github.com/unitreerobotics/unitree_ros/tree/24d6307f8598/robots/g1_description) 并重新着色。未分发手部模型文件、原始标注或机器人网格。

### 持杯演示的许可

`mug.gif` 和 `mug.mp4` 供非商业研究展示。根据 [HOT3D 数据协议](https://huggingface.co/datasets/bop-benchmark/hot3d/blob/main/hot3d_dataset_license_agreement.pdf)，两份文件中的各类素材及其改编部分按下列条款分别提供。

| 组成部分 | 适用条款 |
|---|---|
| 实拍序列、相机及物体位姿等非手部标注的改编部分 | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) |
| 手部标注的改编部分，包括依据标注生成的手部参考 | [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) |
| HOT3D 三维物体模型 | 数据协议中修改后的 CC BY-SA 条款，禁止出售许可材料或将其纳入待售产品 |

再利用时请保留署名、来源、改动说明和相应许可。两种[相同方式共享许可](https://creativecommons.org/share-your-work/licensing-considerations/compatible-licenses/)不能互相替代。本项目不对合成后的整个文件授予单一的 CC 许可。

演示媒体不适用仓库代码的 MIT 许可。源码压缩包不包含演示视频和动图。更多说明见[第三方声明](../../THIRD_PARTY_NOTICES.md)。
