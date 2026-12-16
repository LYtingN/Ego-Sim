# 第一视角场景回放

[项目首页](../../README.md) · [演示目录](https://github.com/LYtingN/Ego-Sim/tree/main/docs/demos)

| 视频 | 时间范围 | 画面说明 |
|---|---|---|
| 桌间搬罐 | 第 01 段，约 23 秒 | 左侧对照实拍与仿真，右侧显示相机和双掌。椅子、帘布与墙面含推断几何 |
| 搬运纸盒 | 48–67.50 秒 | 从桌面拿起纸盒，行走并靠近箱子 |
| 双手倾倒 | 0–4.97 秒 | 约第 2 秒起显示右手参考，未模拟液体 |

纸盒与倾倒视频对照实拍、人手回放、外部视角和 G1 / Dex3 参考。指关节采用示意姿态。视频展示运动学参考，评测范围见[结果与限制](../guide.md#已知结果与限制)。

## 来源与使用范围

- **搬罐**为作者授权展示的实拍与仿真对照，含房间和双手。[场景配置](../../examples/interiors.json)含部分估计尺寸和布局。其他用途请联系作者取得许可。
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
