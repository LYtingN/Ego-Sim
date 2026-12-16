# 单段 RGB 回放实验

输入来自[头戴视角仿真回放](https://k1000dai.github.io/aura-real2sim/#view=ego&t=0)，见[来源说明](https://k1000dai.github.io/aura-real2sim/credits.txt)。仓库只提供场景程序。通用入口见[使用手册](../../docs/guide.md)。

从仓库根目录安装 `.[worlds]`。准备 564 张 768 × 432、5 Hz 的 PNG，文件名从 `00000.png` 到 `00563.png`。将下方路径换为本地帧目录。编号除以 5 余 3 的帧仅用于同路线诊断。

```bash
R=runs/room-fit
python -m examples.agent037.prepare path/to/frames "$R"
python -m examples.agent037.register "$R"
python -m examples.agent037.global_map "$R"
python -m examples.agent037.refine "$R"
python -m examples.agent037.axes "$R/fit" "$R/refined/0" "$R/refine.npz"
python -m ego_sim world build examples.agent037.program "$R" "$R/world"
python -m ego_sim world verify "$R/world"
python -m ego_sim.worlds.clearance "$R/world/scene.xml"
```

检查相机是否注册到同一地图。首帧相机高度假设为 1.804 米，`observed.npz` 保存稀疏三角化点和相机估计。墙面延伸、遮挡家具、质量及关节阻力依赖场景先验。原始图像和独立评分缓存需另备。

## 稠密几何与三点回放

复现原结果需要同一份相机解，重跑特征匹配可能得到不同地图。使用新目录，先核对初次拟合的 SHA256。渲染需要 Mesa EGL 和 Noto Sans CJK。

```bash
export MUJOCO_GL=egl EGL_PLATFORM=surfaceless
sha256sum "$R/refine.npz" "$R/split.json"
# refine.npz  a7b688c6937d81585708b16368a6ea632f4572e4c893bcaa1cf9223a04e1ee28
# split.json  69a5daed7bca62d315ab97d90a2fa1831da49dd85f2a4e643231cd3ecb3b6297
D=runs/room-detail
N=runs/room-dense
python -m ego_sim world build examples.agent037.revision "$R" "$D/assembled"
python -m ego_sim world build examples.agent037.materials "$R" "$D/world"
python -m ego_sim world verify "$D/world"
python -m ego_sim.worlds.clearance "$D/world/scene.xml"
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

打开 `$N/three-points.html` 切换点云与实体，或观看 `$N/movie/three-points.mp4`。
