# Agent 操作协议

本工具链由外层 Codex/VLM 操作。Python 提供固定操作目录、证据和验收，不内置 LLM，不开启后台无人值守 agent。

## 自主编写场景

外层 agent 可自行选择算法、实现工具、编写场景程序和验证假设。可编程入口为 `python -m ego_sim world build <模块> <输入目录> <新候选目录>`。模块实现 `author(world, root, out)`，写入完整的场景与依赖文件，返回含 observations 和 priors 的证据记录。仅运行可信本地代码，模块直接使用当前 Python 进程的权限。命令检查拟合目录与拆分清单、原生编译和输出哈希，不能替代进程隔离或物理验收。[示例与证据边界](../examples/agent037/README.md)

下文是受管工作流的操作协议。已有请求内的冻结、锁、复用和验收规则仍然适用。

## 交付主线

源图盘点与任务物体拆分 → 共享相机与尺度参考 → 背景外观、支撑几何、交互资产分别构建 → 原相机下拟合／检查 → 物体与头手运动 → 接触修复 → G1 接触中心参考与独立 demo。按任务声明终点：静态场景可以省略接触阶段；用户要求操作轨迹、接触或完整验证视频时，这些就是必需工作。先生成可看的候选方便检查，但不能把首个候选当作任务结束。

先从源图列出任务参与者、支撑面、运动部件和遮挡，再写场景请求；不要用已有 mesh 的内容反推“场景有哪些物体”。每个任务物体需要独立资产、位姿和检查，垃圾桶的盖与箱体等运动不同的部件不能合成静态背景。外层 agent 检查分割和原生图，选择要修的实例与操作；Python 只执行、度量和保存结果。

照片背景与视频背景共用检测／分割工具和标签语义。`bootstrap` 自动把融合排除设置用于照片网格及相机参考特征；独立照片命令用 `--segmentation request.json`。源像素掩码经已知变换进入预测坐标，不能当作低分辨率掩码直接使用。原始网络点图保持不变，背景融合、选纹理和静态特征使用排除结果。先检查 `segmentation.jpg`；误把地毯识别成布料时，修正实例提示，不能靠增加照片或放宽网格阈值掩盖。

分割请求可用 `segmentation.prompts` 指向审查后的 SAM 提示，文件的 `image_sha256` 按顺序绑定完整源图。保留检测原始产物，在新运行中使用修正。照片与视频是不同输入批次，照片专用覆盖设置放在 `photo.segmentation`，不复用视频的像素提示。

SAM 同时导出原有 NPZ 和逐实例 PNG；`segmentation.json.mask_files` 记录实例名、路径和哈希。`assembly.observations.ignore_mask` 支持单路径或路径列表，验收时按源像素取并集并绑定所有输入，无需额外脚本合成遮挡文件。

照片输入可用 `ego_sim.photo_inputs.v1` JSON 按顺序列出 `images[].source/sha256`，路径相对 JSON；不必复制选中照片。`photos export <photo-run/scene> <baseline>` 校验已完成照片运行后导出候选基线并保留证据依赖。单录制可沿此入口接运动／资产阶段。SAM 的 `segment ... --images <selection.json>` 复用同一输入选择接口，在新目录准备源像素。

已有米制深度和相机时，`photos ... --backend calibrated` 复用相同分割、融合、原生渲染和导出。选择文件的每个 `images[].calibration` 用 `source/sha256` 绑定 NPZ，包含与 RGB 同像素的 `depth_z`（光轴深度、米）、OpenCV `camera`（相机到世界）、`intrinsics` 和 `gravity_world`。顶层 `calibration` 声明 `units: "metres"`、`coordinate_frame`、`depth_kind`、可选 `exclude_instance_ids` 与 `evidence` 文件哈希；排除实例时 NPZ 还需 `instance_labels`。仅显示／基线导出统一旋转到重力向下，保存变换，不重新估计尺度或相机。数据集真值深度必须标为真值，不能据此宣称 RGB 重建准确；示例见 `examples/public-loco/adt`。

三点请求可在 `videos[].calibrated_capture` 指向 ADT 适配器的 `capture.json`。入口核验视频哈希、采样时间、完整来源依赖，以及照片参考对同一 capture 的绑定；不能只凭坐标系名称拼接。注册保留标定相机和内参，不运行 PnP 或相机纠正；静态深度对应仍须通过原尺度检查。更换内参时复用腕点投影保持，整体平移手部而不拉伸局部关节。原内参和手部观测继续保留，完整手部缓存保存 `source_intrinsics`，接触阶段据此读取原像素观测。只有相机标定不代表手部准确，缺失或投影被拒绝的手仍不生成接触参考。

单条录制仍应推进候选构建；缺少独立验证限制的是质量结论。背景融合的 `mode: "candidate"` 可使用一条拟合录制：新增表面仍需两个配准视角的深度支持，源序列数量如实记录，不能接受为背景验收结果。正式背景验收仍要求两个 fit 录制和一个独立 validation 录制，旧 validated 模式不变。同一录制的裁片不重复计数。物体级构建可用照片／运动候选接 `assembly`；缺面先验须明确标注，并用可见轮廓、支撑和接触证据约束。

`bootstrap` 顶层 `mode: "candidate"` 同样允许一条 fit 录制，并传入生成的融合请求；省略时沿用 `fusion.mode` 或默认 `validated`，两处不能冲突。`--check` 与实际执行共用预检。照片使用 `backend: "calibrated"` 或经校验的 `reuse_reference` 时，不要求 Pi4 checkpoint、源码或 `photo_python`；新 Pi4 推理仍要求这些依赖及 CUDA。预检只检查本阶段使用的环境，融合请求只携带 vision/depth/sim 三个角色。`inventory_samples` 是整条视频的采样数量；短时间窗须包含至少两个可配准拟合视角，不能把通过预检当作已有足够几何证据。

注册完成但通过检查的 fit 视角少于两个时，`status/next/diagnose` 报告带证据哈希的 `insufficient_registered_fit_views`，根计划标为 `insufficient_evidence`。融合不启动、不消耗执行尝试；validation 视角不能补足 fit 数量。检查静态重叠和相机证据后 fork，不以重试融合代替修复注册。

`plan` 的 `mode: "candidate"` 允许后续阶段消费哈希验证过的候选场景；`mode: "validated"`（旧计划默认值）仍要求上游验收。两种模式均验证显式 `input_bindings`。候选执行成功不会接受任何 revision，也不证明重建准确。逐视频配准的证据不足写入 `unavailable_episodes`；其余片段继续过滤、导出和渲染。损坏输入、代码/依赖变更、运行时异常仍为执行错误，不自动重试。

相机定位和手部尺度分别保存。深度尺度不足时，若至少三个照片相机锚点包含源采样的首尾，可导出 `camera_only` 候选；中间非锚点标为未验证插值，手部世界坐标保持缺失，不能获得三点或接触验收。首尾相机缺失则不外推；已定位相机仍保留在 `camera-observations.npz`。完整手部入口会在模型解码前拒绝缺失的尺度，不用默认比例补齐。

尺度可用时也保留所有独立通过 PnP 检查的相机，不因该帧缺少深度尺度而丢弃定位。`anchor_valid` 与 `depth_scale_valid` 分别记录相机、尺度支持；全局尺度仍只由原门槛下的有效深度帧估计。新配准可能因此改变旧算法的非锚点相机；已有冻结 task/contact/G1 参考不会自动替换。

所有片段均未配准时，`status/next/diagnose` 返回 `no_localized_motion_episodes`，绑定注册报告哈希并列出各片段原因。根计划标为 `insufficient_evidence`；不启动导出、不消耗导出尝试。混合批次中已配准片段和满足边界条件的相机候选仍可继续，不能用旧基线片段代替失败的新数据。

根计划的 `mode` 会传入未冻结的阶段请求，无需逐份重复填写。单条录制可运行 task/contact 候选；原生检查与独立验证分别记录，缺少独立验证不能接受为已验证结果。`source_sequence` 按原始录制统计，裁剪片段不能增加独立样本数。

背景、三点恢复和相机检查的 `photo_reference` 可省略，入口从 `baseline_scene/parameters.json` 的 `background.photo_reference` 取得同一坐标来源。显式填写的照片参考必须与场景来源一致，根计划和独立 workflow 初始化均在执行前检查；依赖快照中的原文件链接仍支持。没有来源记录的旧场景继续要求这些阶段显式填写参考。只使用已有场景的手部、刚体、任务和接触阶段不再强制填写照片目录；显式保留的路径仍检查并绑定来源。

事件允许保留未观察到的 `lift_off` / `set_down`；接触区间由观察到的接触和松手约束，不据此虚构支撑或腾空状态。需要支撑锚点的路径规划仍要求相应事件。接触初始化若缺少物体或手部位姿，直接报告缺失的源时间区间，回到上游修复。

刚体观察的 `occlusion_refinement` 可复用目标掩码，仅修正手遮挡。默认使用 MANO 投影提示；漏检时可设置 `prompts` JSON 列表，每项包含 `episode`、`index`、`side`（左 0 / 右 1）、`image_sha256`、源像素 `points`、二元 `labels` 与 `box_xyxy`。必须先看对应源图；提示绑定图像哈希，输出保留原遮挡掩码及逐手提示诊断。检查 `review.jpg` 后再判断拟合结果，不改目标轮廓来迎合模型。

新视频没有观察缓存时也执行同一遮挡修复：原始分割保存在操作的 `raw`，修复产物在 `data`；未声明修复时仍直接输出 `data`。`prompts` 相对所属请求解析，在根计划生成冻结请求前转为确定路径。

`python -m ego_sim plan run <plan.json>` 默认推进到当前可执行阶段结束（最多 100 步）。`delivery` 只需声明独立的 `preview`、`bundle` 目录及可选 `render` 设置；最终必需阶段、全部片段、scene/review 与该阶段的 sim runtime 自动接入。生成的 gallery 请求保存在输出旁的 `.requests`，内容按哈希固定，不写入冻结操作目录。旧的显式 `stage`、`request`、`python` 继续可用；显式 request 与根 delivery 不能同时填写 render，错误上游不会被自动替换。

运行器复用 `preview` / `demo`，完成渲染后导出独立包。validated 模式在渲染前要求 gallery 覆盖根计划的全部片段；candidate 模式允许显式请求先交付可用片段，自动请求始终包含全部计划片段。两者均通过 `continuation.delivery_coverage` 检查实际播放包，缺片段或重复 ID 均不能完成任务。`--max-steps 1` 保留单步调试。`all_stages_executed`、`delivery.complete`、`ready_for_use` 分别表示执行完成、播放包完整、验收链通过，不能相互替代。

`plan run` 遇到执行／完整性错误、证据阻塞，或上游就绪后的输入绑定错误时返回非零退出码，保留完整 JSON 诊断。正常的单步暂停、等待视觉审阅和候选质量拒绝仍与执行失败分开；退出码 0 不代表验收通过。

交付渲染的标准输出和错误写入 `delivery.preview/render.log`，不混入根计划的 JSON 标准输出；渲染失败会指明日志路径。已有播放包仍先验证再复用。

可选 `delivery.g1: {"output": "g1-references"}` 在同一次 `plan run` 中，从核验后的 demo 逐片段导出 G1 参考。输出与 preview/demo 分开，子目录与片段 ID 同名；默认 `include_head: false`，其他 retarget 参数放在 `delivery.g1.settings`。来源场景自动绑定，无需另写 G1 请求。已存在的参考必须匹配源片段、参数及上游哈希；损坏输出不会原地重写。声明后，`delivery.complete` 同时要求全部 G1 参考完整；`delivery.g1` 单独报告中心对齐范围，不能替代接触、可达性或动力学验收。

外层 agent 以 `continuation.task_complete` 和 `pending_stages` 继续工作；渲染完成后仍要检查原生对照图、提交限定范围 review，并对失败项 fork 修复。三套科学配置耗尽才记录具体缺失证据；不把等待外层视觉检查当成需要用户再次说“继续”。程序不会嵌入 LLM 或自动接受视觉证据。

`assembly` 沿 `assets.build → scene.assemble → assembly.review` 执行；场景可作为 `endpoint: "scene"` 独立交付，不要求 MANO 或机器人阶段。请求包含资产、每条视频的摆放/显式物体参考关键帧、观察背景显示开关和视角。资产支持已有参数模型、通用 `compound` 部件和 `kind: "mesh", source: "…npz"` 的独立拟合结果；几何来源必须标为 `observed_fit` 或 `completion_prior` 并说明证据。完整资产的未知背面、厚度、材质/质量和物体参考关键帧不自动变成观测。组装保留原相机与手部轨迹、观测网格和独立凸碰撞部件；原生回放不执行抓握动力学。

场景构建参考 [Real2Worlds2Real 的重建流程](https://github.com/real2worlds2real/real2worlds2real/blob/main/end_to_end/docs/reconstruction.md)：盘点任务物体、支撑面和背景 → 编辑资产 → 原生组装 → 原相机视角对照与任务几何检查 → 局部修复。优先检查物体是否齐全、轮廓与比例、开口/杯把等接触结构及摆放，再细化外观；错误几何不能靠调整手轨迹掩盖。修复沿用现有 request/fork/review，不新增房间专用脚本。

`assembly.json` 的 `declared_assets_built` 只表示请求列出的资产已生成，不能证明场景完整。`assembly.review` 渲染原生回放，并对 `observations` 中声明的实例掩码逐帧检查 IoU；未声明的物体仍需结合源图审查。失败项保留 episode、instance、frame、split 和对照图哈希，任一项失败都会阻止接受。

`surface_contact.prepare` 在加载 MANO 和原生仿真前写入 `input-check.json`，检查交互物体声明、已确认接触区间和实际初始化参考的覆盖。缺失手／物体支持保留原时间段，不自动补齐。所有 pipeline 的 `diagnose` 都返回失败操作日志；接触输入失败同时返回该报告的问题和哈希。入口通过不代表碰撞几何或接触质量已通过验收。

可选 `appearance.fit → appearance.review` 用 gsplat 训练背景外观。请求只增加已完成的 `appearance.background_run`、训练分辨率、迭代数和随机种子；复用其已配准相机、源图和前景排除。高斯中心固定在至少两个拟合视角支持的观测网格上，优化颜色、不透明度和有限尺度，不优化相机、物体或接触轨迹。原生 mesh 提供任务物体遮挡与低覆盖区域的回退；高斯不参与碰撞。审阅同时比较原网格、初始高斯、训练高斯与最终混合渲染，记录外观退化。缺少独立验证只能交付候选，不能接受为完整世界。示例与 CUDA 环境见 `examples/public-loco/egohumanoid/README.md`。

已有独立扫描时用 `scan.register → scan.review`：请求声明扫描 mesh、录制点云、可选原始 Gaussian PLY，以及配准门槛。工具执行刚体 FPFH/RANSAC + ICP，保留空间留出误差，统一变换视觉网格与高斯，不缩放或修改参考轨迹。降面只作用于显式记录的视觉 mesh；扫描没有自动变成碰撞几何。空间留出不代替独立录制，原相机对照仍需审查。根计划根据实际高斯资产选择 appearance runtime，并将所有源对照 JPG 纳入冻结依赖。捕获导入与扫描世界构建分开，mapping 调试网格不进入房间表面。

额外运动物体使用 `assembly.episodes[id].moving`，每项声明 `name`、`asset`、`trajectory`。例如 `{"name":"vessel","asset":"vessel","trajectory":"object_pose_vessel"}` 指向源 `episode.npz` 中逐帧的世界刚体位姿（N×4×4）；时间轴共用 `t`，不接受缺帧或额外静态摆放。主交互物体仍使用 `object`。组装、源相机检查、demo、G1 参考视频和接触碰撞同步读取这些轨迹；自由动力学不强制回写参考位姿。每个运动实例也必须有原生轮廓证据。

铰链部件可用 `hinge` 替代 `trajectory`：声明静态 `parent`、父坐标系的 `pivot/axis/rest_pose`、`range_rad`，以及覆盖片段的 `time_s/angle_rad` 关键帧。`evidence_frames` 绑定开合证据原图；角度、尺寸与动力学参数若未测量，仍是先验。组装生成独立角度和刚体轨迹，回放按角度插值沿铰链运动，自由仿真保留被动铰链并停止强制回写。已有接触参考只有在所有原运动数组和轨迹文件不变时才可继承；新增障碍物不会继承旧场景的接触验收，必须重新检查碰撞。

接触默认选择主交互物体 `object`；视频可用 `contact_target: "door"` 选择既有 `moving` 实例。此入口要求 `initialization: "source"`、`max_object_shift_m: 0` 且不启用 `joint_fit`，只修手部，不修改实例运动。铰链按原角度轨迹采样，不能用平移线性插值偏离转轴，也不复制自由物体。准备、独立检查、回放和 G1 共享目标身份；目标不能同时作为自己的场景障碍。此接口不估计铰链参数或修复错误门轨迹。

`hinge.landmarks` 可替代手填角度：至少两个原始采样帧，各含 `frame`、四个非共线的部件局部 `points_local` 和源图 `pixels`。固定相机、资产和铰链，仅在原 `range_rad` 内拟合逐帧角度；与可选的显式 `keyframes` 合并后必须覆盖片段且时间不重复。未标注时段仅作角度插值。`scene.json` 的 `hinge.angle_fit` 记录源图哈希、像素残差和是否触及关节边界；边界解或大残差应回查相机、尺寸和铰链，不能作为角度恢复成功。原生轮廓检查仍是独立步骤。

接触准备自动纳入所有已声明运动物体的碰撞部件；旧 `collision_geom_prefixes` 只限制静态几何，不能因名单未更新而漏掉新增运动障碍物。跟踪用的人手和头部标记仍排除。

仿真接触/约束缓冲区默认按碰撞部件数量分配，显式 `physics.max_contacts/max_constraints` 仍生效。这个容量估计用于容纳扫描资产，不证明碰撞几何准确，也不保证任意重叠场景都不会溢出。

标定数据中的非 MANO 手表面可以作为 `visual_left_vertices/faces` 或 `visual_right_vertices/faces` 保存在 episode，顶点与源时间同步，面拓扑固定。它只用于回放和遮挡检查，没有碰撞、控制或抓握参考语义；不能覆盖已有的规范手表面。HOT3D 导入用此接口保留缺少本地 MANO_LEFT 模型时仍可解码的 UmeTrack 左手，规范左手关节仍保持缺失，右手 MANO 数据不变。

组装验收自动检查请求中每段视频的静态参与者和交互物体是否都有原相机观测；空检查集不再记为通过。`diagnose` 返回具体缺少检查的实例，或轮廓不符的帧。外层 agent 先修几何／摆放，再恢复物体运动，最后修接触。相机错误需要回到统一相机参考；不能单独移动手轨迹或只改渲染视角掩盖错位。

资产构建输出局部坐标中的视觉 mesh、独立凸碰撞部件及构建清单，不修改轨迹。可单独运行 `python -m ego_sim assets build request.json --output asset-build`；`assembly.backend` 选择 `preview` 或 `blender`，缺 Blender 时显式失败。旧的罐子专用 `assets fit` 与场景导出已移除；旧运行仍使用冻结源码。导入 NPZ 使用 `vertices/faces`、可选的成对 `uv/texture` 和连续编号的 `collision_vertices_N/collision_faces_N`，保留输入尺寸与坐标。米制 GLB/PLY/STL 可直接作为 mesh 的 `source`，由已有 CoACD 接口生成独立凸碰撞近似；workflow 自动使用含 CoACD 的 sim runtime，无需手动转换或伪造纹理。视觉扫描保持原形，碰撞近似另记来源，不能把凹物体整体当凸碰撞体。

`kind: "reconstruction"` 在同一 `assets.build → scene.assemble → assembly.review` 中读取固定相机与统一物体参考，把拟合轮廓转换到物体局部坐标系，构建有界 visual hull 并投影源图纹理。它读取但不修改轨迹，复用 geometry 环境的 Open3D。模板见 `configs/object-reconstruction.example.json`。`source` 是同一局部坐标系中的 NPZ 先验，碰撞部件逐数组保留；默认搜索范围为先验包围盒的 1.5 倍，也可声明 `bounds_local`。`resolution` 为最长边体素数，允许 16–96。局部原点、轴和尺度必须与被替换实例一致。

`reconstruction.observations` 只允许 fit 录制的真实捕获帧，提供源图尺寸的物体 mask 和可选 `ignore_mask`；遮挡像素不参与 carving 或贴图。`instance` 可为任务物体 `object`、已有静态实例或已有运动部件，但不估计新铰链。拟合采用至少两视角支持和一像素轮廓容差，所有图像、掩码、源资产与参考进入依赖快照。未用于拟合的检查帧放在 `assembly.observations`；同一视频的留出帧仍不是独立录制验证。

输出仍为标准 mesh NPZ，增加 `texture_observed` 和 `texture_source_view`；`.fit.json` 记录局部边界、边界截断、纹理支持与来源。不可见纹理为中性灰，背面与轮廓无法约束的凹面属于补全先验。几何只替换视觉资产，不代表新形状已满足抓握或碰撞；必须检查原生实例图和逐帧 IoU，不能用构建成功代替验收。

组装保留未被同名替换的静态实例，移除须在 episode 的 `remove_static` 列出。`object` 只声明资产时保留已有物体轨迹；显式 `pose/keyframes` 才替换初始化。已有 task/contact 轨迹时拒绝另设物体运动。相机、头/手轨迹与派生参考一并保留。

`assembly.observations` 每项声明 `episode`、原生实例名 `instance`（运动物体固定为 `object`）、episode 的 `frame`、源图同尺寸二值 `mask`、可选 `ignore_mask` 和明确的 `min_iou`。选择与源 RGB 时间相同的采样帧，禁止拿邻近帧作精确对照；split 继承视频声明。源图与相机内参的宽高比不同时，必须在场景的 `replay.source_preprocessing` 声明 `resize_pad` 或 `resize`；对照视频和掩码使用同一像素变换，补边不计入指标。忽略区域没有剩余目标像素时不能记为通过。指标同时受形状、位姿与遮挡影响，不单独认证几何完整性或实测尺度。

已有 bundle 的估计时间线与捕获时间不同时，可在 `bootstrap(reference: "source")` 声明 `capture_sampling`，按每个 episode ID 给出完整的 `indices`（`full-hand.npz` 的源采样下标）。入口在新评测副本上插值位置和最短弧旋转，拒绝外推，保留缺失值及来源哈希；原包不变，辅助 full-hand 缓存仍保留原时间线。可选 `images` 每项用 `capture_index/source_frame/source/sha256` 绑定原分辨率源图。此选项只用于共同评测副本，不能冒充重新拟合或新增观测；基线与候选必须采用相同采样、掩码和验证器重新评分。

EgoHSI3R 的三点导出自动写入已知的 `resize_pad`，完整手部阶段保留该信息；导入外部轨迹时仍需声明实际像素变换。预览可消费完整手部或接触阶段的 review，校验各自轨迹和原生图像哈希，并显示相应检查范围；人手姿态一致性不能替代手物接触检查。

原相机检查通过 `RigidEpisode.set_camera` 设置观察位姿并应用 camera-to-head 外参；平滑后的 head 不能代替图像相机。手部、刚体、组装、背景、接触检查及导出视频共用此入口，轨迹数据不变。原生投影测试覆盖非零外参、不同焦距与偏心主点。

资产可用 `image_placement` 声明帧号、像素、资产局部点及世界支撑平面；通用射线交平面计算摆放，原始相机与手轨迹保持不变。平面、尺寸和背面仍是显式先验。`rigid_motion.shape_backend: "mesh"` 使用真实三角形轮廓评估，`seeds` 可显式绑定每段视频的初始框；分割缓存同时校验这些设置。

静态资产也可用 `pose_landmarks` 代替手写 `pose`：至少两个原始采样帧，每项包含 `frame`、四个以上非共线的 `points_local` 及对应源图 `pixels`。组装使用固定相机和既有像素变换拟合一个共享刚体位姿，将逐视角源像素误差写入 `assembly.json`，标点源图进入冻结依赖。此处只优化位姿，资产尺寸仍来自请求；同一视频的多个帧不构成独立验证。继续用 `assembly.observations` 检查可见轮廓，不能用拟合残差替代验收。缺省查看视角和背景外观继承基线，无需在每阶段重复设置。

补充静态视角可通过 `assembly.camera_run` 指向已完成配准的 background 运行，并在 `pose_landmarks` 用 `view` 代替 `frame`，按 `views.prepare/sampling.json` 的索引标注源像素。相机与坐标变换从验证过的产物读取，无需抄写矩阵。接口检查照片参考、视频身份和 split；拒绝未配准视角和 validation 视角参与拟合。可与片段内 `frame` 标点混用，仅约束静态资产，不修改任务相机或手／物体轨迹。补充帧不因来自同一录制而成为独立验证；原生轮廓检查仍使用片段内观察。

静态相机匹配默认 SIFT；近视角低纹理素材可声明 `registration.matcher: "flow"`，并在请求中排除运动区域。光流匹配须通过双向一致性和局部纹理检查，再经过相同的 PnP、留出重投影及深度尺度门槛。不能把移动杯子或人的特征当静态相机证据。

PnP 在同一批 RANSAC 训练内点上比较 EPNP/LM 与 SQPnP/LM，按正深度和训练重投影误差选择位姿；留出对应点只用于验收。`pose_refit` 保留两者误差与求解异常，不增加请求参数或放宽门槛。通过匹配一致性仍不代表实测相机准确度。

`motion.temporal_camera_refinement` 可单独使用连续帧静态特征，不要求桌面资产。仅在 `motion.static_surface_registration.enabled` 为真时读取桌面先验并检查留出轮廓；请求了桌面约束却缺少证据仍须失败。关闭时报告 `support_enabled: false`，不宣称支撑几何通过。相机方向候选保持原平移和照片锚点，分组留出检查与原生源相机对照均需审查。此阶段会生成新的感知轨迹种子，不能绕过 task/contact 重验直接替换已有接触参考。

接触期任务点是物体坐标中的固定抓握偏移，随物体旋转，不是物体中心。杯把等局部接触可用 `joint_fit.contact_region_bounds_local` 选择闭合碰撞部件；非接触表面仍参与碰撞检查。短片段未拍到释放时，源图审查可明确标记 `contact_at_clip_end`，保留 `release: null`；不编造释放时刻。它不证明力闭合或自由抓握。

模板见 `configs/task-scene-plan.example.json` 和 `configs/task-scene.example.json`。先填写已存在的素材/运行库路径、任务资产和阶段请求；模板数字只演示接口。候选计划仍需明确选择可用片段，并在根计划与上游清单保留未配准视频。检查相机可在 `assembly.render.orbit_camera_to_world` 声明 OpenCV 4×4 位姿，在扫描坐标的重力不沿 +Z 时控制画面 roll；不会旋转或缩放原轨迹。

同一时刻只运行选定阶段，不同时加载全部模型。模型分工和本地文件检查见 `python -m ego_sim models`。默认主线使用 Pi4、MoGe-3、EgoHSI3R、GroundingDINO、SAM2；MANO 是形状资产。SAM 3、SAM 3D Objects 和 FoundationPose 的可选接口见 [物体适配器](object_model_adapters.md)，已通过真实权重官方 GPU 冒烟。桌面罐子的三套候选调查已完成，最终共同评测低于冻结 source 基线，原默认后端保持；结果见[最终比较](../maintenance/model-convergence-20261209/candidate-appearance-evaluation-results/REPORT.md)。桌椅/容器等几何先验须由请求明确声明，不能称为观察到的表面。

背景请求可选 `appearance.mode: "reconstruction"`，通过原有 `appearance.fit/review` 执行。此模式绑定并验证上游 `depth.infer`，用至少两个拟合视角的深度一致性筛选初始点，联合优化 Gaussian 几何和外观。初始点最多 100,000 个，增密达到该数量后停止增长；预测深度约束不等于实测尺度。默认 `"surface"` 保持旧行为。两种模式都继承已有接触参考，不改变碰撞几何；原生对照和独立验证要求相同。

## 工作循环

1. 看原图和视频 contact sheet，确定同一物理场景、移动物体及独立 fit/validation 视频。
   `inventory` 支持单个视频和 LeRobot 等嵌套视频目录。同一录制的裁片声明相同 `source_sequence`，不得跨拟合／验证；公开样本只有一条录制时，单独报告组件实跑，不伪造独立验证集。
2. 新场景从 `configs/scene-bootstrap.example.json` 开始。其他通用请求分别为 `three-point.example.json`、`full-hand.example.json`、`rigid-motion.example.json` 和 `surface-contact.example.json`。它们的路径是待填写的模板，不是现成数据。
3. 通过 `python -m ego_sim workflow status/diagnose/next --run <run>` 检查状态。`workflow catalog` 列出允许操作。
4. 配置变动使用 `workflow fork` 创建新运行。冻结源数据、代码快照和已接受证据不得原地修改；重用仅限哈希依赖检查通过的阶段。
5. 用 `workflow step --operation <operation>` 执行。失败先读日志；显式 retry 前检查输入。文件锁有效即视为有写入者，不依赖 PID 是否可见。
   `step/run` 遇到执行失败或证据阻塞时保留 JSON 诊断并返回非零退出码；`run` 不自动重试失败操作。候选的质量检查不通过仍可执行完成，不能把退出码 0 当成重建验收。
6. 原生对照图需由外层 agent 检查，review 明确绑定图像和指标 SHA256。门槛失败必须拒绝或补证据，不能自动降低门槛。
7. 每次修复调查最多三套科学配置。没有足够视角或尺度证据时记录缺失项，不反复试参数。
8. 通过 `preview prepare/render` 制作逐段参考；`demo export/status` 将最终结果导出为独立包。播放完整性和重建验收是不同结论。

已有独立 demo 可通过 `bootstrap` 导入为标准基线：请求使用 `ego_sim.scene_bootstrap.v1`，声明 `bundle`、逐视频 `id/path/sha256/split`，以及可选 `photos`、`source_preprocessing`。导入验证包清单、视频哈希并保留原 split；`reference: "source"` 排除派生 task/contact 参考，默认 `"bundle"` 保留。原包不变，缓存几何不因此获得新验收。此基线可直接用于 `assembly`，无需已退役的 `photo_reference`；其源依赖仍进入冻结清单。独立包的哈希清单约束交付内容，清单外的运行时缓存不属于交付证据。

已有有效接触修复时，场景重建默认继承它。新方法须与这条修复基线比较，不能只对比未经修复的原始轨迹。G1 的 XYZ 保真约束作用于修复后参考；锁死修复前的网络预测是另一项实验，不是这一约束的实现。

下游统一通过 `motion/reference.py` 读取当前参考：接触区间用 surface，其余用 task，源数据保留。新产物记录语义和上游绑定，缺失、手别不符或依赖变化不能静默退回原始轨迹。完整素材主线见 `examples/contact-pipeline/plan.json`；`endpoint: contact` 检查最终参考及交付范围。请求中缺省的上游路径由 `input_bindings` 填入新的冻结请求，旧请求不重写；单一上游自动检查 `baseline_scene`。

逐视频 operation 绑定用 `videos.*.<field>` 和路径中的 `{episode}`，按请求内唯一的片段 ID 展开。它选择通过哈希检查的最新已完成操作，检查对应产物和来源视频／划分，避免复制每个视频的列表下标与 `000` 目录。手动指定错误路径仍失败，不自动替换。多上游的场景来源仍需明确声明。

外部标定输入也需检查坐标语义：同一 capture ID 不保证 mapping 与 mocap 的位姿数值一致。相机坐标中的手部观测先注册到选定的场景相机；接触与 G1 阶段只消费该统一参考。`full-hand.npz` 的 `inherited_scale` 可为旧标量或按 left/right 排列的两个值，接触准备选择 acting hand 的值，不缩放世界轨迹。混有未连接点云和调试三角形的 PLY 不能凭扩展名充当房间表面，见 Xperience 2 公开输入调查。

`initialization: source` 的接触候选不必另建 task 阶段：统一参考入口允许其通过 contact 终点检查并导出 G1。机器人参考只覆盖已修复区间，源支持读取规范 episode 关节；视觉补充手不能补齐机器人目标。已有 task 的源参考依赖仍必须完整。

## 新旧结果比较

修改算法前确定基线、固定输入与评价设置，按 `configs/comparison.example.json` 声明指标方向。用现有入口运行：

```bash
python -m ego_sim plan compare comparison.json --output comparison-report.json
```

此操作只读两个已完成运行，复用 workflow 的输入、快照、产物和依赖哈希检查，报告绑定 request、review 与原生图像的哈希。不修改 revision，不自动接受候选。比较按 episode ID 对齐，逐项保留改善、退化、失败检查和缺失数据，不用平均总分掩盖某个片段失败。

`min` / `max` 表示数值方向；`equal` 用于留出样本数等必须相同的量；`observe` 只展示变化。速度下降不一定表示动作更好，因此模板只观察速度并保留原来的速度门槛。未配置的指标仍列出，但不推断优劣。缺失或非有限指标不记为改善。

输入哈希、科学请求（包含阈值与采样）、片段划分、验证入口源码或依赖快照变化时，报告 `incomparable`，同时保留原始数值差异。运行库路径和调查编号不参与科学请求比较。报告列出全部源码变化，入口源码相同仍不能证明其导入依赖或外部运行库等价；正式算法对比须把两组固定输出放到同一验证器和环境中重评。配置变化也应先做共同评价，不能通过忽略门槛差异制造改善。

外层 agent 据此检查原生图像，保留旧基线或提交限定范围 review。更改验证代码后不得直接用新旧分数宣称提升。已有开发验证片段如果反复用于修复决策，不能再作为最终未见测试集。比较工具补全的是迭代证据，不等于实现了机器人自由动力学或论文级 benchmark。

## 保留的流程

| pipeline | 职责 |
|---|---|
| background | 取帧、分割、深度、相机注册、融合、背景验收 |
| scan_registration | 独立扫描与录制点云的刚体配准、原生对照；不修改参考或构建碰撞 |
| appearance | 固定观测表面的 3DGS 外观训练、原生对照与独立外观检查 |
| assembly | 从请求组装任务资产，原生渲染候选；保留观察网格与补全先验 |
| three_point / full_hand | 视频相机与头/腕、MANO 关节与手部朝向 |
| container / rigid_motion | 独立容器形状与交互刚体轨迹 |
| task_trajectory / surface_contact | 运动学路径和完整手/物体接触 |
| event_observations | 源视频事件与手别证据 |
| interaction_audit / camera_audit / support_audit / trajectory_audit | 独立诊断，不修改或自动接受重建 |

机器人侧提供 `retarget export/status` 任务参考导出，也可通过根计划的 `delivery.g1` 统一交付：由已修复抓握中心和 Dex3 固定偏移生成 G1 三点参考，见 [G1 参考导出](g1_retarget.md)。使用新输出目录，不修改冻结输入；它不是重建验收步骤。当前目录不含全身 IK、策略训练、自由抓握验收、旧圆柱手部修复器或备用照片推理后端。`workflow/plan.py` 保留对不支持的机器人训练／可行性验收请求的拒绝检查。

当前机器人侧终点为 **抓握中心与腕姿参考**，逐指开合和全身控制暂不纳入必需阶段。`include_head: false` 可跳过头部。`surface_contact` 处理 MANO 源参考，`retarget` 检查中心对齐；示意手指姿态不构成实际接触验证。

G1 原生视频同时输出指定姿态的 `geometry.json`，在原始参考采样点检查 Dex3 掌／指碰撞体与任务物体、其他已声明场景碰撞体的间隙及穿透。它复用已有指姿模板，不改变 XYZ、不增加控制配置或自动接受参考。诊断范围与未覆盖几何见 [G1 参考导出](g1_retarget.md)。

## 当前结果与清理

公开源码不附带私人 demo。用自己的请求生成 preview，再导出自包含 demo；交互查看用 `bash scripts/view_mesh_scene.sh <demo-path>`。包内相对路径、mesh、轨迹、RGB 与源绑定证据不依赖旧运行。

未通过的候选可以导出以便检查，但继续保留失败状态。参考回放不等于自由动力学，采样几何通过不等于连续碰撞证明，模型尺度不等于实测尺度。

设计参考：[Agentic Real2Sim](https://github.com/agentic-real2sim/agentic_real2sim) 将视觉处理、物理先验、场景准备和仿真反馈分工；[Agentic Real2Sim2Real](https://agentic-real2sim2real.github.io/) 以场景和演示复现及差距报告作为 real2sim 产出。本工具采用可执行任务场景与证据分层，不引入其多 agent 编排。[Workhorse](https://hybridrobotics.github.io/workhorse/) 的五点人体数据、视觉规划和全身跟踪主要面向控制，不是单目完整场景恢复方法；不将它作为补全几何或物理准确性的依据。

生成运行使用 `python -m ego_sim cleanup plan/apply`。默认保留已接受版本与依赖，保护文件锁。用户明确授权仅保留最终 demo 时，必须先导出/验证独立包，再记录具体退役名单和原因；apply 重查哈希。原视频、照片、模型和环境不属于该运行清理工具的范围。

模型、原始素材、第三方 checkout 和本地维护记录不随源码发布。发布范围和第三方使用条款见根目录 README 与 THIRD_PARTY_NOTICES。
