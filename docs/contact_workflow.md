# 完整手 / 物体接触主线

只保留 `surface_contact.prepare → surface_contact.fit → surface_contact.review` 作为完整手接触优化入口。旧腕部平移和圆柱专用修复器已退役，共用的 MANO 旋转与前向几何保留在 `contact/geometry.py`。

## 输入与输出

请求从 `configs/surface-contact.example.json` 填写：基线场景、每段视频、原始手部估计、物体遮罩、已审阅事件、独立验证划分、MANO 路径、优化预算和验收门槛。尺寸、朝向或接触时间未知时需明确标记先验，不自动变成测量真值。

准备阶段冻结相机、手部、物体、遮罩和原生 mesh 证据。手部与遮罩可使用各自真实时间轴；只插值相机/内参等数值，不把插值遮罩当作观测。

事件证据的 `source` 可以相对事件 JSON 定位；任务拟合和接触准备共用逐帧 SHA256、已声明的 `source_sequence` / 视频哈希检查，相关源帧进入冻结依赖。公开数据例子见 [EgoHumanoid 主线](../examples/public-loco/egohumanoid/README.md) 和 [HOT3D 主线](../examples/public-loco/hot3d/README.md)。

独立播放包保留 `full-hand.npz` 时，可声明 `hand_evidence: "cached_full_hand"`，使用其中的相机坐标关节预测和已绑定的 RGB。此时 `contact_prior: "nearest_surface"` 明确使用几何接触先验，不冒充已删除的网络接触概率；图像关节约束仍是模型预测。场景已包含相机与几何时无需原照片推理目录。

默认从 `initialization: "task"` 的任务参考修复接触。已有有效接触轨迹时，场景重建使用 `reference: "bundle"` 保留它；`reference: "source"` 会排除任务／接触修复，只用于明确要求回到原始估计的对照。

G1 retarget 保持的是修复后参考的抓握中心 XYZ，不应因此锁死接触修复前的网络预测。`initialization: "source"` 与 `preserve_grasp_center: true` 仍可用于显式的固定输入轨迹实验，但不是默认流程，也不能替代旧接触基线的回归检查。每段可声明 `optimization_interval_s`，仅修复有手／物体支持的区间，区间外播放原参考。相机保持不变，输出仍是运动学参考。

拟合共同优化 MANO 根部/手指和物体位姿，保留原始观测。使用分区接触、穿透惩罚、图像误差及时间平滑。`contact/objective.py` 借鉴 CPF 区域约束和 HOMan 联合目标；`contact/geometry.py` 中的 `capsule_contact` 是解析胶囊接触适配器。没有运行这些项目的完整预测或训练系统。

图像、事件和几何采样使用源视频时间；加速度和物体坐标内的接触滑移使用 `playback_time_s`，与独立验收一致。任务重定时后不再用源时间计算这些物理量，拟合报告记录时间基准；旧冻结参考不会自动重新优化。

每段独立 CPU worker 和时间/迭代预算；GPU 使用单 worker。输出为 `hand-object-trajectory.npz`，包含同一时间轴上的手关节、mesh、腕部和物体姿态。每段日志和拟合报告独立保存。

默认目标为主交互物体 `object`。`videos[].contact_target` 可选择场景已有的运动实例，例如 `door`。命名目标使用 `initialization: source`、`max_object_shift_m: 0`，不启用 `joint_fit` 或沿用其他目标的 task 参考；手部可修复，目标运动固定。接触输出绑定实例名及原运动，铰链帧间按角度插值。原主物体与其他运动实例仍是障碍，选中的目标不会重复进入障碍集合。缺省设置继续使用原主物体流程。

准备阶段的 `input-check.json` 同时执行实际事件调度检查。仅有 `contact_certain_interval_s` 而缺少触碰／释放括号（或明确的末尾持续接触）会在加载 MANO 与原生仿真前失败；不会自动伪造事件。

回放与 G1 导出共用 `motion/reference.py` 选择参考。新 task/contact 产物的 `scene.json` 描述中保存上游绑定：运动和相机数组、源参考、手部证据、手别、抓握中心定义及坐标／单位／时间约定。修改静态纹理不改变运动绑定；更换相机、运动或上游轨迹必须重建相关派生结果。声明了但缺失的接触文件会报错，不能静默退回任务轨迹。旧包保持兼容，并明确记录缺少新绑定的范围。

同一冻结运行重试时，逐段校验请求、输入、源码和输出哈希后复用完整拟合；未完成片段重新计算。

## 从新素材运行完整主线

[examples/contact-pipeline/plan.json](../examples/contact-pipeline/plan.json) 包含 background → three_point → assembly → full_hand → rigid_motion → task_trajectory → surface_contact → demo → G1 参考的完整请求集。示例不依赖维护者的旧 demo；需要自己的照片、三段独立视频、模型和安装好的运行时。

先按 [安装说明](installation.md) 准备环境。七个阶段共用 `runtimes.json`，环境路径只需在这一处修改；旧的内联 `runtimes` 字典仍支持。填写各请求中的数据与模型路径、背景时间段、任务物体／支撑几何和摆放，给 `assembly.json` 加入自己检查过的实例掩码。示例中的圆柱、桌面尺寸和事件帧号仅演示格式，不能用作自己场景的测量或标注。路径相对所属 JSON 文件；换目录时需相应调整。

```bash
python -m ego_sim bootstrap examples/contact-pipeline/bootstrap.json --check
python -m ego_sim bootstrap examples/contact-pipeline/bootstrap.json runs/example-contact/bootstrap
python -m ego_sim workflow status --run runs/example-contact/bootstrap/workflow
python -m ego_sim workflow diagnose --run runs/example-contact/bootstrap/workflow
python -m ego_sim workflow next --run runs/example-contact/bootstrap/workflow
python -m ego_sim plan run examples/contact-pipeline/plan.json --until object
```

`--check` 在创建运行前汇总素材划分、文件和运行时导入／CUDA 错误，不加载模型。正式背景验收需要两条拟合录制和一条独立验证录制；只有一条公开视频时，bootstrap 与计划使用 `mode: "candidate"` 继续构建，但不能宣称完成独立验收。来自同一录制的裁片应填写相同的 `source_sequence`，不能跨 fit/validation。模型推理可在 `videos` 中指定 `interval_s: [start, end]`，保留原视频时间和帧号，不将子片段重新计时；范围变化会使运动缓存失效。

`--until object` 为检查源事件保留明确接入点。完成前面的可执行阶段后，用已生成的 hands 请求取出同一批视频的联系表；检查源帧后填写 `event-annotations.example.json` 的副本，不能编造哈希或未出现的释放事件。

```bash
python -m ego_sim.contact.events prepare runs/example-contact/hands/request.json runs/example-contact/events
python -m ego_sim.contact.events compile_events data/example-contact/event-annotations.json runs/example-contact/events data/example-contact/events.json
python -m ego_sim plan run examples/contact-pipeline/plan.json
python -m ego_sim demo status runs/example-contact/demo
python -m ego_sim retarget status runs/example-contact/g1-references/pick-place-a
```

下游请求的上游路径留为 `null`，由计划从当前已完成且通过依赖检查的产物填入；无需手填 `operations/.../000`。`kind: operation` 绑定推理、配准和物体观察输出，`kind: scene` 绑定场景。只有一个上游时自动检查 `baseline_scene`；多个上游需明确绑定。显式填入错误路径会被拒绝，已冻结请求不会被自动改写。

示例不再重复填写照片参考。三点恢复从上游场景的 `background.photo_reference` 继承；后面的手部、刚体和接触阶段使用已有场景。显式照片路径若与场景坐标来源冲突，初始化前报错，不能只因两个目录都存在且哈希完整就把它们接在一起。

逐视频路径可以直接省略。计划用 `request_field: "videos.*.hand_geometry"`、`path: "data/{episode}/geometry"` 按每个视频的 `id` 绑定 `motion.infer` 的已完成输出，不依赖列表顺序或重试编号。`hand_decoded`、`hand_registration` 和 `object_observations` 使用同一方式。此绑定同时检查产物存在、上游片段 ID、视频内容及 fit/validation 划分；两侧均声明的 `source_sequence` 也必须一致。旧的 `videos.0.*` 显式绑定继续支持。

`delivery.g1.output` 声明独立的参考目录，计划从已核验 demo 导出全部片段到其同名子目录，默认关闭 head。不再手填片段场景路径或另写 G1 请求。根计划检查已有参考的来源、设置、上游哈希与逐片段完整性；缺失或不匹配不会显示为交付完成。它只导出参考，不自动执行机器人接触或动力学验收。

`endpoint: contact` 要求最终阶段及交付来源都是接触阶段，并检查全部片段具有可解析的接触／任务参考。候选模式可以先完成视频，但仍需检查原生图像并通过已有 review/fork 协议处理失败；示例不会自动接受结果。`tests/test_reference_flow.py` 用新生成的观测数据测试任务拟合、接触输出接口、背景／资产组装、回放及 G1 导出；其中接触优化返回受控结果，不声称测试了神经推理或真实接触精度。

## 独立验收

视觉扫描网格可以开放，碰撞 SDF 必须闭合。开放视觉网格仍参与轮廓和无符号接触间隙检查；其有符号穿透指标为 `null`，`visual_signed_distance_available: false`，不会因缺少可用穿透度量而通过整体验收。不能把开放网格的无符号距离当成“零穿透”，也不自动补洞或用凸包替换杯把。

原生 mjlab 视觉/碰撞网格、手表面与物体距离、场景穿透、接触滑移、速度和留出图像均重新计算。拟合的可微轮廓代理不能代替独立三角形栅格化验收；代码测试也不能代替看源图与原生对照。

省略 `surface_contact.collision_geom_prefixes` 时，准备阶段收集启用的场景碰撞体，排除选定接触目标和手部跟踪器；目标另走接触 SDF。显式前缀只筛选静态障碍，`[]` 仍保留其他运动物体。移动障碍保存局部凸面与源轨迹；铰链同时保存轴、枢轴和角度，拟合、独立检查与原生播放共用角度插值，避免帧间直线平移造成漏检。旧几何文件缺少铰链信息时保留原采样语义，需重新准备才能使用此修复。原生无限平面按半空间处理。

外层 agent 用 `workflow status/diagnose/next` 取证，检查精确图像后提交绑定 SHA256 的 review。一次调查最多三套科学配置，失败不得降低门槛掩盖。参考播放不执行机器人 retarget，也不认证抓握动力学。

## 发布与训练范围

公开源码不附带私人 demo、MANO 资产或推理权重。自己的结果可通过 `preview` 制作原生视频并导出独立包；接触候选的失败指标仍需保留。训练端可以按用途选择参考片段和支持掩码，但需要另行实现控制动作、奖励与重置，不能将强制物体位姿的参考回放视为动态抓取成功。

## 接触参考的几何约定

任务点保留物体坐标内的抓握偏移；接触期跟随物体旋转，不能吸附到物体中心。杯把等局部抓握通过请求的 `contact_region_bounds_local` 选择闭合碰撞部件，其余表面继续参与碰撞检查。重叠部件先用 Manifold 求实体并集再计算 SDF，避免内部假表面与奇偶射线产生空腔。此运行时需要 geometry extra 中的 `manifold3d`。

接触准备保留并集的顶点/面索引和原凸部件边界，不把并集展开后重新合并同位置顶点；相邻部件可能在同一位置具有不同拓扑。旧的三角形格式仍可读取。HOT3D 的 60 部件杯子已通过原生加载、SDF 导出及回读检查；这项接口检查不认证碰撞近似与真实表面完全一致。

接触锚点沿观测到的拇指／手指方向与原网格求交；远点最近邻会把矩形杯把的锚点吸到棱边，不能作为等价替代。径向对向损失只提供平滑先验，是否接触到相对表面仍由独立的原生法线检查判断。验收同时报告通过的接触帧比例；不降低 p10 门槛，也不把径向方向或训练损失当作接触认证。

支撑规划以场景重力定义上方向，不假设世界 Z 轴竖直。杯底需放在支撑面内，杯把允许悬出杯垫；完整碰撞几何仍需验证。`upright_carry` 是源图审查后显式声明的运动先验，修复路径另存，原观测保持不变。

短片段可明确记录 `contact_at_clip_end` 并保留未观察到的 `release: null`，不会补造释放事件。接触参考和自由抓握动力学仍需分别验收。

局部修复窗口可以从已抓住物体之后开始。事件括号按完整 `source_interval_s` 校验，查询窗口仍须位于源时间范围内；不要求把较早发生的接触事件改写到修复窗口中。保留抓握中心时，采样保留精确源时刻并在相邻源帧间补点，不四舍五入时间戳；否则末帧可能越过接触结束时间并错误关闭修复。

`cached_full_hand` 的原生复核直接读取基线 capture 图像并复用像素变换。未启用物体轮廓联合拟合时，不要求为了看手部结果另填 `object_observations`。每段输入记录 `hand_evidence_kind`，区分网络预测与数据集标注；两者都不能自动当作真实接触标签。
