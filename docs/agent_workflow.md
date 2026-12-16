# Agent 操作协议

外层 Agent 选择方法，CLI 负责执行、记录和核验。开始前声明输入、可用证据、输出、预算与评分协议。只查看获准的拟合图像，记录缺失视角。同一录制的裁片共用 `source_sequence`，不能跨组证明泛化。

## 自主编写场景

在独立目录实现 `author(world, root, out)`，写出场景和依赖，分别返回 `observations` 与 `priors`。记录输入哈希、版本、尺度假设及各组件来源。仅用 RGB 的构建不得读入参考资产、标定和深度。评分单独执行。

```bash
python -m ego_sim world build my_scene.program inputs/my-room runs/my-world
python -m ego_sim world verify runs/my-world
```

替换示例模块与路径。仅运行可信代码，模块继承当前进程权限。构建检查拟合清单和 MJCF 加载，校验哈希只能确认产物完整性。

## 工作循环

受管流程从[场景请求](guide.md#用自己的场景运行)或[接触计划](contact_workflow.md)开始。对已有运行先检查状态、诊断、建议动作和日志。

```bash
run=runs/my-room-bootstrap/workflow
python -m ego_sim workflow catalog
for op in status diagnose next; do
  python -m ego_sim workflow "$op" --run "$run"
done
# 仅在 next 指向该操作时执行
python -m ego_sim workflow step --run "$run" --operation views.prepare
```

- `workflow run --max-steps N` 推进单个流程。`plan run` 按计划推进跨阶段依赖。`workflow serve` 通过标准输入输出逐行处理 JSON 请求。
- 失败先读日志、核对输入，再显式重试。遵守活动锁。每次修复调查最多三套配置，记录负结果和缺失证据。
- 原始文件、快照、基线及已审阅证据保持只读。改变配置时创建新运行，只有依赖哈希匹配才能复用产物。

```bash
python -m ego_sim workflow fork --from-run runs/my-room-contact \
  --request configs/my-contact-v2.local.json --run runs/my-room-contact-v2
```

## 审阅

核对原生对照图与指标，检查留出帧轮廓、缺失位姿、穿透和滑移。按[反馈模板](../examples/review.json)填写实际观察、图像和指标 SHA256。只接受通过自动检查且证据充分的组件，否则拒绝并记录原因。

```bash
python -m ego_sim workflow review --run runs/my-room-contact \
  --feedback inputs/my-room/review.json
```

## 新旧结果比较

先按[比较模板](../configs/comparison.example.json)固定基线、输入及评分规则。若基线已有接触修复，比较时保留该修复。

```bash
python -m ego_sim plan compare comparison.json --output comparison-report.json
```

`min` 和 `max` 指定优化方向，`equal` 要求相同，`observe` 仅报告变化。输入、采样、阈值、划分、验证代码或依赖快照不一致时，保留 `incomparable` 结论。禁止降低门槛或用反复调试的帧声明独立验证。

[导出与清理](guide.md#回放与导出)前分别记录回放完整性、几何验收和自由动力学结果。抓取测试中不得强制写入物体位姿。
