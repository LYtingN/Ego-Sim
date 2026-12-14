# 双桌搬运采集与入库

拍摄前打印[一页清单](capture_checklist.html)，用 A4 纵向、100% 比例。保留原图、原视频、两路时间戳和标定文件。每段单独启停，两路使用相同编号。先单独试拍，核对同步、运动模糊和取景。

## 现场记录

1. 每张桌固定一枚不同 ID 的 AprilTag，平放、可见。用卡尺量黑色方块外沿边长，排除白边。桌长、宽和地面到桌面的高度、罐高与外径用 mm，实际搬运时的重量用 g。保留带编号、量具和读数的照片或测量记录。不要沿用模型尺寸。
2. 固定焦距、分辨率和帧率，尽量关闭防抖，无法关闭时记录。按正式设置给每台相机拍一段棋盘格或 AprilTag 板，覆盖中心、边缘与倾斜角度，保留原图及相机参数。
3. 单独绕拍罐子一整圈，至少 20 张不同原图，含顶面。逐图量罐子可见外框宽度，至少 300 原始像素，不能放大凑数。
4. 优先保存与 RGB 同步、逐像素对齐的传感器深度，附深度单位、时间戳及标定。没有深度时用固定三脚架侧机，视线大致垂直于行进方向，全程覆盖两桌、罐子和标签。两机每段开头都拍到同一次击掌，标定后保持侧机位置。
5. 每段伸手前停约一秒看罐子，拿起搬运期间尽量保持入镜。放稳、手完全离开后再看约一秒。拍摄时记录是否做到。
6. 拟合至少 12 次独立录制，另录至少 4 次验证。拍摄前分配 ID，将两路验证素材单独封存。验证入库至最终评分前只读字节核对 SHA256，不解码、不生成缩略图、不打开播放器。两路都不能进入照片选择、普通 inventory、拟合或调试。不能把同次录制的裁片跨组使用。

## 声明与检查

使用现有场景请求的 `videos`、`camera_audit.capture_declaration` 和 `limits` 字段。示意仅列一条视频和一张桌，空哈希需替换。所有路径相对请求文件。用 `sha256sum 文件名` 在采集端计算，拷贝后再核对。多项读数可以共用一份有编号的原始记录。每段辅助流若含多文件，先将该段数据、时间戳和标定封装到独立归档后绑定。

```json
{
  "limits": {"metric_scale_measured": false},
  "camera_audit": {"capture_declaration": {
    "sealed_validation": true, "fixed_focal_length": true, "stabilization": "off",
    "calibration": {"source": "board.mp4", "sha256": ""},
    "supports": [{"length_mm": null, "width_mm": null, "height_mm": null,
      "source": "table-A.jpg", "sha256": "",
      "tag": {"id": 1, "flat": true, "black_edge_mm": null, "source": "tag-A.jpg", "sha256": ""}}],
    "object": {"height_mm": null, "diameter_mm": null, "mass_g": null,
      "source": "object-measurements.pdf", "sha256": ""},
    "full_orbit": true,
    "closeups": [{"source": "photo-01.jpg", "sha256": "", "object_width_px": null, "top": true}],
    "auxiliary": "depth", "sensor_depth": true, "synchronized": true,
    "rgb_aligned": true, "depth_unit_m": null
  }},
  "videos": [{"id": "F01", "source_sequence": "take-01", "split": "fit",
    "path": "fit/F01.mp4", "sha256": "",
    "auxiliary": {"source": "fit/F01-depth.tar", "sha256": ""},
    "pause_before": true, "pause_after_release": true, "visible_carry": true}]
}
```

验证行的 split 填 `validation`。侧视方案用 `auxiliary: "side"` 代替深度声明，填写 `tripod`、`transverse`、`covers_supports_object_tags` 三项布尔值，`side_calibration` 同 calibration 格式，每段辅助流改绑侧视文件并记录 `clap`。防抖无法关闭时填 `unavoidable`。布尔值和像素宽度由采集人如实登记，未知请留空。

安装 geometry、captures 依赖后运行以下命令。此模式不创建输出目录，不读媒体元数据或解码帧。

```bash
python -m ego_sim inventory --check-capture data/batch/request.json
```

退出码 1 表示有缺项，查看 missing 和逐项 checks。重复文件、跨组同源片段、缺失或不匹配的哈希都不能通过。核验仅确认文件和声明，无法自动判断读数、视角、同步或动作是否真实。实测尺度声明至少要求一条带证据的标签黑边和一项带证据的桌面或物体尺寸，重量不计。即使满足此条件也不会自动设置实测标志、执行尺度拟合或授予验收。

完整清单仅用于入库。另建仅含拟合段的场景请求，继续保留测量证据与封存声明。含封存验证段的请求会被工作流初始化拒绝。新旧数据分开，旧数据继续标为未实测。
