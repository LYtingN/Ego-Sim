"""Build a local review page from deterministic audit results and agent findings."""
import argparse
from html import escape
from pathlib import Path

from .scene_diagnostics import read_json, sha256, write_json


def esc(value):
    return escape(str(value), quote=True)


def table(headers, rows):
    head = ''.join(f'<th>{esc(x)}</th>' for x in headers)
    body = ''.join('<tr>' + ''.join(f'<td>{esc(x)}</td>' for x in row) + '</tr>' for row in rows)
    return f'<div class="table"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def report(output):
    audit = read_json(output / 'audit.json')
    probe = read_json(output / 'visibility-probe.json')
    review = read_json(output / 'review.json')
    changed = [p for p, h in audit['baseline_sha256'].items() if sha256(p) != h]
    verification = dict(files_checked=len(audit['baseline_sha256']), changed=changed, passed=not changed,
                        scope='Baseline assets, scene configs, trajectories and episode reports; not every source photo/video',
                        audit_sha256=sha256(output / 'audit.json'), probe_sha256=sha256(output / 'visibility-probe.json'),
                        review_sha256=sha256(output / 'review.json'), report_source_sha256=sha256(__file__))
    write_json(output / 'preservation.json', verification)
    if changed:
        raise ValueError(f'Baseline files changed: {changed}')
    html = ['<!doctype html><html lang="zh-CN"><meta charset="utf-8">',
            '<meta name="viewport" content="width=device-width, initial-scale=1">',
            '<title>场景诊断与执行决策</title>',
            '<style>body{font:16px/1.65 system-ui,sans-serif;max-width:1250px;margin:32px auto;padding:0 22px;color:#172b3a;background:#f6f8fa}h1,h2{line-height:1.3}section{background:white;border:1px solid #dde4ea;border-radius:12px;padding:22px;margin:20px 0}table{border-collapse:collapse;width:100%}td,th{padding:12px;border-bottom:1px solid #dde4ea;text-align:left;vertical-align:top}th{background:#edf3f7}.table{overflow:auto}img{max-width:100%;height:auto}code,pre{background:#edf1f5;padding:4px;white-space:pre-wrap;overflow-wrap:anywhere}a{color:#076f90}.tag{background:#fce5d3;padding:4px 10px;border-radius:5px}li{margin:8px 0}summary{cursor:pointer;font-weight:600}</style>',
            '<h1>当前场景：诊断 → 对照试验 → 决策</h1>',
            f'<p>{esc(review["conclusion"])}</p>',
            f'<p class="tag">交互式 Codex 审查 + 确定性检查；原场景 {verification["files_checked"]} 个输入/报告哈希未变；候选地板显示修改未合入。</p>',
            '<section><h2>已实际执行</h2><ol>' + ''.join(f'<li>{esc(x)}</li>' for x in review['executed']) + '</ol>',
            '<p>本轮完成诊断闭环；尚未集成无人值守 VLM 服务，未运行新的全流程抓握优化。</p></section>',
            '<section><h2>问题、证据与后续工具</h2>',
            table(['问题 / 优先级', '证据与确定程度', '需要的改进', '验收'],
                  [[f'{f["id"]} · {f["priority"]}\n{f["problem"]}', f'{f["confidence"]}\n{f["evidence"]}',
                    f['next_action'], f['acceptance']] for f in review['findings']]), '</section>',
            '<section><h2>候选修改为何未采用</h2>',
            f'<p>{esc(review["probe_decision"]["reason"])}</p>',
            '<p>使用原生 MuJoCo 几何分割统计没有表面命中的像素，不把黑色椅背、阴影当成空洞。新视角的场景边界也会计入，所以这些数值不能直接称为“真实空洞率”。两组渲染都隐藏手部，物体跟随参考轨迹，不执行动力学。</p>']
    for ep in probe['episodes']:
        html += [f'<h3>{esc(ep["id"])}</h3>',
                 table(['视图', '原无表面像素', '显示地板后', '新增覆盖', '地板遮挡原有表面的像素'],
                       [[r['view'], r['baseline_no_surface_pixels'], r['probe_no_surface_pixels'],
                         r['gained_surface_pixels'], r['revealed_object_visible_pixels'] - r['gained_pixels_on_revealed_objects']]
                        for r in ep['samples']]),
                 f'<a href="{esc(ep["sheet"])}"><img src="{esc(ep["sheet"])}" alt="原始图像、基线、候选、覆盖变化对照"></a>']
    html += ['</section><section><h2>当前需要什么</h2><ul>',
             *[f'<li>{esc(x)}</li>' for x in review['needs']], '</ul></section>',
             '<section><h2>执行顺序与停止条件</h2>',
             table(['顺序', '交付内容', '进入下一阶段前的条件'],
                   [[s['stage'], s['deliverable'], s['gate']] for s in review['execution_plan']]),
             f'<p>{esc(review["agent_policy"])}</p></section>',
             '<section><h2>轨迹与验收范围</h2>',
             table(['片段', '采样 / 帧数', '最终状态计数', '旧统计一致', '静置支撑 / 完整抓握'],
                   [[e['id'], f'{e["trajectory"]["sample_rate_hz"]:.3f} Hz / {e["trajectory"]["frames"]}',
                     e['trajectory']['exported_state_counts'], e['trajectory']['declared_counts_match_export'],
                     f'{e.get("support_check", {}).get("pass")} / 未验证'] for e in audit['episodes']]),
             '<p>已有落点轮廓 IoU：' + '、'.join(f'{x["episode"]}: {x["held_out_object_iou"]:.3f}' for x in (audit.get('landing_review') or {}).get('comparisons', [])) + '。这是与预测掩码的一致性，不是实测三维精度，也不覆盖整段搬运。</p></section>',
             '<section><h2>如何复用</h2><p>对象清单和本次审查结论在配置/产物中，诊断代码不写死桌椅、垃圾桶或片段编号。跨场景泛化尚需更多数据验证。</p>',
             '<pre>' + esc('\n'.join(review['commands'])) + '</pre>',
             '<p><a href="audit.json">audit.json</a> · <a href="visibility-probe.json">visibility-probe.json</a> · <a href="review.json">review.json</a> · <a href="preservation.json">preservation.json</a></p></section>',
             '<section><h2>参考工作与适用边界</h2><ul>',
             *[f'<li><a href="{esc(s["url"])}">{esc(s["title"])}</a>：{esc(s["relevance"])}</li>' for s in review['sources']],
             '</ul><p>这些是可借鉴的研究/工程模式；不能由这些案例推出已经行业普及，也没有在本项目安装并运行其完整系统。</p></section></html>']
    (output / 'review.html').write_text('\n'.join(html))
    print(output / 'review.html')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('output', type=Path)
    report(p.parse_args().output)
