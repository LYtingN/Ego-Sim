"""Create a local review page from actual procedural-scene build artifacts."""
import argparse
import html
import json
from pathlib import Path
import numpy as np


def write(root):
    build = json.loads((root/'build.json').read_text()); p = json.loads((root/'parameters.json').read_text())
    fit = json.loads((Path(p['photo_evidence']).parent/'fit.json').read_text())
    body = ['<!doctype html><meta charset="utf-8"><title>参数化场景检查</title>',
            '<style>body{max-width:1100px;margin:32px auto;background:#151719;color:#eee;font:16px/1.7 sans-serif}a{color:#8fcaff}img,video{max-width:100%}table{border-collapse:collapse}td,th{padding:8px 18px;border:1px solid #555}.note{padding:18px;background:#3a2b1e}</style>',
            '<h1>参数化桌椅 / 食品罐 / mjlab</h1>']
    placement=('目标落点已通过固定桌边约束和预留罐子帧的图像复核；绝对尺度仍未经实测。'
               if build.get('target_placement_image_validated') else '视频中的精确世界位置仍未验收。')
    support='两个视频的初始和放下位置已通过原生静置接触检查。' if build.get('native_reference_support_tests_passed') else ''
    body += ['<p class="note">'+('Blender 已执行，版本 '+html.escape(build['blender_version']) if build['blender_executed'] else
        '当前是 CPU 参数化预览，不是 Blender 执行结果。Blender 生成脚本已准备，但本机缺少运行环境，尚无 .blend。')+
        '<br>'+placement+support+'动态抓握仍未验收。下方视频是参考轨迹回放，不是物理抓握成功证明。</p>']
    links=[(name,label) for name,label in [('parameters.json','可编辑参数'),('blueprint.json','Blender 部件蓝图'),
        ('build.json','构建与来源记录'),('rigid-asset-validation.json','原生刚体检查'),('landing-review.json','落点与接触复核')]
        if (root/name).exists()]
    body += ['<p>'+' · '.join(f'<a href="{name}">{label}</a>' for name,label in links)+'</p>']
    if (root/'landing-comparison.jpg').exists():
        body += ['<h2>放下位置修正</h2><p>左：视频；中：旧版本；右：修正后的原生 mjlab。图像对齐不等于真实米制精度。</p><img src="landing-comparison.jpg">']
    body += [
             '<h2>固定照片相机的桌面拟合</h2><p>以下 IoU 使用参与拟合的照片遮罩，不是独立测试集或真实几何精度。</p>',
             '<table><tr><th>资产</th><th>初始 IoU</th><th>拟合后 IoU</th></tr>']
    for row in fit['tables']:
        before = np.mean([r['iou'] for r in row['before']]); after = np.mean([r['iou'] for r in row['after']])
        body.append(f'<tr><td>{html.escape(row["asset"])}</td><td>{before:.1%}</td><td>{after:.1%}</td></tr>')
    body += ['</table>']
    photo = root/'photos/mjlab/comparison-frames.jpg'
    if photo.exists(): body += ['<p>左：输入照片；右：原生 mjlab 渲染。</p><img src="photos/mjlab/comparison-frames.jpg">']
    for ep in p['episodes']:
        name = ep['id']; folder = root/name/'mjlab'; prefix = html.escape(name, quote=True)+'/mjlab/'
        body += [f'<h2>{html.escape(name)}</h2><p><a href="{prefix}scene.json">mjlab 场景</a> · <a href="{prefix}episode.npz">相机 / 手 / 罐子参考轨迹</a></p>']
        for filename in ('scene-orbit.mp4', 'comparison.mp4'):
            if (folder/filename).exists(): body.append(f'<video controls preload="metadata" src="{prefix+filename}"></video>')
    body += ['<h2>独立资产</h2><ul>']
    for a in p['assets']:
        body.append(f'<li><a href="assets/{html.escape(a["id"], quote=True)}.glb">{html.escape(a["id"])} GLB</a> — {html.escape(a["kind"])}</li>')
    body += ['</ul><p>桌腿、遮挡结构、质量和摩擦是显式先验；绝对尺度未经实测。原始照片结果保留。背景为移除旧家具后的观测网格，未见区域仍可能有孔洞。</p>']
    (root/'review.html').write_text('\n'.join(body))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('run', type=Path); write(p.parse_args().run)
