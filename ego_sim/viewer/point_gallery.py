"""Self-contained navigation for local replay media. No server or external resources."""

from html import escape


def gallery(root, rows):
    items = []
    for row in rows:
        path = escape(row["path"], quote=True)
        fingers = row["points"]
        counts = " · ".join(
            f"{side} {fingers[key]['valid']}/{row['samples']}" for side, key in [("左", "left"), ("右", "right")]
        )
        items.append(f"""<button data-path="{path}" data-movie="{int(bool(row["video_frames"]))}">
        <strong>{escape(row["label"])}</strong>
        <small>{row["captures"]} 张采样图　·　可见几何覆盖 {row["coverage"]:.1%}</small>
        <small>{counts}</small></button>""")
    (root / "index.html").write_text(PAGE.replace("<!-- rows -->", "".join(items)), encoding="utf-8")


PAGE = """<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Ego-Sim · 三点轨迹</title>
<style>
*{box-sizing:border-box}body{background:#0c1723;color:#f4f7fa;font:15px/1.6 system-ui;margin:3vw}
header,footer{display:flex;align-items:center;gap:1em;flex-wrap:wrap}header{margin-bottom:1.4em}
header b{font-size:22px}small,p{color:#aac0d1;display:block}p{max-width:74em}main{display:grid;
grid-template-columns:minmax(0,1fr) 305px;gap:22px}video,img{width:100%;aspect-ratio:16/9;background:#07111a}
button{cursor:pointer;color:white;background:#152535;text-align:left;border:1px solid #264153;
border-radius:9px;width:100%;padding:12px 14px;margin-bottom:7px;font:inherit}
button[aria-current=true],button:hover{border-color:#73daca;background:#153b40}
aside{max-height:76vh;overflow:auto;padding-right:8px}a,header span{color:#73daca}h2{font-size:17px;margin:0}
@media(max-width:950px){main{grid-template-columns:1fr}aside{max-height:none}}
</style>
<header><span>EGO–SIM</span><b>三点轨迹与相机回放</b>本地预览 · 含原始画面，请勿公开</header>
<main><section><video controls playsinline preload="metadata"></video><img hidden alt="四个时间点的对照">
<footer><h2></h2><a>对照图</a><a>轨迹 CSV</a><a>逐帧指标</a><a>汇总</a></footer>
<p>黄色为相机中心，青色和玫红色分别为左右掌心。轨迹叠加在遮挡物上方，灰色表示缺失。
左右计数包含插值和接触拟合，来源见 CSV。左侧实拍和仿真按采集时刻配对，右侧按轨迹时间播放。</p>
<p>覆盖表示画面中射线命中可见几何的比例，包含先验补面。回放未验证尺寸、真实抓取或机器人策略。</p>
</section><aside><!-- rows --></aside></main>
<script>
const video=document.querySelector('video'), img=document.querySelector('img');
const buttons=document.querySelectorAll('button');
buttons.forEach(b=>b.onclick=()=>{
 buttons.forEach(el=>el.setAttribute('aria-current',el===b));
 const base=b.dataset.path+'/';
 video.pause(); video.hidden=b.dataset.movie==='0'; img.hidden=!video.hidden;
 if(video.hidden) img.src=base+'preview.jpg'; else {
   video.poster=base+'preview.jpg';video.src=base+'replay.mp4';
 }
 document.querySelector('h2').textContent=b.querySelector('strong').textContent;
 document.querySelectorAll('a').forEach((a,i)=>a.href=base+['preview.jpg','points.csv','frames.json','metrics.json'][i]);
});
buttons[0].click();
</script></html>"""
