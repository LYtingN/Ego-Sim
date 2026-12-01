"""Native object silhouettes and before/after RGB checks on withheld videos."""
import argparse
from dataclasses import replace
from pathlib import Path
import cv2
import numpy as np
from PIL import Image,ImageDraw
from .fusion_review import make_evaluation
from .photo_pipeline import write_json
from .scene_diagnostics import read_json,sha256
from .scene_diagnostics import read_npz


def render(folder, object_name):
    from mjlab.viewer.offscreen_renderer import OffscreenRenderer
    from .render_camera import update_camera
    from .simulate import RigidEpisode
    demo=RigidEpisode(folder);renderer=None;rgb=[];masks=[];missing=[]
    try:
        model=demo.sim.mj_model
        ids=[g for g in range(model.ngeom) if (model.body(int(model.geom_bodyid[g])).name or '').startswith(object_name+'/')]
        cfg=replace(demo.env.cfg.viewer,width=384,height=216,geom_group=(1,0,1,0,0,1),site_group=(0,)*6)
        renderer=OffscreenRenderer(model,cfg,demo.scene);renderer._model.vis.quality.offsamples=0;renderer.initialize()
        for i in range(len(demo.episode['t'])):
            demo.set_tracking(i,reference=True);demo.sim.forward();update_camera(renderer,demo.episode,i)
            renderer.update(demo.sim.data,camera='head/ego');pixels=renderer.render().copy()
            renderer._renderer.enable_segmentation_rendering();labels=renderer.render().copy()
            renderer._renderer.disable_segmentation_rendering()
            rgb.append(pixels);masks.append(np.isin(labels[...,0],ids));missing.append(labels[...,0]<0)
            Image.fromarray(pixels).save(folder/f'{i:04d}.jpg',quality=94)
    finally:
        if renderer is not None:renderer.close()
        demo.env.close()
    return np.array(rgb),np.array(masks),np.array(missing)


def review(request, candidate, output):
    cfg=read_json(request);ref=cfg['object_refinement'];flow=Path(ref['evidence_run']);op=flow/'operations'
    output.mkdir(parents=True,exist_ok=False)
    ids=make_evaluation(request,op/'views.prepare/000',op/'masks.segment/000',op/'camera.register/000',candidate,output/'before','baseline')
    candidate_request=output/'candidate-request.json';write_json(candidate_request,dict(cfg,baseline_scene=str((candidate/'scene').resolve())))
    make_evaluation(candidate_request,op/'views.prepare/000',op/'masks.segment/000',op/'camera.register/000',candidate,output/'after','baseline')
    before,_,miss_before=render(output/'before',ref['asset_id']);after,predicted,miss_after=render(output/'after',ref['asset_id'])
    raw=read_npz(op/'masks.segment/000/instance_masks.npz');det=read_json(op/'masks.segment/000/detections.json')
    labels={x['id']:x['label'] for v in det['views'] for x in v['instances']}
    indices=[j for j,name in enumerate(raw['ids']) if labels[str(name)]==ref['label']]
    samples=read_json(op/'views.prepare/000/sampling.json')['rows'];rows=[]
    selected=[j for j,i in enumerate(ids) if samples[i]['split']=='validation'];sheet=Image.new('RGB',(384*3,240*len(selected)),'#18222b');n=0
    for j,i in enumerate(ids):
        sample=samples[i];mask=cv2.resize(raw['masks'][i,indices].any(0).astype('uint8'),(384,216),interpolation=cv2.INTER_NEAREST).astype(bool)
        rgb=np.array(Image.open(op/'views.prepare/000'/sample['image']).resize((384,216)))
        a=np.abs(rgb.astype(float)-before[j]).mean(2);b=np.abs(rgb.astype(float)-after[j]).mean(2)
        vicinity=cv2.dilate(mask.astype('uint8'),np.ones((9,9),'uint8')).astype(bool)
        row=dict(sample=int(i),episode=sample['episode'],split=sample['split'],
            object_iou=float((predicted[j]&mask).sum()/max((predicted[j]|mask).sum(),1)),
            object_rgb_mae_before=float(a[mask].mean()),object_rgb_mae_after=float(b[mask].mean()),
            lost_coverage_outside_object=int((~miss_before[j]&miss_after[j]&~vicinity).sum()),
            outside_object_rgb_change=float(np.abs(after[j].astype(float)-before[j]).mean(2)[~vicinity].mean()))
        rows.append(row)
        if j in selected:
            for k,pixels in enumerate([rgb,before[j],after[j]]):sheet.paste(Image.fromarray(pixels),(k*384,n*240))
            ImageDraw.Draw(sheet).text((5,n*240+219),f'{sample["episode"]} | source / fragmented baseline / independent container',fill='white');n+=1
    sheet.save(output/'comparison.jpg',quality=94)
    held=[r for r in rows if r['split']=='validation']
    passed=bool(len(held)==len([s for s in samples if s['split']=='validation']) and all(
        r['object_iou']>=ref.get('minimum_validation_iou',.80) and r['object_rgb_mae_after']<r['object_rgb_mae_before']
        and r['lost_coverage_outside_object']==0 and r['outside_object_rgb_change']<2. for r in held))
    report=dict(schema='ego_sim.container_review.v1',rows=rows,automatic_gates_passed=passed,visual_review_required=True,
        candidate=str(candidate.resolve()),scene=str((candidate/'scene').resolve()),fit_sha256=sha256(candidate/'fit.json'),
        scope='visible container shape and appearance; hidden structure and fixed lid are priors',dynamics_validated=False)
    write_json(output/'review.json',report);print({'automatic_gates_passed':passed,'validation':held},flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ['request','candidate','output']:p.add_argument(key,type=Path)
    review(**vars(p.parse_args()))
