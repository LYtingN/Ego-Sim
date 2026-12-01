"""Follow a manipulated instance from a hand-supported seed across an episode.

Uses the existing observation contract and SAM2 video memory. Image-space IDs
from independent detections are not joined to establish physical identity.
"""

import argparse
from contextlib import nullcontext
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .photo_pipeline import write_json
from .scene_diagnostics import sha256
from .scene_diagnostics import read_npz
from .shared_world import snapshot
from .video_scene_assets import candidate_views


def track(folder, output, target_label, device='cpu'):
    import torch
    from sam2.build_sam import build_sam2_video_predictor

    folder,output=Path(folder).resolve(),Path(output).resolve()
    prompts=json.loads((folder/'detections.json').read_text())
    instances=read_npz(folder/'instance_masks.npz')
    sampling=json.loads((folder/'sampling.json').read_text())
    candidates,humans=candidate_views(instances['masks'],instances['ids'].tolist(),prompts,target_label)
    supported=[row for row in candidates if row['interaction_candidate'] and row['visible_pixels']>=100]
    if not supported:raise ValueError('No hand-supported target seed; no category-only fallback')
    chosen=max(supported,key=lambda row:row['visible_pixels'])
    output.mkdir(parents=True,exist_ok=False);images=output/'images';images.mkdir()
    for row in sampling['rows']:
        source=folder/row['image']
        if sha256(source)!=row['sha256']:raise ValueError('Sampled RGB changed')
        # SAM2 enumerates .jpg names; its PIL reader identifies the original
        # lossless PNG by file contents, so the link adds no JPEG compression.
        (images/f"{row['sample_index']:06d}.jpg").symlink_to(source)
    checkpoint=Path(__file__).resolve().parents[1]/'models/sam2/sam2.1_hiera_tiny.pt'
    report={'status':'processing','target_label':target_label,'chosen':chosen,'candidates':candidates,
            'source_observations':str(folder),'device':device,'model':'SAM2.1 tiny video predictor',
            'checkpoint_sha256':sha256(checkpoint),'source_sha256':{name:sha256(folder/name) for name in
            ('sampling.json','detections.json','instance_masks.npz')},'code_sha256':snapshot(output),
            'identity_source':'one seed propagated bidirectionally; still requires visual verification',
            'manual_pixel_annotations':False,'contact_confirmed':False}
    write_json(output/'tracking.json',report)
    torch.set_num_threads(4)
    try:
        predictor=build_sam2_video_predictor('configs/sam2.1/sam2.1_hiera_t.yaml',str(checkpoint),device=device)
        n,_,h,w=instances['masks'].shape;masks=np.zeros((n,h,w),bool)
        context=torch.autocast('cuda',dtype=torch.bfloat16) if device=='cuda' else nullcontext()
        with torch.inference_mode(),context:
            state=predictor.init_state(str(images),offload_video_to_cpu=True,offload_state_to_cpu=True)
            index=chosen['sample_index'];seed=instances['masks'][index,chosen['mask_index']]
            predictor.add_new_mask(state,frame_idx=index,obj_id=1,mask=seed)
            for reverse in (False,True):
                for i,ids,logits in predictor.propagate_in_video(state,start_frame_idx=index,reverse=reverse):
                    masks[i]=(logits[ids.index(1),0]>0).cpu().numpy()
                    print(f'SAM2 target {folder.name}: {i}/{n}',flush=True)
        human=instances['masks'][:,humans].any(1)
        np.savez_compressed(output/'masks.npz',masks=masks,visible=masks&~human,human=human,
                            t=[r['time_s'] for r in sampling['rows']],source_frame=[r['source_frame'] for r in sampling['rows']])
        picks=np.unique(np.linspace(0,n-1,min(n,12)).round().astype(int));sheet=Image.new('RGB',(1280,202*((len(picks)+3)//4)), '#161616')
        for cell,i in enumerate(picks):
            rgb=np.array(Image.open(folder/sampling['rows'][i]['image']).convert('RGB'))
            rgb[masks[i]]=(rgb[masks[i]]*.5+np.array([255,70,100])*.5).astype(np.uint8)
            x,y=(cell%4)*320,(cell//4)*202;sheet.paste(Image.fromarray(rgb).resize((320,180)),(x,y))
            ImageDraw.Draw(sheet).text((x+5,y+184),f"{sampling['rows'][i]['time_s']:.2f}s | target {int(masks[i].sum())} px",fill='white')
        sheet.save(output/'review.jpg')
        report.update(status='complete',frames=n,nonempty_frames=int(masks.any((1,2)).sum()),masks_sha256=sha256(output/'masks.npz'))
        for name,digest in report['source_sha256'].items():
            if sha256(folder/name)!=digest:raise ValueError('Target source evidence changed')
    except BaseException as error:
        report.update(status='failed',error=f'{type(error).__name__}: {error}');raise
    finally:write_json(output/'tracking.json',report)
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('observations',type=Path);p.add_argument('output',type=Path)
    p.add_argument('--target-label',required=True);p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    a=p.parse_args();track(a.observations,a.output,a.target_label,a.device)
