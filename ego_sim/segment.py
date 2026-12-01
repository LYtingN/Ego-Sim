"""Segment named instances in any video with prompted SAM 2 image inference."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw

from .instance_prompts import views_from_prompts


def segment(folder, prompts, checkpoint, threads=8):
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    torch.set_num_threads(threads)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    predictor = SAM2ImagePredictor(build_sam2("configs/sam2.1/sam2.1_hiera_t.yaml",
                                             str(checkpoint), device=device))
    paths = sorted((folder / "images").glob("*.png"))
    views=views_from_prompts(prompts,len(paths))
    instance_ids=sorted({item['id'] for view in views for item in view['instances']})
    instance_masks=[]
    masks, scores = [], []
    canvas = Image.new("RGB", (320 * 4, 202 * ((len(paths) + 3) // 4)), "#161616")
    with torch.inference_mode():
        for i, path in enumerate(paths):
            rgb = np.array(Image.open(path).convert("RGB"))
            if list(rgb.shape[1::-1]) != prompts["image_size"]:
                raise ValueError("Prompts must use the source image pixel coordinates")
            predictor.set_image(rgb)
            per_instance=np.zeros((len(instance_ids),*rgb.shape[:2]),bool)
            view_scores={}
            for item in views[i]['instances']:
                if item.get('absent',False):
                    continue
                arguments={'multimask_output':False}
                if item.get('points'):
                    arguments.update(point_coords=np.float32(item['points']),point_labels=np.int32(item['labels']))
                if 'box' in item:
                    arguments['box']=np.float32(item['box'])
                result,score,_=predictor.predict(**arguments)
                mask=result[0].astype(np.uint8)
                if 'clip_box' in item:
                    x0,y0,x1,y1=map(int,item['clip_box'])
                    clipped=np.zeros_like(mask);clipped[y0:y1,x0:x1]=mask[y0:y1,x0:x1];mask=clipped
                if 'exclude_polygon' in item:
                    cv2.fillConvexPoly(mask,np.int32(item['exclude_polygon']),1)
                per_instance[instance_ids.index(item['id'])]=mask.astype(bool)
                view_scores[item['id']]=float(score[0])
            instance_masks.append(per_instance)
            mask=per_instance.any(0).astype(np.uint8)
            radius=int(prompts.get('exclusion_dilation_px',3))
            if radius:
                mask=cv2.dilate(mask,np.ones((radius*2+1,radius*2+1),np.uint8))
            mask=mask.astype(bool)
            masks.append(mask)
            scores.append(view_scores)
            viz = rgb.copy()
            viz[mask] = (viz[mask] * 0.45 + np.array([200, 25, 70]) * 0.55).astype(np.uint8)
            picture = Image.fromarray(viz).resize((320, 180))
            canvas.paste(picture, ((i % 4) * 320, (i // 4) * 202))
            ImageDraw.Draw(canvas).text(((i % 4) * 320 + 4, (i // 4) * 202 + 184),
                                        f"View {i} | excluded dynamics", fill="white")
            print(f"SAM2 view {i}: excluded {mask.mean():.1%}", flush=True)
    np.savez_compressed(folder / "dynamic_masks.npz", masks=np.stack(masks))
    np.savez_compressed(folder / "instance_masks.npz", masks=np.stack(instance_masks),ids=np.asarray(instance_ids))
    canvas.save(folder / "segmentation.jpg")
    (folder / "segmentation.json").write_text(json.dumps({
        "method": "SAM 2.1 tiny, prompted image inference", "device": device,
        "instance_scores": scores, "instance_ids":instance_ids,"prompts": prompts,
        "source": "https://github.com/facebookresearch/sam2"}, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("prompts", type=Path)
    parser.add_argument("--model", type=Path, default=Path("models/sam2/sam2.1_hiera_tiny.pt"))
    args = parser.parse_args()
    segment(args.folder, json.loads(args.prompts.read_text()), args.model)
