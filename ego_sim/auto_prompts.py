"""Automatic text detection prompts, fixed across videos; no manual correction.

Grounding DINO detects instances; SAM2 subsequently segments each box. Instance
association is an image-space heuristic and its raw detections are retained.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment

DEFAULT_LABELS=('cup','bottle','plate','bowl','box','tool','hand','arm','person')


def grounded_category(phrase, labels):
    """Resolve shortened grounding phrases only when the noun is unambiguous."""
    words=str(phrase).lower().replace('.', ' ').split()
    exact=[label for label in labels if ' '+label.lower()+' ' in ' '+' '.join(words)+' ']
    if exact:return max(exact,key=len)
    shortened=[label for label in labels if label.lower().split()[-1] in words]
    return shortened[0] if len(shortened)==1 else None


def detect(folder, output, labels=DEFAULT_LABELS, threshold=.25, model_path='IDEA-Research/grounding-dino-tiny', checkpoint_dir=None, reuse_checkpoints=None):
    import torch
    from transformers import AutoProcessor,AutoModelForZeroShotObjectDetection
    from torchvision.ops import batched_nms
    torch.set_num_threads(8)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    processor=AutoProcessor.from_pretrained(model_path)
    model=AutoModelForZeroShotObjectDetection.from_pretrained(model_path).to(device).eval()
    text='. '.join(labels)+'.'
    paths=sorted((folder/'images').glob('*.png'))
    views=[];raw=[];previous={};serial=0;image_size=None
    with torch.inference_mode():
        for i,path in enumerate(paths):
            image=Image.open(path).convert('RGB');image_size=list(image.size)
            cached=Path(reuse_checkpoints)/f'{i:06d}.json' if reuse_checkpoints else None
            if cached is not None and cached.exists():
                from .scene_diagnostics import sha256
                row=json.loads(cached.read_text())
                if (row['image_sha256']!=sha256(path) or row['labels']!=list(labels) or row['threshold']!=threshold
                    or row['model']!=model_path or row['model_revision']!=getattr(model.config,'_commit_hash',None)):
                    raise ValueError('Partial detector cache differs from the current image, model or settings')
                detections=row['raw']
            else:
                inputs=processor(images=image,text=text,return_tensors='pt').to(device)
                prediction=model(**inputs)
                result=processor.post_process_grounded_object_detection(prediction,inputs.input_ids,
                    threshold=threshold,text_threshold=.25,target_sizes=[image.size[::-1]])[0]
                names=result.get('text_labels',result.get('labels',[]))
                detections=[]
                for name,box,score in zip(names,result['boxes'],result['scores']):
                    category=grounded_category(name,labels)
                    if category is not None:
                        detections.append({'label':category,'grounded_phrase':str(name),'box':box.tolist(),'score':float(score)})
                if detections:
                    boxes=torch.tensor([d['box'] for d in detections]);scores=torch.tensor([d['score'] for d in detections])
                    classes=torch.tensor([labels.index(d['label']) for d in detections])
                    ids=batched_nms(boxes,scores,classes,.5).tolist();detections=[detections[j] for j in ids]
            current={};items=[]
            for label in labels:
                objects=[d for d in detections if d['label']==label]
                old=[(key,value) for key,value in previous.items() if value['label']==label]
                assignments={}
                if objects and old:
                    a=np.array([(np.array(d['box'][:2])+d['box'][2:])/2 for d in objects])
                    b=np.array([(np.array(v['box'][:2])+v['box'][2:])/2 for _,v in old])
                    cost=np.linalg.norm((a[:,None]-b[None])/np.array(image.size),axis=-1)
                    rows,cols=linear_sum_assignment(cost)
                    assignments={int(r):old[c][0] for r,c in zip(rows,cols) if cost[r,c]<.6}
                for j,detection in enumerate(objects):
                    identity=assignments.get(j)
                    if identity is None:
                        identity=f'{label}_{serial}';serial+=1
                    current[identity]=detection
                    items.append({'id':identity,'label':label,'box':detection['box'],
                                  'detection_score':detection['score'],'prompt_source':'Grounding DINO'})
            previous=current;views.append({'instances':items});raw.append(detections)
            if checkpoint_dir is not None:
                from .scene_diagnostics import sha256
                checkpoint_dir=Path(checkpoint_dir);checkpoint_dir.mkdir(parents=True,exist_ok=True)
                (checkpoint_dir/f'{i:06d}.json').write_text(json.dumps(dict(image_sha256=sha256(path),
                    image_size=list(image.size),labels=list(labels),threshold=threshold,model=model_path,
                    model_revision=getattr(model.config,'_commit_hash',None),view={'instances':items},raw=detections),indent=2)+'\n')
            print(f'Automatic detection view {i}: {len(items)} instances',flush=True)
    if not paths:raise ValueError('No sampled video images')
    record={'image_size':image_size,'views':views,'exclusion_dilation_px':3,
            'method':'Grounding DINO; image-space category/center matching','model':model_path,
            'model_revision':getattr(model.config,'_commit_hash',None),'labels':list(labels),
            'threshold':threshold,'device':device,'manual_corrections':False,'raw_detections':raw}
    output.parent.mkdir(parents=True,exist_ok=True);output.write_text(json.dumps(record,indent=2)+'\n')
    return record


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('folder',type=Path);p.add_argument('output',type=Path)
    p.add_argument('--model',default='IDEA-Research/grounding-dino-tiny');p.add_argument('--threshold',type=float,default=.25)
    p.add_argument('--labels',nargs='+',default=list(DEFAULT_LABELS))
    a=p.parse_args();detect(a.folder,a.output,labels=tuple(a.labels),threshold=a.threshold,model_path=a.model)
