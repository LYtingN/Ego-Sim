"""Data-only SAM prompts shared by arbitrary rigid-object video workflows."""

import numpy as np


def views_from_prompts(prompts, count):
    """Convert the legacy box annotation format without image-region constants."""
    if 'views' in prompts:
        views=prompts['views']
    else:
        views=[]
        for corners in prompts.get('box_top',[]):
            corners=np.asarray(corners,float)
            items=[{'id':'object','points':[corners.mean(0).tolist()],'labels':[1],
                    'box':np.r_[corners.min(0)-5,corners.max(0)+5].tolist(),
                    'exclude_polygon':corners.tolist()}]
            points=prompts.get('body_points',[])
            if points:
                items.append({'id':'wearer','points':points+[corners.mean(0).tolist()],
                              'labels':[1]*len(points)+[0]})
            if prompts.get('bystander_point') is not None:
                item={'id':'bystander','points':[prompts['bystander_point']],'labels':[1]}
                item.update(prompts.get('bystander_prompt',{}))
                items.append(item)
            views.append({'instances':items})
    if len(views)!=count:
        raise ValueError('One prompt view is required per sampled image')
    for view in views:
        ids=[]
        for item in view['instances']:
            ids.append(item['id'])
            if item.get('absent',False):
                continue
            points=np.asarray(item.get('points',[]))
            labels=np.asarray(item.get('labels',[]))
            if points.size and (points.ndim!=2 or points.shape[1]!=2 or labels.shape!=(len(points),)):
                raise ValueError('Point prompts require Nx2 pixels and N foreground/background labels')
            if not points.size and 'box' not in item:
                raise ValueError('An observed instance needs points or a pixel bounding box')
            if not np.isfinite(points).all() or not np.isin(labels,[0,1]).all():
                raise ValueError('Invalid SAM prompt values')
        if len(ids)!=len(set(ids)):
            raise ValueError('Duplicate instance ID in a view')
    return views
