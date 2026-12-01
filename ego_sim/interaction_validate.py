"""Validate reference rest poses and export a native MuJoCo model from mjlab."""
import argparse
import json
from pathlib import Path
import mujoco
import numpy as np
from .simulate import RigidEpisode
from .photo_pipeline import write_json


def validate(folder):
    demo=RigidEpisode(folder)
    try:
        report=json.loads((folder.parent/'reconstruction.json').read_text())
        groups=[g for g in report['support_constraints']['groups'] if g['accepted']]
        results=[];model=demo.sim.mj_model;host=mujoco.MjData(model)
        for group in groups:
            position=np.array(group['position']);demo.set_object([*position,1,0,0,0])
            for _ in range(round(.5/demo.dt)):demo.step()
            demo.sim.forward();actual=demo.observation();host.qpos[:]=demo.sim.data.qpos[0].cpu().numpy();mujoco.mj_forward(model,host)
            contacts=[c for c in host.contact if (model.geom(int(c.geom1)).name or '').startswith('object/') or (model.geom(int(c.geom2)).name or '').startswith('object/')]
            drift=float(np.linalg.norm(actual-position));penetration=max([max(0.,-float(c.dist)) for c in contacts],default=0.)
            results.append({'reference_position':position.tolist(),'settled_position':actual.tolist(),'drift':drift,
                            'contacts':len(contacts),'penetration':penetration,'pass':bool(drift<.01 and len(contacts)>0 and penetration<.003)})
        # One shared compiled model is sufficient; per-episode trajectories remain separate.
        binary=folder.parent.parent/'assets/scene.mjb'
        if not binary.exists():mujoco.mj_saveModel(model,str(binary),None)
        result={'engine':'native mjlab env.step / MuJoCo Warp CPU','rest_pose_checks':results,
                'pass':bool(results and all(x['pass'] for x in results)),
                'scope':'initial and released can reference poses remain supported with hands parked',
                'dynamic_grasp_validated':False,'native_model':str(binary)}
        write_json(folder/'reference-support-check.json',result)
        if not result['pass']:raise RuntimeError('A reference rest pose is unsupported')
        print(json.dumps(result),flush=True)
        return result
    finally:demo.env.close()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path);validate(p.parse_args().run)
