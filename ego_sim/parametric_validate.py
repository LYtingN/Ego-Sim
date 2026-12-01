"""Native mjlab gravity/contact checks for every fitted procedural table.

Diagnostic initial conditions, not an ego-trajectory grasp validation.
"""
import argparse
import json
from pathlib import Path
import mujoco
import numpy as np
from .simulate import RigidEpisode
from .scene import PARK
from .photo_pipeline import write_json


def validate(root):
    parameters = json.loads((root/'parameters.json').read_text()); episode = parameters['episodes'][0]['id']
    demo = RigidEpisode(root/episode/'mjlab'); results = []
    try:
        model = demo.sim.mj_model; host = mujoco.MjData(model)
        h = demo.cfg['object']['size_m'][2]
        object_ids = {i for i in range(model.ngeom) if (model.geom(i).name or '').startswith('object/')
                      and model.geom_contype[i]}
        for asset in parameters['assets']:
            if asset['kind'] != 'training_table': continue
            demo.env.reset(); demo.tip_targets[:] = PARK
            initial = np.array(asset['position'])+[0, 0, h/2+.10]
            demo.set_object([*initial, 1, 0, 0, 0]); penetration = 0.; contacts = []
            for i in range(round(.9/demo.dt)):
                demo.step()
                if i%20: continue
                host.qpos[:] = demo.sim.data.qpos[0].cpu().numpy(); mujoco.mj_forward(model, host)
                contacts = [c for c in host.contact if int(c.geom1) in object_ids or int(c.geom2) in object_ids]
                penetration = max(penetration, max([max(0., -float(c.dist)) for c in contacts], default=0.))
            demo.sim.forward(); rested = demo.observation()
            demo.prop.write_root_link_velocity_to_sim(demo.tensor([.3, 0, 0, 0, 0, 0]))
            for _ in range(round(.25/demo.dt)): demo.step()
            demo.sim.forward(); moved = demo.observation()
            drift = np.linalg.norm(rested[:2]-initial[:2]); height_error = abs(rested[2]-(asset['position'][2]+h/2))
            displacement = float(np.linalg.norm(moved[:2]-rested[:2]))
            results.append(dict(table=asset['id'], initial=initial.tolist(), rested=rested.tolist(),
                contacts=len(contacts), maximum_sampled_penetration=penetration, rest_height_error=float(height_error),
                lateral_drift=float(drift), impulse_displacement=displacement,
                passed=bool(contacts and penetration < .003 and drift < .01 and height_error < .004 and displacement > .002)))
        mujoco.mj_saveModel(model, str(root/'assets/scene.mjb'), None)
        report = dict(engine='native mjlab env.step / MuJoCo Warp CPU', tables=results,
            passed=bool(results and all(x['passed'] for x in results)), object_teleports_during_step=False,
            test='gravity drop and velocity impulse at each tabletop center',
            human_grasp_dynamics_validated=False, world_placement_validated=False,
            physical_parameters_measured=False, native_model='assets/scene.mjb')
        write_json(root/'rigid-asset-validation.json', report)
        build = json.loads((root/'build.json').read_text()); build['native_rigid_asset_tests_passed'] = report['passed']
        write_json(root/'build.json', build)
        if not report['passed']: raise RuntimeError('Procedural asset dynamics check failed')
        print(json.dumps(report), flush=True)
    finally: demo.env.close()


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('run', type=Path); validate(p.parse_args().run)
