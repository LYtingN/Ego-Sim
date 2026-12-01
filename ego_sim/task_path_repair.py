"""Scene-constrained task-space planning, never reconstruction or robot IK.

Static object phases and unobserved idle hand motion are explicit planning
priors. Source arrays stay untouched. Horizontal supports and collision names
are declared in the request; native geometry supplies their dimensions.
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.optimize import LinearConstraint, minimize
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation, Slerp


def smooth_step(value):
    x=np.clip(value,0.,1.);return np.clip(x**3*(10.-15.*x+6.*x*x),0.,1.)


def ramp(times,interval):
    lo,hi=interval
    if hi<lo:raise ValueError('Ordered event brackets required')
    return (np.asarray(times)>=lo).astype(float) if hi==lo else smooth_step((np.asarray(times)-lo)/(hi-lo))


def upper_envelope(required,times,width_s,weight=None):
    """Smooth nonnegative lift dominating required samples, with phase fades.

    Max-filter dilation covers the entire positive Gaussian kernel, so averaging
    cannot lower a required sample. This repairs a planned path, not observations.
    """
    required=np.asarray(required,float);times=np.asarray(times,float)
    if (required.shape!=times.shape or len(times)<2 or np.any(np.diff(times)<=0)
            or not np.isfinite(required).all() or np.any(required<0) or width_s<=0):
        raise ValueError('Nonnegative lift and increasing sample times required')
    weight=np.ones_like(required) if weight is None else np.asarray(weight,float)
    if weight.shape!=required.shape or np.any((weight<0)|(weight>1)) or not np.isfinite(weight).all():
        raise ValueError('Finite phase weight in [0,1] required')
    supported=weight>1e-10
    if np.any((required>1e-8)&~supported):raise ValueError('A fixed phase has an unresolved collision')
    scaled=np.zeros_like(required);scaled[supported]=required[supported]/weight[supported]
    radius=max(1,int(np.ceil(width_s/float(np.median(np.diff(times))))))
    dilated=maximum_filter1d(scaled,2*radius+1,mode='nearest')
    result=gaussian_filter1d(dilated,radius/3.,radius=radius,mode='nearest')*weight
    return np.maximum(result,required)


def geom_vertices(model,data,geom):
    """World convex mesh vertices or a conservative primitive box."""
    import mujoco
    kind=model.geom_type[geom];size=model.geom_size[geom]
    if kind==mujoco.mjtGeom.mjGEOM_MESH:
        mesh=int(model.geom_dataid[geom]);start=int(model.mesh_vertadr[mesh]);count=int(model.mesh_vertnum[mesh])
        vertices=model.mesh_vert[start:start+count].astype(float)
    elif kind in {mujoco.mjtGeom.mjGEOM_BOX,mujoco.mjtGeom.mjGEOM_SPHERE,mujoco.mjtGeom.mjGEOM_CYLINDER,mujoco.mjtGeom.mjGEOM_CAPSULE}:
        half=size.copy()
        if kind==mujoco.mjtGeom.mjGEOM_SPHERE:half[:]=size[0]
        if kind==mujoco.mjtGeom.mjGEOM_CYLINDER:half=np.array([size[0],size[0],size[1]])
        if kind==mujoco.mjtGeom.mjGEOM_CAPSULE:half=np.array([size[0],size[0],size[1]+size[0]])
        vertices=np.array([[a,b,c] for a in [-1,1] for b in [-1,1] for c in [-1,1]])*half
    else:raise ValueError('A finite convex collision mesh or supported primitive is required')
    return vertices@data.geom_xmat[geom].reshape(3,3).T+data.geom_xpos[geom]


class SupportPatch:
    def __init__(self,vertices):
        vertices=np.asarray(vertices,float);self.height=float(vertices[:,2].max())
        top=vertices[vertices[:,2]>self.height-1e-5,:2]
        if len(top)<3:raise ValueError('Declared support needs a horizontal top face')
        hull=ConvexHull(top);self.vertices=top[hull.vertices];self.equations=hull.equations

    def overlaps(self,xy,radius):
        return bool(np.all(self.equations[:,:2]@xy+self.equations[:,2]<=radius))

    def inside(self,xy,radius):
        normals=self.equations[:,:2];upper=-self.equations[:,2]-radius
        if np.all(normals@xy<=upper):return np.asarray(xy).copy()
        result=minimize(lambda p:float(np.sum((p-xy)**2)),self.vertices.mean(0),jac=lambda p:2*(p-xy),
            constraints=[LinearConstraint(normals,-np.inf,upper)],method='SLSQP',options=dict(ftol=1e-12,maxiter=100))
        if not result.success or np.any(normals@result.x>upper+1e-7):raise ValueError('Object footprint does not fit on the declared support')
        return result.x


class NativeClearance:
    def __init__(self,model,data,side,settings):
        import mujoco
        self.model=model;self.data=mujoco.MjData(model);self.data.qpos[:]=data.qpos
        self.data.mocap_pos[:]=data.mocap_pos;self.data.mocap_quat[:]=data.mocap_quat
        self.object_geoms=[g for g in range(model.ngeom) if (model.geom(g).name or '').startswith('object/') and model.geom_contype[g]]
        self.static=[g for g in range(model.ngeom) if any((model.geom(g).name or '').startswith(p) for p in settings['collision_geom_prefixes'])
            and (model.geom_contype[g] or model.geom_conaffinity[g])]
        if not self.object_geoms or not self.static:raise ValueError('Native object and scene collision geometry required')
        body=int(model.geom_bodyid[self.object_geoms[0]]);joint=int(model.body_jntadr[body]);self.object_q=int(model.jnt_qposadr[joint])
        if model.jnt_type[joint]!=mujoco.mjtJoint.mjJNT_FREE:raise ValueError('A free reference object pose is required')
        marker=model.body(f'{side}_0/tracker');self.mocap=int(marker.mocapid[0]);self.marker_geom=int(marker.geomadr[0])
        self.point_radius=float(model.geom_size[self.marker_geom,0])
        self.data.qpos[self.object_q:self.object_q+7]=[0,0,0,1,0,0,0];mujoco.mj_kinematics(model,self.data)
        self.object_vertices=np.concatenate([geom_vertices(model,self.data,g) for g in self.object_geoms])
        self.supports={name:SupportPatch(geom_vertices(model,self.data,model.geom(name).id))
            for name in settings['planning']['support_geom_names']}

    def rest(self,position,quaternion,support,axis,clearance):
        rotation=Rotation.from_quat(quaternion,scalar_first=True);direction=rotation.apply(axis)
        cross=np.cross(direction,[0.,0.,1.]);sine=float(np.linalg.norm(cross));cosine=float(direction[2])
        if sine>1e-10:rotation=Rotation.from_rotvec(cross/sine*np.arctan2(sine,cosine))*rotation
        elif cosine<0:rotation=Rotation.from_rotvec([np.pi,0.,0.])*rotation
        points=rotation.apply(self.object_vertices);radius=float(np.linalg.norm(points[:,:2],axis=1).max())
        patch=self.supports[support];p=np.asarray(position,float).copy()
        p[:2]=patch.inside(p[:2],radius+clearance);p[2]=patch.height-float(points[:,2].min())+clearance
        return p,rotation.as_quat(scalar_first=True)

    def penetration(self,position,quaternion,kind):
        import mujoco
        if kind=='object':
            self.data.qpos[self.object_q:self.object_q+7]=np.r_[position,quaternion];geoms=self.object_geoms
        elif kind=='task':self.data.mocap_pos[self.mocap]=position;geoms=[self.marker_geom]
        else:raise ValueError('Unknown task-space geometry')
        mujoco.mj_kinematics(self.model,self.data)
        return max([0.]+[-float(mujoco.mj_geomDistance(self.model,self.data,a,b,.05,None)) for a in geoms for b in self.static])

    def required_lift(self,positions,quaternions,kind,clearance,max_lift,minimum_lift=None):
        positions=np.asarray(positions,float);out=np.zeros(len(positions));failed=[]
        minimum_lift=np.zeros(len(positions)) if minimum_lift is None else np.asarray(minimum_lift,float)
        for i,(p,q) in enumerate(zip(positions,quaternions)):
            points=Rotation.from_quat(q,scalar_first=True).apply(self.object_vertices) if kind=='object' else np.array([[0,0,-self.point_radius]])
            radius=float(np.linalg.norm(points[:,:2],axis=1).max()) if kind=='object' else self.point_radius
            minimum=float(points[:,2].min());height=float(p[2]+minimum_lift[i])
            for patch in self.supports.values():
                if patch.overlaps(p[:2],radius):height=max(height,patch.height-minimum+clearance)
            candidate=p.copy();candidate[2]=height
            for _ in range(16):
                penetration=self.penetration(candidate,q,kind)
                if penetration<=clearance*.1:break
                candidate[2]+=max(clearance,penetration+clearance)
            lift=max(0.,float(candidate[2]-p[2]));out[i]=min(lift,max_lift) if lift>1e-8 else 0.
            if lift>max_lift+1e-9 or self.penetration(p+[0,0,out[i]],q,kind)>clearance:failed.append(i)
        return out,failed


def filled_hand(reference,settings):
    """Plan finite idle motion, with a separate mask for every missing source."""
    from .task_trajectory import PoseCurve
    t=reference['source_time_s'];side=int(reference['acting_side']);hand=reference['human_joints'][:,side]
    xyz=np.mean(hand[:,settings['grasp_center_joints']],axis=1);quat=reference['palm_quat_wxyz'][:,side]
    valid=reference['wrist_valid'][:,side]&reference['palm_valid'][:,side]&np.isfinite(xyz).all(1)&np.isfinite(quat).all(1)
    ids=np.flatnonzero(valid)
    if len(ids)<2:raise ValueError('At least two source-supported hand poses required for idle planning')
    p=np.column_stack([np.interp(t,t[ids],xyz[ids,k]) for k in range(3)])
    q=Slerp(t[ids],Rotation.from_quat(quat[ids],scalar_first=True))(np.clip(t,t[ids[0]],t[ids[-1]])).as_quat(scalar_first=True)
    return PoseCurve(t,p,q,np.ones(len(t),bool),settings['max_gap_s'],settings['hand_smooth_window'])


def plan(curve,times,reference,event,settings,geometry):
    from .task_trajectory import PoseCurve
    cfg=settings['planning'];t=np.asarray(times,float);source=curve.sample(t);intervals={k:v['time_interval_s'] for k,v in event['events'].items()}
    anchors=[]
    for key,span,support in [('pick',[intervals['first_contact'][1],intervals['lift_off'][0]],cfg['pick_support_geom']),
            ('place',[intervals['set_down'][1],intervals['release'][0]],cfg['place_support_geom'])]:
        use=reference['object_valid']&(reference['source_time_s']>=span[0])&(reference['source_time_s']<=span[1])
        # Event bounds need not coincide with the resampling grid. Even a
        # zero-duration stationary bracket can have valid interpolated support.
        anchor_t=np.unique(np.r_[span,reference['source_time_s'][use]])
        anchor_p,anchor_q,anchor_valid=curve.object.sample(anchor_t)
        if not anchor_valid.all():raise ValueError('A source-supported stationary contact interval is required for '+key)
        p=np.median(anchor_p,axis=0);q=Rotation.from_quat(anchor_q,scalar_first=True).mean().as_quat(scalar_first=True)
        xyz,quat=geometry.rest(p,q,support,cfg['rest_object_axis'],cfg['clearance_m'])
        anchors.append(dict(phase=key,source_position=p.tolist(),source_quaternion=q.tolist(),position=xyz.tolist(),quaternion=quat.tolist(),support_geom=support,
            source_samples=int(use.sum()),interpolated_boundary_samples=int(len(anchor_t)-use.sum()),translation_correction_m=float(np.linalg.norm(xyz-p))))
    start,end=anchors;lift=ramp(t,intervals['lift_off']);down=ramp(t,intervals['set_down']);moving=lift*(1-down)
    p=source['object_position'].copy();q=source['object_quat_wxyz'].copy();missing=~source['object_valid']
    if np.any(missing&(moving>1e-10)):raise ValueError('Missing moving-object observations cannot become a stationary planning prior')
    p[lift<=1e-10]=start['position'];q[lift<=1e-10]=start['quaternion']
    p[down>=1.-1e-10]=end['position'];q[down>=1.-1e-10]=end['quaternion']
    for weight,anchor in [(1-lift,start),(down,end)]:
        use=(weight>0)&(weight<1)
        p[use]=(1-weight[use,None])*p[use]+weight[use,None]*np.asarray(anchor['position'])
        if use.any():
            rotation=Rotation.from_quat(q[use],scalar_first=True);delta=(Rotation.from_quat(anchor['quaternion'],scalar_first=True)*rotation.inv()).as_rotvec()
            q[use]=(Rotation.from_rotvec(delta*weight[use,None])*rotation).as_quat(scalar_first=True)
    underside=np.einsum('nij,vj->nvi',Rotation.from_quat(q,scalar_first=True).as_matrix(),geometry.object_vertices)[:,:,2].min(1)
    heights=[geometry.supports[a['support_geom']].height for a in anchors]
    support_height=(1-lift)*heights[0]+moving*max(heights)+down*heights[1]
    minimum_lift=np.maximum(0.,support_height-underside+cfg['clearance_m']+moving*cfg['airborne_clearance_m']-p[:,2])
    object_lift,object_failed=geometry.required_lift(p,q,'object',cfg['clearance_m'],cfg['max_object_lift_m'],minimum_lift)
    object_lift=upper_envelope(object_lift,t,cfg['smoothing_window_s'],moving)
    object_budget=bool(np.max(object_lift)<=cfg['max_object_lift_m']+1e-9)
    p[:,2]+=np.minimum(object_lift,cfg['max_object_lift_m'])
    curve.object=PoseCurve(t,p,q,np.ones(len(t),bool),settings['max_gap_s']);curve.hand=filled_hand(reference,settings)
    result=curve.sample(t)
    task_lift,task_failed=geometry.required_lift(result['task_position'],result['task_quat_wxyz'],'task',cfg['clearance_m'],cfg['max_task_lift_m'])
    task_lift=upper_envelope(task_lift,t,cfg['smoothing_window_s'],1-result['contact_weight'])
    task_budget=bool(np.max(task_lift)<=cfg['max_task_lift_m']+1e-9)
    result['task_position'][:,2]+=np.minimum(task_lift,cfg['max_task_lift_m'])
    result['planned_wrist_position']=result['task_position']-Rotation.from_quat(result['task_quat_wxyz'],scalar_first=True).apply(curve.wrist_to_task)
    result.update(source_hand_supported=source['source_hand_supported'],source_object_supported=source['object_valid'],
        task_inferred_from_object=(~source['source_hand_supported'])&(result['contact_weight']>0),
        source_task_position=source['task_position'],source_object_position=source['object_position'],source_object_quat_wxyz=source['object_quat_wxyz'],
        object_static_prior=moving<1e-10,object_inferred_from_static_phase=missing,task_idle_inferred=~source['source_hand_supported'],
        object_vertical_correction_m=object_lift,task_vertical_correction_m=task_lift)
    report=dict(anchors=anchors,object_projection_budget_passed=object_budget and not object_failed,
        task_projection_budget_passed=task_budget and not task_failed,max_object_lift_m=float(object_lift.max()),max_task_lift_m=float(task_lift.max()),
        object_projection_failed_frames=object_failed,task_projection_failed_frames=task_failed,
        source_observations_modified=False,planning_priors=['object stationary before lift and after set-down','upright object on declared horizontal support','positive object clearance during labelled airborne interval',
            'idle task poses held or connected through unobserved hand intervals','smoothed upward geometric clearance correction'],dynamics_steps=0)
    return result,report
