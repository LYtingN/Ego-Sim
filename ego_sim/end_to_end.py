"""Inspect and advance a declared multi-stage reconstruction pipeline.

Execution completion, scoped acceptance and episode coverage are separate.
The outer agent handles failed evidence; this runner never relaxes a gate,
selects an unaccepted revision or substitutes a smaller episode inventory.
"""
import argparse
from pathlib import Path

from .scene_diagnostics import read_json, write_json, sha256
from .scene_workflow import PIPELINES, handle, current_step, verify_revision


def episode_coverage(required, proof):
    actual=[r['id'] for r in proof.get('episodes',[]) if 'id' in r]
    return dict(required=list(required),reported=actual,missing=sorted(set(required)-set(actual)),
        duplicate_ids=len(actual)!=len(set(actual)),complete=set(required)<=set(actual) and len(actual)==len(set(actual)))


def preserved_coverage(required,scene):
    """Verify the requested retained episode inventory and loadable file paths.

    This is a preservation/coverage check, not geometric or dynamics accuracy.
    Revision verification separately binds the actual file contents.
    """
    if not required:return dict(required=[],missing=[],missing_files=[],duplicate_ids=False,complete=True)
    if not scene:return dict(required=list(required),missing=list(required),missing_files=[],
        duplicate_ids=False,complete=False,error='Review does not identify the retained scene.')
    scene=Path(scene);inventory=read_json(scene/'parameters.json')
    result=episode_coverage(required,inventory);missing_files=[]
    for identity in required:
        for name in ['scene.json','episode.npz']:
            path=scene/identity/'mjlab'/name
            if not path.is_file():missing_files.append(str(path))
    result['missing_files']=missing_files;result['complete']&=not missing_files
    return result


def input_lineage(stage, request, request_base, upstream):
    """Check declared request inputs against accepted upstream artifacts.

    A dependency edge only establishes ordering. Explicit bindings establish
    which scene, calibration run, or preserved files were actually consumed.
    File bindings allow a composed scene to retain upstream trajectories without
    requiring the entire intermediate scene directory to be identical.
    """
    checks=[]
    for binding in stage.get('input_bindings', []):
        parent=binding['stage'];field=binding['request_field'];kind=binding.get('kind','scene')
        if parent not in stage.get('depends',[]):
            raise ValueError('An input binding must reference a declared upstream dependency')
        if kind not in {'scene','run','files'}:
            raise ValueError('Input binding kind must be scene, run or files')
        row=dict(stage=parent,request_field=field,kind=kind,passed=False)
        source=upstream[parent]
        try:
            actual=request
            for key in field.split('.'):
                actual=actual[int(key)] if isinstance(actual,list) else actual[key]
            if not isinstance(actual,str):raise ValueError('Input path must be a string')
            actual=(request_base/actual).resolve();row['actual']=str(actual)
            if not source.get('accepted'):
                row['reason']='upstream_scope_not_accepted'
            elif kind in {'scene','run'}:
                expected=Path(source[kind]).resolve();row['expected']=str(expected)
                row['passed']=actual==expected
                if not row['passed']:row['reason']='different_upstream_artifact'
            else:
                expected=Path(source['scene']).resolve();files=binding.get('files',[])
                if not files:raise ValueError('A files binding requires explicit relative file paths')
                rows=[]
                for name in files:
                    relative=Path(name)
                    if relative.is_absolute() or '..' in relative.parts:
                        raise ValueError('Bound files must be relative to the scene')
                    a,b=actual/relative,expected/relative
                    ah=sha256(a) if a.is_file() else None;bh=sha256(b) if b.is_file() else None
                    rows.append(dict(path=name,actual_sha256=ah,expected_sha256=bh,
                        matched=ah is not None and bh is not None and ah==bh))
                row.update(expected=str(expected),files=rows,passed=all(r['matched'] for r in rows))
                if not row['passed']:row['reason']='upstream_files_missing_or_changed'
        except (KeyError,IndexError,TypeError,ValueError,OSError) as exc:
            row.update(reason='input_binding_error',error=str(exc))
        checks.append(row)
    return dict(complete=all(row['passed'] for row in checks),checks=checks,
        declared=bool(checks),scope='Declared input bindings; ordering edges alone do not verify artifact lineage.')


def status(plan):
    cfg=read_json(plan)
    if cfg['schema']!='ego_sim.end_to_end.v1':raise ValueError('Expected ego_sim.end_to_end.v1')
    if cfg.get('retired'):
        from .demo_bundle import status as bundle_status
        bundle=(plan.resolve().parent/cfg['retired']['replacement_bundle']).resolve()
        return dict(schema='ego_sim.end_to_end_status.v1',scene_id=cfg['scene_id'],
            endpoint=cfg.get('endpoint','trajectory'),episodes=cfg['episodes'],stages=[],
            all_stages_executed=False,ready_for_use=False,retired=True,
            reason=cfg['retired']['reason'],replacement_bundle=str(bundle),
            playback_release=bundle_status(bundle),
            scope='Historical workflow retired; playback completeness does not certify reconstruction.',
            unresolved=['upstream execution artifacts explicitly retired'])
    endpoint=cfg.get('endpoint','full')
    if endpoint not in {'full','kinematic','trajectory'}:raise ValueError('Unknown pipeline endpoint')
    for stage in cfg['stages']:
        flags=stage.get('required_review_flags',[])
        if not isinstance(flags,list) or any(not isinstance(f,str) or not f for f in flags) or len(set(flags))!=len(flags):
            raise ValueError('Required review flags must be unique nonempty field names')
        execution=stage.get('execution','run')
        if execution not in {'run','reuse_only'}:raise ValueError('Unknown stage execution policy')
        if endpoint=='trajectory' and (stage['pipeline'].startswith('robot_') or stage['pipeline']=='free_grasp'
                or stage.get('required_claim') in {'dynamic_grasp','robot_retarget_feasibility','robot_grasp_calibration','robot_input_contract'}):
            raise ValueError('Trajectory-only plans cannot require or execute robot embodiment or dynamics')
        if endpoint in {'kinematic','trajectory'}:
            if stage['pipeline']=='free_grasp' or stage.get('required_claim')=='dynamic_grasp':
                raise ValueError('A kinematic endpoint cannot require or execute free grasp dynamics')
            if stage['pipeline']=='robot_calibration' and execution!='reuse_only':
                raise ValueError('Kinematic plans may reuse an accepted calibration; do not launch its dynamics bench')
    base=plan.resolve().parent;stages=[];names=set()
    for stage in cfg['stages']:
        identity=stage['id']
        if identity in names or not set(stage.get('depends',[]))<=names:raise ValueError('Stages must have unique IDs in dependency order')
        names.add(identity);run=(base/stage['run']).resolve()
        row=dict(id=identity,run=str(run),required_claim=stage.get('required_claim'),execution=stage.get('execution','run'),executed=False,accepted=False,
            coverage=dict(complete=False,missing=stage.get('episodes',[])),next=[],depends=stage.get('depends',[]))
        flags=stage.get('required_review_flags',[])
        row['review_requirements']=dict(required=flags,missing=list(flags),complete=not flags)
        if stage['pipeline'] not in PIPELINES:
            row.update(state='implementation_missing',action='Implement and register this stage; do not claim a completed pipeline.')
        elif not (run/'workflow.json').exists():
            request=(base/stage['request']).resolve()
            row.update(state='not_initialized' if request.exists() else 'request_missing',request=str(request),
                action='Create a scoped request, then initialize its immutable workflow.')
        else:
            try:
                result=handle(dict(action='status',run=str(run)));state=read_json(run/'workflow.json')
            except (ValueError,FileNotFoundError) as exc:
                row.update(state='integrity_failed',error=str(exc),
                    action='Inputs or frozen evidence changed; retain existing artifacts and prepare a fresh verified snapshot.')
                stages.append(row);continue
            if state.get('pipeline','background')!=stage['pipeline']:raise ValueError('Stage run has a different pipeline')
            row['next']=result['next'];row['executed']=all(s['status']=='complete' for s in result['steps'])
            row['state']='running' if any(s['status']=='running' for s in result['steps']) else 'incomplete'
            if result['failures']:row['state']='execution_failed'
            if row['executed']:
                last=list(PIPELINES[stage['pipeline']])[-1];record=current_step(state,last)
                proof=read_json(run/record['output']/'review.json');row['coverage']=episode_coverage(stage.get('episodes',[]),proof)
                missing=[f for f in flags if proof.get(f) is not True]
                row['review_requirements']=dict(required=flags,missing=missing,complete=not missing)
                row['preservation']=preserved_coverage(stage.get('preserve_episodes',[]),proof.get('scene'))
                row.update(state='executed_unaccepted',review=str(run/record['output']/'review.json'),
                    automatic_gates_passed=bool(proof['automatic_gates_passed']))
                if state['current'] is not None:
                    revision=state['revisions'][state['current']]
                    try:verify_revision(revision)
                    except (ValueError,FileNotFoundError) as exc:
                        row.update(state='integrity_failed',error=str(exc),
                            action='Accepted release or its dependencies changed; retain evidence and revalidate a fresh run.')
                        stages.append(row);continue
                    claim=bool(state['delivery_claims'].get(stage.get('required_claim'),False))
                    row['accepted']=claim and proof['automatic_gates_passed'] and row['coverage']['complete'] and row['preservation']['complete']
                    if row['accepted']:row['state']='accepted'
                    row['scene']=revision['scene']
                row['action']='Proceed only within accepted scope.' if row['accepted'] else 'Inspect native evidence and repair the failed or uncovered scope in a fork.'
                if result.get('decision')=='investigation_budget_exhausted_requires_evidence':
                    row['action']='Scientific candidate budget exhausted. Preserve failed evidence; obtain measurements or diagnose upstream independently before further fitting.'
                    row['investigation_budget']=result['investigation_budget']
        stages.append(row)
    # Keep scoped acceptance separate from the readiness of the declared chain.
    # A valid old hand export must not certify newly repaired camera data.
    upstream={}
    for row,stage in zip(stages,cfg['stages']):
        bindings=stage.get('input_bindings',[])
        if bindings:
            frozen=Path(row['run'])/'request.json'
            request=frozen if frozen.is_file() else (base/stage['request']).resolve()
            try:row['input_lineage']=input_lineage(stage,read_json(request),request.parent,upstream)
            except (ValueError,FileNotFoundError) as exc:
                row['input_lineage']=dict(complete=False,declared=True,error=str(exc),checks=[])
            row['input_lineage']['request_source']='frozen' if frozen.is_file() else 'proposed'
        else:
            row['input_lineage']=dict(complete=True,declared=False,checks=[])
        row['ready_for_use']=bool(row['accepted'] and row['review_requirements']['complete'] and row['input_lineage']['complete']
            and all(upstream[d]['ready_for_use'] for d in row['depends']))
        if not row['review_requirements']['complete']:
            row['action']='Required review evidence is absent; fork and validate the full declared scope before delivery.'
        if not row['input_lineage']['complete']:
            row['action']='Input versions do not match the declared accepted chain; fork a request and revalidate affected stages.'
        if row['execution']=='reuse_only' and not row['accepted']:
            row['action']='This stage is reuse-only and has no valid accepted artifact; automatic execution is disabled.'
        upstream[row['id']]=row
    required=[r for r,s in zip(stages,cfg['stages']) if s.get('required',True)]
    return dict(schema='ego_sim.end_to_end_status.v1',scene_id=cfg['scene_id'],endpoint=endpoint,episodes=cfg['episodes'],stages=stages,
        all_stages_executed=bool(required) and all(r['executed'] for r in required),
        ready_for_use=bool(required) and all(r['ready_for_use'] for r in required),
        scope=cfg['scope'],unresolved=[r['id'] for r in required if not r['ready_for_use']])


def advance(plan,max_steps=1):
    cfg=read_json(plan);executed=[]
    if cfg.get('retired'):
        raise ValueError('Historical plan retired. Use its replacement demo or initialize a fresh scene request from original captures.')
    for _ in range(max_steps):
        report=status(plan);by_id={r['id']:r for r in report['stages']};chosen=None
        for stage,row in zip(cfg['stages'],report['stages']):
            if row['accepted']:continue
            if row.get('execution')=='reuse_only':continue
            # Upstream failed candidates may be inspected separately; the full
            # pipeline never silently promotes them into its delivery chain.
            if not all(by_id[d]['ready_for_use'] for d in row['depends']):continue
            if not row['input_lineage']['complete']:continue
            if row['state']=='not_initialized':
                executed.append(handle(dict(action='init',request=row['request'],run=row['run'])));chosen=row;break
            if row['next']:
                executed.append(handle(dict(action='step',run=row['run'],operation=row['next'][0])));chosen=row;break
        if chosen is None:break
    return dict(executed=executed,status=status(plan))


if __name__=='__main__':
    import json
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['status','run'])
    p.add_argument('plan',type=Path);p.add_argument('--max-steps',type=int,default=1);p.add_argument('--output',type=Path)
    a=p.parse_args();result=status(a.plan) if a.action=='status' else advance(a.plan,a.max_steps)
    if a.output:write_json(a.output,result)
    print(json.dumps(result,indent=2,ensure_ascii=False))
