"""Read allowlisted QuickTime camera metadata without decoding media or GPS.

Only container mdta/keys/ilst UTF-8 values are read. A 35 mm equivalent focal
length is not a pixel intrinsic matrix and does not describe stabilization crop.
"""
from pathlib import Path
import struct

from .scene_diagnostics import read_json,write_json,sha256

PREFIX='com.apple.quicktime.'
ALLOWED={PREFIX+k for k in ['make','model','camera.focal_length.35mm_equivalent',
    'camera.lens_model','camera.lens_irisfnumber','camera.frame_readout_time']}
CONTAINERS={b'moov',b'trak',b'mdia',b'minf',b'stbl',b'udta'}
FOCAL_SPEC='https://developer.apple.com/documentation/avfoundation/avmetadataidentifier/quicktimemetadatacamerafocallength35mmequivalent'


def atoms(stream,start,end):
    pos=start
    while pos<end:
        if end-pos<8:raise ValueError('Truncated QuickTime atom header')
        stream.seek(pos);size,kind=struct.unpack('>I4s',stream.read(8));header=8
        if size==1:
            if end-pos<16:raise ValueError('Truncated extended atom')
            size=struct.unpack('>Q',stream.read(8))[0];header=16
        elif size==0:size=end-pos
        if size<header or pos+size>end:raise ValueError('Invalid QuickTime atom size')
        yield kind,pos+header,pos+size
        pos+=size


def metadata_box(stream,start,end,path):
    stream.seek(start);first=stream.read(4)
    # ISO meta is a FullBox; legacy QuickTime meta starts directly with hdlr.
    offset=4 if first==b'\0\0\0\0' else 0
    children=list(atoms(stream,start+offset,end));keys={};items=[]
    for kind,a,b in children:
        if kind!=b'keys':continue
        stream.seek(a);header=stream.read(8)
        if len(header)!=8 or b-a<8:raise ValueError('Truncated metadata keys')
        count=struct.unpack('>I',header[4:])[0];pos=a+8
        if count>(b-pos)//8:raise ValueError('Invalid metadata key count')
        for i in range(1,count+1):
            stream.seek(pos);size,namespace=struct.unpack('>I4s',stream.read(8))
            if size<8 or pos+size>b:raise ValueError('Invalid metadata key size')
            key=stream.read(size-8).decode('utf-8','replace')
            if namespace==b'mdta' and key in ALLOWED:keys[i]=key
            pos+=size
    for kind,a,b in children:
        if kind!=b'ilst':continue
        for index,c,d in atoms(stream,a,b):
            number=struct.unpack('>I',index)[0]
            if number not in keys:continue
            for dtype,e,f in atoms(stream,c,d):
                if dtype!=b'data':continue
                stream.seek(e);header=stream.read(8)
                if len(header)!=8 or f-e<8:raise ValueError('Truncated metadata data item')
                datatype=struct.unpack('>I',header[:4])[0]&0xffffff
                if datatype!=1:continue  # Do not guess unknown binary encodings.
                if f-e>65536:raise ValueError('Unreasonably large camera metadata text')
                value=stream.read(f-e-8).decode('utf-8').rstrip('\0')
                items.append(dict(key=keys[number],value=value,container=path,data_type='UTF8'))
    return items


def read_camera_metadata(path):
    rows=[]
    with Path(path).open('rb') as stream:
        def walk(start,end,prefix,depth=0):
            if depth>12:raise ValueError('Unexpectedly deep QuickTime container')
            counts={}
            for kind,a,b in atoms(stream,start,end):
                index=counts.get(kind,0);counts[kind]=index+1
                label=prefix+'/'+kind.decode('ascii','replace')+f'[{index}]'
                if kind==b'meta':rows.extend(metadata_box(stream,a,b,label))
                elif kind in CONTAINERS:walk(a,b,label,depth+1)
        walk(0,Path(path).stat().st_size,'')
    return rows


def declared_device_check(metadata,declaration):
    """Compare a user declaration without turning absent metadata into evidence.

    Zoom labels and capture-mode answers are not measured pixel calibration.
    In particular, disabling an optional stabilization mode does not establish
    that no built-in stabilization or lens correction was applied.
    """
    expected=declaration.get('device_model')
    if not expected:return dict(status='not_declared',metadata_models=[])
    models=sorted({row['value'] for row in metadata if row['key']==PREFIX+'model'})
    if not models:return dict(status='metadata_unavailable',metadata_models=[])
    normalize=lambda value:''.join(str(value).casefold().split())
    matches=all(normalize(value)==normalize(expected) for value in models)
    return dict(status='consistent' if matches else 'conflict',metadata_models=models)


def audit(request,output):
    cfg=read_json(request);output.mkdir(parents=True,exist_ok=False);rows=[]
    declaration=cfg.get('camera_audit',{}).get('capture_declaration')
    for v in cfg['videos']:
        row=dict(episode=v['id'],source_video=str(Path(v['path']).resolve()),source_sha256=sha256(v['path']),
            metadata=read_camera_metadata(v['path']))
        if declaration is not None:row['declared_device_check']=declared_device_check(row['metadata'],declaration)
        rows.append(row);print(v['id'],row['metadata'],flush=True)
    write_json(output/'review.json',dict(schema='ego_sim.video_camera_metadata.v1',rows=rows,
        audit_only=True,poses_fitted=False,automatic_gates_passed=False,visual_review_required=False,
        pixel_intrinsics_calibrated=False,metadata_specification=FOCAL_SPEC,
        capture_declaration=declaration,metric_scale_measured=False,
        limitations=['Equivalent focal length alone does not establish the active sensor crop or stabilization transform.',
            'This reader reports allowlisted static UTF-8 camera metadata; it does not decode proprietary timed sensor records.',
            'Capture declarations are user statements; matching a device model does not independently verify zoom, stabilization, crop or metric dimensions.',
            'No camera, hand, object pose, scale or intrinsic matrix was fitted or modified.']))
