import struct
import json
import pytest
from ego_sim.video_camera_metadata import read_camera_metadata,declared_device_check,audit


def atom(kind,payload):return struct.pack('>I4s',8+len(payload),kind)+payload


@pytest.mark.parametrize('full_box',[True,False])
def test_track_metadata_is_decoded_without_leaking_location(tmp_path,full_box):
    keys=['com.apple.quicktime.camera.focal_length.35mm_equivalent','com.apple.quicktime.location.ISO6709']
    table=b'\0'*4+struct.pack('>I',len(keys))
    for key in keys:table+=struct.pack('>I4s',8+len(key),b'mdta')+key.encode()
    items=b''
    for i,text in enumerate(['26mm','PRIVATE_LOCATION'],1):
        items+=atom(struct.pack('>I',i),atom(b'data',struct.pack('>II',1,0)+text.encode()))
    meta=(b'\0'*4 if full_box else b'')+atom(b'keys',table)+atom(b'ilst',items)
    path=tmp_path/'video.mov';path.write_bytes(atom(b'ftyp',b'qt  ')+atom(b'mdat',b'\0'*128)+atom(b'moov',atom(b'trak',atom(b'meta',meta))))
    rows=read_camera_metadata(path)
    assert len(rows)==1 and rows[0]['value']=='26mm' and 'trak' in rows[0]['container']
    assert 'PRIVATE_LOCATION' not in str(rows)


def test_corrupt_atom_lengths_are_rejected(tmp_path):
    path=tmp_path/'broken.mov';path.write_bytes(struct.pack('>I4s',999,b'moov'))
    with pytest.raises(ValueError,match='atom size'):read_camera_metadata(path)


def test_capture_declaration_distinguishes_agreement_conflict_and_missing_metadata():
    reported={'device_model':'iPhone17','zoom_label':0.5,'action_or_enhanced_stabilization':False,'post_crop':False}
    meta=[{'key':'com.apple.quicktime.model','value':'iPhone 17'}]
    assert declared_device_check(meta,reported)['status']=='consistent'
    assert declared_device_check([],reported)['status']=='metadata_unavailable'
    assert declared_device_check(meta,{'device_model':'another device'})['status']=='conflict'
    assert declared_device_check(meta,{})['status']=='not_declared'
    # A present but conflicting second model must not be hidden by a matching one.
    assert declared_device_check(meta+[{'key':'com.apple.quicktime.model','value':'another device'}],reported)['status']=='conflict'


def test_capture_declaration_does_not_certify_calibration_or_scale(tmp_path):
    video=tmp_path/'video.mov';video.write_bytes(atom(b'ftyp',b'qt  '))
    declaration={'device_model':'iPhone17','zoom_label':0.5,'action_or_enhanced_stabilization':False,
                 'post_crop':False,'measured_dimensions':None,'source':'user statement'}
    request=tmp_path/'request.json';request.write_text(json.dumps({'videos':[{'id':'one','path':str(video)}],
        'camera_audit':{'metadata_only':True,'capture_declaration':declaration}}))
    output=tmp_path/'output';audit(request,output)
    report=json.loads((output/'review.json').read_text())
    assert report['capture_declaration']==declaration
    assert report['rows'][0]['declared_device_check']['status']=='metadata_unavailable'
    assert report['audit_only'] and not report['poses_fitted']
    assert not report['pixel_intrinsics_calibrated'] and not report['metric_scale_measured']
    assert not report['automatic_gates_passed']
    assert [p.name for p in output.iterdir()]==['review.json']
