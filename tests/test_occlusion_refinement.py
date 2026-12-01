import numpy as np

from ego_sim.occlusion_refinement import image_prompts,choose_mask


def test_prompts_preserve_pixel_transform_and_never_call_target_hand():
    joints=np.tile([20.,20.,1.],(21,1));joints[0]=[30.,20.,1.]
    target=np.zeros((100,100),bool);target[35:45,35:45]=True
    transform=np.diag([2.,2.,1.])
    points,labels,box=image_prompts(joints,np.eye(3),transform,[5,5,40,40],target)
    # Four predicted MCPs lie on the target and are excluded, wrist remains.
    np.testing.assert_array_equal(points[labels==1],[[60,40]])
    np.testing.assert_allclose(box,[10,10,80,80])
    assert (labels==0).any()


def test_hand_selection_rejects_background_flood_and_keeps_target_untouched():
    target=np.zeros((100,100),bool);target[45:55,45:55]=True
    hand=np.zeros_like(target);hand[35:65,55:75]=True
    flood=np.ones_like(target)
    points=np.array([[60,50],[62,55],[10,10],[90,90],[50,50]],dtype=float)
    labels=np.array([1,1,0,0,0]);box=np.array([30,25,80,80])
    before=target.copy();selected,report=choose_mask(np.stack([flood,hand]).astype('float32'),[.99,.8],points,labels,box,target)
    assert report['supported'] and not (selected&target).any()
    np.testing.assert_array_equal(target,before)
    np.testing.assert_array_equal(selected,hand)
