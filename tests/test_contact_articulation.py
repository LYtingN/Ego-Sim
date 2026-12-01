from pathlib import Path

import numpy as np
import pytest

from ego_sim.contact_articulation import rotation_matrix, mano_world


def test_zero_rotation_has_correct_finite_gradient():
    import torch
    x=torch.zeros((2,3),requires_grad=True)
    R=rotation_matrix(x)
    torch.testing.assert_close(R,torch.eye(3).repeat(2,1,1))
    R[:,2,1].sum().backward()
    torch.testing.assert_close(x.grad,torch.tensor([[1.,0,0],[1.,0,0]]))
    from scipy.spatial.transform import Rotation
    v=torch.tensor([[.3,-.2,.5]],dtype=torch.float64)
    np.testing.assert_allclose(rotation_matrix(v).numpy(),Rotation.from_rotvec(v.numpy()).as_matrix(),atol=1e-12)


@pytest.mark.parametrize('side',[0,1])
def test_mano_world_gradient_and_wrist_origin(side):
    import torch
    smplx=pytest.importorskip('smplx')
    path=Path('models/mano/MANO_RIGHT.pkl')
    if not path.exists():pytest.skip('Licensed MANO asset not installed')
    torch.set_num_threads(2)
    layer=smplx.MANOLayer(str(path.parent),is_rhand=True,use_pca=False).eval()
    angles=torch.zeros((1,16,3),requires_grad=True)
    wrists=torch.tensor([[.2,-.1,.8]])
    def forward(x):return mano_world(layer,rotation_matrix(x),torch.zeros((1,10)),wrists,.8,side)
    joints,vertices=forward(angles)
    torch.testing.assert_close(joints[:,0],wrists)
    # Independent finite difference through MANO validates the optimizer gradient.
    loss=(vertices[0,320]**2).sum();loss.backward()
    assert torch.isfinite(angles.grad).all()
    k=np.unravel_index(int(angles.grad.abs().argmax()),angles.shape)
    delta=torch.zeros_like(angles);delta[k]=1e-3
    plus=forward(angles.detach()+delta)[1][0,320].square().sum()
    minus=forward(angles.detach()-delta)[1][0,320].square().sum()
    assert float(angles.grad[k])==pytest.approx(float((plus-minus)/.002),abs=1e-4,rel=.03)

