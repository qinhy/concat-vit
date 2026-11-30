from dataclasses import asdict
import pytest
import torch
from torch import nn
from concat_vit import ConcatViT, ViTConfig, FusedMerge, fuse_model
from concat_vit.train import load_checkpoint, main
from concat_vit.fusion import main as fuse_cli


@pytest.mark.parametrize('residual', ['add', 'concat', 'fused'])
@pytest.mark.parametrize('norm', ['layernorm', 'dyt', 'harddyt'])
@pytest.mark.parametrize('ratio', [1, 1.5, 2])
def test_fuse_eval_equivalence(residual, norm, ratio):
    # Random trained-like merge weights (not just identity initializations).
    m = ConcatViT(ViTConfig(dim=32, depth=2, pos_dim=8, residual=residual,
                            norm=norm, mlp_ratio=ratio, merge_init='random', dropout=.1)).double().eval()
    f = fuse_model(m)
    x = torch.randn(2,1,28,28,dtype=torch.float64)
    with torch.no_grad():
        torch.testing.assert_close(m(x),f(x),rtol=1e-9,atol=1e-10)
    assert not f.training
    assert f.config.residual == 'fused'
    assert next(m.parameters()).data_ptr() != next(f.parameters()).data_ptr()


@pytest.mark.parametrize('ratio,count', [(1,533770),(1.5,599562),(2,665354)])
def test_default_counts(ratio,count):
    m=ConcatViT(ViTConfig(mlp_ratio=ratio))
    assert sum(p.numel() for p in m.parameters()) == count
    assert sum(isinstance(l, nn.Linear) for l in m.modules()) == 18
    for b in m.blocks:
        assert b.attn.proj is None
        assert b.merge2.proj.in_features == 128+int(128*ratio)


@pytest.mark.parametrize('mode,count', [('add',534282),('concat',797450)])
def test_legacy_counts(mode,count):
    assert sum(p.numel() for p in ConcatViT(ViTConfig(residual=mode)).parameters())==count


@pytest.mark.parametrize('init', ['residual','identity','random'])
def test_fused_init(init):
    m=FusedMerge(32,64,init)
    x,h=torch.randn(2,3,32),torch.randn(2,3,64)
    if init!='random':
        torch.testing.assert_close(m.proj.weight[:,:32], torch.eye(32),rtol=0,atol=0)
    if init=='identity':
        torch.testing.assert_close(m(x,h),x)
    elif init=='residual':
        torch.testing.assert_close(m(x,h),x+nn.functional.linear(h,m.proj.weight[:,32:],m.proj.bias))


def test_old_checkpoint_and_fuse_cli(tmp_path):
    m=ConcatViT(ViTConfig(dim=32,depth=1,pos_dim=8,residual='concat')).eval()
    src=tmp_path/'old.pt'; dst=tmp_path/'fused.pt'
    torch.save({'config':asdict(m.config),'model':m.state_dict(),'dataset':'mnist'},src)
    fuse_cli(['--checkpoint',str(src),'--out',str(dst)])
    f,_=load_checkpoint(dst); f.eval()
    x=torch.randn(2,1,28,28)
    torch.testing.assert_close(m(x),f(x),rtol=1e-5,atol=1e-6)
    assert f.config.residual=='fused'


def test_fused_finetune(tmp_path):
    m=ConcatViT(ViTConfig(dim=32,depth=1,pos_dim=8,residual='concat',num_classes=2))
    src=tmp_path/'old.pt'
    torch.save({'config':asdict(m.config),'model':m.state_dict()},src)
    result=main(['--dataset','synthetic','--epochs','1','--dim','32','--depth','1','--pos-dim','8',
                 '--batch-size','32','--threads','1','--init-from',str(src),'--out',str(tmp_path/'run')])
    assert result['config']['residual']=='fused'
    assert result['test']['samples']==32


def test_deep_fused_gradients():
    m=ConcatViT(ViTConfig(dim=32,depth=12,pos_dim=8,mlp_ratio=1))
    m(torch.randn(2,1,28,28)).square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
