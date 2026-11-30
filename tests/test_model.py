from dataclasses import replace
import pytest
import torch
from concat_vit import ConcatViT, ViTConfig, ConcatMerge
from concat_vit.train import main, load_checkpoint

torch.set_num_threads(1)

@pytest.mark.parametrize('residual', ['add','concat','fused'])
@pytest.mark.parametrize('position', ['add','concat','concat_project'])
@pytest.mark.parametrize('norm', ['layernorm','dyt','harddyt'])
def test_forward_backward(residual, position, norm):
    c = ViTConfig(dim=32, depth=2, heads=4, pos_dim=8, residual=residual, position=position, norm=norm)
    m = ConcatViT(c)
    x = torch.randn(2,1,28,28)
    assert m.embed(x).shape == (2,50,32)
    y = m(x)
    assert y.shape == (2,10)
    y.square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())

@pytest.mark.parametrize('init', ['residual','identity'])
def test_merge_init(init):
    x, y = torch.randn(2,5,128), torch.randn(2,5,128)
    m = ConcatMerge(128,init)
    torch.testing.assert_close(m(x,y), x+y if init=='residual' else x)


def test_full_default_dimensions():
    m = ConcatViT()
    assert m.pos_fusion is None
    assert m.patch.weight.shape == (112,16)
    assert m.cls.shape == (1,1,112)
    assert m.pos.shape == (1,50,16)
    for block in m.blocks:
        assert block.merge1.proj.weight.shape == (128,256)
        assert block.merge2.proj.weight.shape == (128,384)
        assert block.attn.proj is None
        assert len(block.ffn) == 3
    assert m(torch.randn(1,1,28,28)).shape == (1,10)


def test_additive_equivalence_at_init():
    c = ViTConfig(dim=32,depth=2,heads=4,position='add',residual='concat')
    a = ConcatViT(replace(c,residual='add')).eval()
    b = ConcatViT(c).eval()
    missing, unexpected = b.load_state_dict(a.state_dict(),strict=False)
    assert len(missing)==8 and not unexpected
    x = torch.randn(2,1,28,28)
    with torch.no_grad():
        torch.testing.assert_close(a(x),b(x),atol=1e-6,rtol=1e-5)


def test_position_affects_output():
    m = ConcatViT(ViTConfig(dim=32,depth=1,pos_dim=8)).eval()
    x = torch.zeros(1,1,28,28)
    with torch.no_grad():
        y = m.embed(x)
        m.pos[:,1].add_(1)
        z = m.embed(x)
    assert not torch.equal(y[:,1],z[:,1])
    torch.testing.assert_close(y[:,2:],z[:,2:])


def test_cifar_shape():
    m = ConcatViT(ViTConfig(image_size=32,in_channels=3,dim=32,depth=1))
    assert m.embed(torch.randn(2,3,32,32)).shape==(2,65,32)


def test_invalid_config():
    with pytest.raises(ValueError): ViTConfig(dim=31,heads=4)
    with pytest.raises(ValueError): ViTConfig(position='concat',pos_dim=128)


def test_training_checkpoint(tmp_path):
    r=main(['--dataset','synthetic','--epochs','2','--dim','32','--depth','1','--pos-dim','8','--batch-size','32','--threads','1','--out',str(tmp_path)])
    assert r['test']['samples']==32
    assert (tmp_path/'history.json').exists()
    m, ckpt=load_checkpoint(tmp_path/'best.pt')
    assert m(torch.randn(1,1,28,28)).shape==(1,2)
    assert ckpt['validation']['accuracy']==r['validation_best']


@pytest.mark.parametrize('channels,size', [(1,28),(3,32)])
def test_patch_order(channels, size):
    c = ViTConfig(in_channels=channels, image_size=size, dim=32, depth=1)
    m = ConcatViT(c)
    x = torch.arange(2*channels*size*size).reshape(2,channels,size,size).float()
    expected = torch.stack([x[:,:,i:i+4,j:j+4].reshape(2,-1)
                            for i in range(0,size,4) for j in range(0,size,4)], dim=1)
    torch.testing.assert_close(m.patchify(x), expected, rtol=0, atol=0)
    assert isinstance(m.patch, torch.nn.Linear)
    assert m.patch.in_features == channels*16


def test_patch_projection_reference():
    c = ViTConfig(in_channels=3,image_size=8,dim=32,depth=1)
    m = ConcatViT(c)
    x = torch.randn(2,3,8,8)
    w = m.patch.weight.reshape(m.patch.out_features,3,4,4)
    expected = torch.stack([torch.einsum('bchw,ochw->bo',x[:,:,i:i+4,j:j+4],w)+m.patch.bias
                            for i in range(0,8,4) for j in range(0,8,4)],dim=1)
    torch.testing.assert_close(m.patch(m.patchify(x)),expected)


def test_legacy_checkpoint(tmp_path):
    from dataclasses import asdict
    c = ViTConfig(in_channels=3,image_size=32,dim=32,depth=1)
    m = ConcatViT(c).eval()
    state = m.state_dict()
    state['patch.weight'] = state['patch.weight'].reshape(m.patch.out_features,3,4,4)
    path = tmp_path/'legacy.pt'
    torch.save({'config':asdict(c),'model':state},path)
    restored, ckpt = load_checkpoint(path)
    restored.eval()
    assert restored.patch.weight.ndim == ckpt['model']['patch.weight'].ndim == 2
    x = torch.randn(2,3,32,32)
    with torch.no_grad():
        torch.testing.assert_close(restored(x),m(x),rtol=0,atol=0)


def test_no_convolution_ops():
    m = ConcatViT(ViTConfig(dim=32,depth=1,pos_dim=8))
    assert not any(isinstance(layer, (torch.nn.Conv1d,torch.nn.Conv2d,torch.nn.Conv3d,
                                        torch.nn.ConvTranspose1d,torch.nn.ConvTranspose2d,torch.nn.ConvTranspose3d))
                   for layer in m.modules())
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
        m(torch.randn(2,1,28,28)).square().mean().backward()
    names = [e.key.lower() for e in prof.key_averages()]
    assert not any('conv' in n or 'im2col' in n or 'unfold' in n for n in names), names


def test_direct_concat_preserves_content_and_position():
    m = ConcatViT().eval()
    x = torch.randn(2,1,28,28)
    with torch.no_grad():
        content = torch.cat((m.cls.expand(2,-1,-1),m.patch(m.patchify(x))),dim=1)
        embedded = m.embed(x)
    assert embedded.shape == (2,50,128)
    torch.testing.assert_close(embedded[..., :112],content,rtol=0,atol=0)
    torch.testing.assert_close(embedded[...,112:],m.pos.expand(2,-1,-1),rtol=0,atol=0)
    assert sum(isinstance(layer,torch.nn.Linear) for layer in m.modules()) == 18
    assert sum(p.numel() for p in m.parameters()) == 665354
