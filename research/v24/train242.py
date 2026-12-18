"""Historical algorithm excerpt; private artifact loaders and launchers excluded."""
import torch as t

VARIANTS=('original','adaptive','activation','both')


class SharedRows(t.autograd.Function):
    @staticmethod
    def forward(ctx,b,idx):
        g,k,w=b.shape
        ctx.save_for_backward(idx)
        ctx.shape=b.shape
        return b.reshape(g*k,w).index_select(0,idx).view(-1,g*w)
    @staticmethod
    def backward(ctx,grad):
        idx,=ctx.saved_tensors
        g,k,w=ctx.shape
        # Add each occurrence to its actual trainable group.
        out=grad.new_zeros((g*k,w))
        out.index_add_(0,idx,grad.reshape(-1,w))
        return out.view(ctx.shape),None


def validate(device):
    t.manual_seed(240)
    b=t.randn(6,256,16,device=device,requires_grad=True)
    codes=t.randint(0,256,(257,6),device=device)
    axis=t.arange(6,device=device)
    ref=b[axis,codes].reshape(257,96)
    idx=(codes+axis*256).flatten().int()
    cand=SharedRows.apply(b,idx)
    t.testing.assert_close(cand,ref,rtol=0,atol=0)
    v=t.randn_like(cand)
    x=t.autograd.grad(ref,b,v)[0]
    y=t.autograd.grad(cand,b,v)[0]
    t.testing.assert_close(x,y,rtol=2e-6,atol=1e-6)
    return float((x-y).abs().max())
