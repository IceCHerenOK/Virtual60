"""Historical algorithm excerpt; private artifact loaders and launchers excluded."""
import torch as t

def excluded_products(g):
    """Product along axis zero excluding each index, even if an entry vanishes."""
    parts=g.unbind()
    left=[parts[0]]
    for v in parts[1:-1]:
        left.append(left[-1]*v)
    right=parts[-1]
    out=[left[-1]]
    for i in range(len(parts)-2,0,-1):
        out.append(left[i-1]*right)
        right=right*parts[i]
    out.append(right)
    return t.stack(out[::-1])


def contract(x,m,diag=False):
    """x [batch,n,d], m [r,n,d,d]. Normalization cancels R and d powers."""
    r,n,d,d0=m.shape
    b=x.shape[0]
    assert n>=2 and d==d0 and x.shape==(b,n,d)
    a=m.permute(1,3,0,2).reshape(n,d,r*d)
    v=t.bmm(x.transpose(0,1),a).reshape(n,b,r,d)
    if diag:
        vv=v.square()
        z=(vv*excluded_products(vv.mean(-1,keepdim=True))).sum(2)
    else:
        g=(v@v.transpose(2,3))*(1./d)
        z=(v*(excluded_products(g)@v)).sum(2)
    return (d*z/z.sum(-1,keepdim=True)-1).transpose(0,1)
