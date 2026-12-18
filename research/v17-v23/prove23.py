"""Exhaustive numerical audit of one V23 output and one row, bounded CPU RAM.

Reconstruct submatrices of 2 or 3 consecutive axes, never the training V,
then enumerate a billion entries in blocks of 128 by 32768. FP64 throughout.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
from runtime23 import Model,BASE,ALPHABET,operator_stats
import numpy as np
import json,math,time,functools

def kron(a):return functools.reduce(np.kron,a)
def half_apply(m,x):
    a=kron(m[:3])@kron(x[:3])
    b=kron(m[3:])@kron(x[3:])
    return np.kron(a,b)

def exhaustive(model,context,block=128):
    m=model.M
    plan=model.plan
    n=8**5
    assert n%block==0 and plan.rows==n*n
    x=1+model.hidden(context).reshape(10,8)
    start=time.perf_counter()
    left=np.stack([half_apply(a[:5],x[:5]) for a in m],1)
    right=np.stack([half_apply(a[5:],x[5:]) for a in m],0)
    rows=np.zeros(n)
    cols=np.zeros(n)
    buf=np.empty((block,n),dtype=np.float64)
    count=0
    for i in range(0,n,block):
        np.matmul(left[i:i+block],right,out=buf)
        if i==0:first=float(buf[0,0]/4)
        if i+block==n:last=float(buf[-1,-1]/4)
        np.square(buf,out=buf)
        rows[i:i+block]=buf.sum(axis=1)/16
        cols+=buf.sum(axis=0)/16
        count+=buf.size
    assert count==plan.rows
    norm=math.fsum(rows)
    assert norm>0
    pool=np.stack([8*np.moveaxis(mass.reshape((8,)*5),j,0).reshape(8,-1).sum(axis=1)/norm-1
                   for mass in (rows,cols) for j in range(5)])
    elapsed=time.perf_counter()-start
    # An additional independent dense dot product for the first row of W.
    # This time the tile contains actual weights, not output amplitudes.
    start=time.perf_counter()
    a=np.stack([kron(term[:5,0,:]) for term in m],1)
    b=np.stack([kron(term[5:,0,:]) for term in m],0)
    xl=kron(x[:5])
    xr=kron(x[5:])
    partial=[]
    row_count=0
    for i in range(0,n,block):
        np.matmul(a[i:i+block],b,out=buf)
        buf*=xl[i:i+block,None]
        buf*=xr[None,:]
        partial.append(float(buf.sum()/4))
        row_count+=buf.size
    direct=math.fsum(partial)
    row_s=time.perf_counter()-start
    assert row_count==plan.rows
    ref=plan.apply(m,x)
    exact=plan.norm2(ref)
    error=float(np.max(np.abs(pool-plan.pool(ref))))
    np.testing.assert_allclose([direct,first,last,norm],[plan.y_at(ref,0)]*2+[plan.y_at(ref,n*n-1),exact],atol=1e-10,rtol=1e-10)
    np.testing.assert_allclose(pool,plan.pool(ref),atol=1e-10,rtol=1e-10)
    op=operator_stats(m)
    np.testing.assert_allclose(plan.inner(m,m),op['frobenius_squared'],rtol=1e-13)
    result=dict(sha=model.sha,context=context,operator=op,enumerated_outputs=count,
        enumerated_weights_single_row=row_count,tile_bytes=buf.nbytes,
        streamed_norm2=norm,contracted_norm2=exact,norm_relative_error=abs(norm-exact)/norm,
        pool_max_abs=error,first_ordinary_matvec=direct,first_output=first,
        first_contracted=plan.y_at(ref,0),last_output=last,output_seconds=elapsed,row_seconds=row_s)
    return result

def perturb(model,context,branch=0,axis=0,row=0,col=0):
    assert np.count_nonzero(model.M)==model.M.size
    p=model.plan
    address=(row*p.rows+col)*8**(9-axis)
    original=model.plan.at(model.M,address)
    before=model.predict(context)
    delta=np.zeros_like(model.M[branch])
    delta[:]=model.M[branch]
    delta[axis]=0
    delta[axis,row,col]=1
    expect_change=np.prod(np.sum(delta**2,axis=(1,2)))/16
    m=model.M.copy()
    try:
        model.M[branch,axis,row,col]+=1
        changed=p.at(model.M,address)
        after=model.predict(context)
        actual_change=p.inner(model.M,model.M)+p.inner(m,m)-2*p.inner(m,model.M)
        np.testing.assert_allclose(actual_change,expect_change,rtol=1e-10)
        other=(address+8**(9-axis))%p.entries
        assert p.at(m,other)==p.at(model.M,other)
        assert original!=changed and np.any(before!=after)
    finally:model.M[:]=m
    return dict(parameter=[branch,axis,row,col],delta=1,address=address,before=original,after=changed,
                affected_positions_in_real_arithmetic=8**18,frobenius_delta_squared=actual_change,
                expected_frobenius_delta_squared=expect_change,unchanged_address=other,
                top_symbol=ALPHABET[before.argmax()],probability_before=float(before.max()),
                probability_after=float(after[before.argmax()]),total_variation=float(abs(before-after).sum()/2))

if __name__=='__main__':
    model=Model()
    context='To be, or'
    result=exhaustive(model,context)
    result['one_parameter']=perturb(model,context)
    text=json.dumps(result,indent=2,allow_nan=False)
    (BASE/'main'/'billion.json').write_text(text)
    print(text)
