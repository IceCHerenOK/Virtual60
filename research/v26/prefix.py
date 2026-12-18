"""O(n) exact selected coordinate by streamed prefix/moment, no dense inputs."""
def point(n,a,b,patch=None):
    if type(n) is not int or n<1 or n&(n-1):
        raise ValueError('n must be a positive dyadic size')
    if type(a) is not int or type(b) is not int or not (0<=a<n and 0<=b<n):
        raise ValueError('invalid output coordinate')
    if patch is not None:
        if len(patch)!=3 or any(type(x) is not int for x in patch) or not (0<=patch[0]<n and 0<=patch[1]<n):
            raise ValueError('invalid sparse patch')
        pi,pj,delta=patch
        term=delta*(-1 if (b&pj).bit_count()&1 else 1)
    else:
        pi=-1
        term=0
    P=0;Q=0;out=0
    for i in range(n):
        h=-1 if (b&i).bit_count()&1 else 1
        P+=h
        Q+=i*h
        value=(i+1)*P-Q
        if i==pi:
            value+=term
        if (a&i).bit_count()&1:
            out-=value
        else:
            out+=value
    return out
