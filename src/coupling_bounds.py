"""Dependence-robust outer intervals over empirical row marginals."""
from rank_audit import read, np, stdrank, rank_expect, rho, Path, json
from scipy.optimize import linear_sum_assignment
import itertools

def outer(y,X):
    n,k=X.shape
    B=np.sqrt(n*(n*n-1)/12);u=stdrank(y)
    W=(u[:,None]-u[None,:])/(2*B)
    lo=hi=0.;pairs=0;total=0
    for i in range(n):
        a=np.sort(X[i])
        for j in range(i):
            b=np.sort(X[j]);S=np.sign(a[:,None]-b[None,:])
            # Intersection of multisets is the maximum attainable tie probability times K.
            if np.any(S==0):
                _,ii=np.unique(np.concatenate([a,b]),return_inverse=True)
                pairs+=np.minimum(np.bincount(ii[:k],minlength=2*k),np.bincount(ii[k:],minlength=2*k)).sum()
            if W[i,j]==0:continue
            mins=S[linear_sum_assignment(S)].sum()/k
            maxs=S[linear_sum_assignment(S,maximize=True)].sum()/k
            z=[W[i,j]*mins,W[i,j]*maxs]
            lo+=min(z);hi+=max(z);total+=1
    tie=2*int(pairs)/(k*n*(n-1))
    return dict(normalized=[float(lo),float(hi)],tie=float(tie),
                spearman=[max(-1.,float(lo-tie)),min(1.,float(hi+tie))],nonzero=int(total))
def main():
    # Independent enumeration of synchronizations of 3 rows by 3 columns.
    rng=np.random.RandomState(593)
    for t in range(20):
        x=rng.randint(4,size=(3,3)).astype(float)
        y=np.array([0.,1.,float(1+t%2)])
        z=outer(y,x)
        for p,q in itertools.product(itertools.permutations(range(3)),repeat=2):
            v=np.stack([x[0],x[1,list(p)],x[2,list(q)]])
            r=np.mean([rho(y,t)for t in v.T])
            assert z['spearman'][0]-1e-10<=r<=z['spearman'][1]+1e-10
    results={}
    for m in ['npn','all','control_smiles_aug','control_duplicate','control_noise','7x_augment']:
        y,f,_=read(m)
        x=f[:,1:];z=outer(y,x)
        l,h=z['spearman']
        c=rho(y,f[:,0]);avg=rho(y,x.mean(1))
        ind=rank_expect(y,x)[0]
        sync=float(np.mean(stdrank(x.T)@stdrank(y)))
        assert all(l-1e-9<=v<=h+1e-9 for v in [ind,sync])
        z.update(canonical=c,ensemble=avg,canonical_minus_ceiling=c-h,ensemble_minus_ceiling=avg-h)
        print(m,'canonical',round(c,6),'ensemble',round(avg,6),'outer',l,h,'tie',z['tie'])
        results[m]=z
    Path('coupling_bounds.json').write_text(json.dumps(results,indent=2)+'\n')
if __name__=='__main__':main()
