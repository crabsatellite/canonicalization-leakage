"""Independent finite pair enumeration, variance, and object resampling.
Run after rank_audit.py; every sampled row retains the entire prediction vector.
"""
from rank_audit import read, rho, stdrank, np, Path, json, rank_expect
from scipy.stats import rankdata
import itertools

def pairwise(y,X):
    n,k=X.shape
    mu=np.zeros((n,n)); within=np.zeros_like(mu); tie=np.zeros_like(mu)
    projection=np.zeros_like(X,dtype=float)
    B=np.sqrt(n*(n*n-1)/12.)
    u=stdrank(y)
    W=(u[:,None]-u[None,:])/(2*B)
    # Direct K-by-K comparisons (independent of the searchsorted implementation).
    for j in range(n):
        sign=np.sign(X[:,:,None]-X[j,None,:])
        cond=sign.mean(2)
        mu[:,j]=cond.mean(1)
        within[:,j]=cond.var(1)
        tie[:,j]=(sign==0).mean((1,2))
        projection+=W[:,j,None]*(cond-mu[:,j,None])
    assert np.allclose(mu,-mu.T,atol=1e-13,rtol=0)
    mu=(mu-mu.T)*.5
    v1=projection.var(1).sum()
    v2=np.triu(W**2*(1-tie-mu**2-within-within.T),1).sum()
    assert min(v1,v2)>-1e-12
    return float((W*mu).sum()*.5),float(v1),float(v2),mu

def exhaustive():
    rng=np.random.RandomState(25008)
    for n in range(2,7):
        for trial in range(12):
            x=rng.randint(5,size=(n,3));y=np.arange(n)%2
            m,v1,v2,_=pairwise(y,x)
            z=x[np.arange(n),np.array(list(itertools.product(range(3),repeat=n)))]
            ranks=rankdata(z,axis=1)
            h=(ranks-(n+1)/2.)@stdrank(y)/np.sqrt(n*(n*n-1)/12)
            assert abs(h.mean()-m)<1e-12 and abs(h.var()-v1-v2)<1e-12
    # Two panels with the same row marginals but different synchronizations.
    y=np.array([0,1]);a=np.array([[0,3],[1,4]]);b=np.array([[0,3],[4,1]])
    assert all(abs(pairwise(y,x)[0]-.5)<1e-12 for x in [a,b])
    assert abs(np.mean([rho(y,u) for u in a.T])-1)<1e-12
    assert abs(np.mean([rho(y,u) for u in b.T]))<1e-12
    print('brute variance cases',60)

def bootstrap_functional(c,Y,M):
    # Conditional expected tie-normalized rank product in a row bootstrap.
    # c[l,i] is the multiplicity of original object i in row sample l.
    # Two copies of a row draw independently from its empirical support.
    n=c.shape[1]
    ymid=(c@Y.T)*.5
    num=(ymid*c*(c@M.T)).sum(1)*.5
    denom=np.sqrt((ymid**2*c).sum(1)*n*(n*n-1)/12.)
    return num/denom

def main():
    exhaustive()
    models=['npn','all','control_duplicate','control_noise','control_smiles_aug','1x_augment','3x_augment','7x_augment']
    out={};matrix={};original={}
    for m in models:
        y,F,idx=read(m)
        if m=='all':reference=(idx,y)
        if m!='npn':assert all(np.array_equal(x,z)for x,z in zip((idx,y),reference))
        original[m]=F
        X=F[:,1:];h,rad=rank_expect(y,X)
        mean_val,v1,v2,M=pairwise(y,X)
        assert abs(h-mean_val)<1e-11
        rr=dict(mean=mean_val,main=v1,interaction=v2,sd=float(np.sqrt(v1+v2)),sd_radius=float(np.sqrt(rad)),tie_mean_radius=rad)
        matrix[m]=M;out[m]=rr
        print(m,'mean',round(mean_val,7),'sd',round(rr['sd'],7),'SD radius',round(rr['sd_radius'],7),'fraction',round(v1/(v1+v2),6))
    print('Aug canonical equal',np.array_equal(original['1x_augment'][:,0],original['control_smiles_aug'][:,0]),'arrays equal',np.array_equal(original['1x_augment'],original['control_smiles_aug']))
    out['control_same_canonical']=bool(np.array_equal(original['1x_augment'][:,0],original['control_smiles_aug'][:,0]))
    y=reference[1]
    c=np.random.RandomState(729541).multinomial(500,np.full(500,1/500),size=8192).astype(float)
    Y=np.sign(y[:,None]-y[None,:])
    estimates={}
    u=np.ones((1,500))
    for m in models[1:]:
        A=original[m]
        estimates[m]={}
        for col,Z in [('ind',matrix[m]),('canonical',A[:,0]),('ensemble30',A[:,1:].mean(1))]:
            if Z.ndim==1:Z=np.sign(Z[:,None]-Z[None,:])
            val=float(bootstrap_functional(u,Y,Z)[0])
            if col=='ind':assert abs(val-out[m]['mean'])<1e-10
            estimates[m][col]=(val,bootstrap_functional(c,Y,Z))
    out['paired']={}
    for x,z in [('control_smiles_aug','control_duplicate'),('control_smiles_aug','control_noise'),('7x_augment','all')]:
        stats={}
        for col in ['ind','canonical','ensemble30']:
            a,b=estimates[x][col];d,e=estimates[z][col]
            stats[col]=[float(a-d),*np.quantile(b-e,[.025,.975]).tolist()]
        out['paired'][x+'-'+z]=stats
        print('PAIRED',x,z,[(k,[round(n,6) for n in v])for k,v in stats.items()])
    Path('rank_variance.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
