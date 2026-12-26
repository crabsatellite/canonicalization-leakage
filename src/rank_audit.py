"""Rank estimands for fixed prediction panels. Python 3.11, NumPy, SciPy."""
from pathlib import Path
import numpy as np
from scipy.stats import rankdata, spearmanr
import json, io, hashlib, itertools
CHECK={
  "npn": "3d1ef604065129be212120b1984e94d5cd6975483303ea6f79f6b39c27667b2f",
  "1x_augment": "1eaf955000a894e2a8890fe2fc7b8d3b0fecfd849d6f743bf6865facbaf05eb8",
  "3x_augment": "c00a629a74e039d72ca18cdad4ecec2aa1d68f296e2a5728c5144c8c13848f2e",
  "7x_augment": "07023c6628851d509505d3b7670275dcbbd47f5ac24f6f6665e60e25dc5cf92c",
  "all": "25f239fca9b3383f735059b05dedb9fe37b487b9c70b4024c45c4c5d011324d0",
  "control_duplicate": "542ae56a53789608494429a9fd71bf2a3d67f2937f2f7f69f3fcc57a9fd687c2",
  "control_noise": "a8458fcdde1685f09e7421370b00bc0cdcca6dbaac97f5893cb9f902e064ac75",
  "control_smiles_aug": "02a0b99c40144d757399f4ef4f4727fcc43088eefe2fb19255cdafa28afdae17"
}
def read(name):
    # Only prediction matrices and their labels, never model checkpoints.
    here=Path(__file__).resolve().parent
    path=here.parent/('data/fig1_predictions.npz' if name=='npn'else 'qm9-smiles/data/invariance_preds_mlp_'+name+'.npz')
    if not path.is_file(): path=Path(name+'.npz')
    b=path.read_bytes()
    if hashlib.sha256(b).hexdigest()!=CHECK[name]:raise ValueError(name)
    d=np.load(io.BytesIO(b),allow_pickle=False)
    y=d['true_targets'].astype(np.float64).ravel()
    if name=='npn':
        X=np.column_stack([d['canonical_preds'],d['transform_preds']]).astype(np.float64)
        assert np.allclose(d['npn_averaged_preds'],X.mean(1),rtol=0,atol=1e-11)
        idx=None
    else:
        X=d['all_preds'].astype(np.float64);idx=d['eval_idx']
        assert len(set(idx))==len(idx)
    assert X.shape==(500,31)and y.shape==(500,)and np.isfinite(X).all()and np.isfinite(y).all()
    return y,X,idx

def stdrank(a):
    R=rankdata(a,axis=-1,method='average')
    z=R-R.mean(axis=-1,keepdims=True)
    norms=np.linalg.norm(z,axis=-1,keepdims=True)
    return z/np.where(norms>0,norms,1)

def rho(y,v):return float(stdrank(y)@stdrank(v))
def tied_mass(X):
    # Exact count over ordered distinct row pairs and triples at each tied output.
    n,k=X.shape
    _,idx=np.unique(X,return_inverse=True)
    idx=idx.reshape(n,k);m=int(idx.max())+1
    bins=np.bincount(idx.ravel()*n+np.repeat(np.arange(n),k))
    cnt=bins[bins>0].astype('int64')
    groups=np.where(bins>0)[0]//n
    def group(v):
        return np.bincount(groups,weights=v,minlength=m).astype('int64')
    s=group(cnt);ss=group(cnt**2);sss=group(cnt**3)
    pairs=int(np.sum(s*s-ss))
    triples=int(np.sum(s**3-3*s*ss+2*sss))
    return (3*pairs/k**2+triples/k**3)/(n**3-n)

def rank_expect(y,X):
    # Count all K² within-pair orderings, retaining half ties by sign zero.
    n,k=X.shape;u=stdrank(y);B=np.sqrt(n*(n*n-1)/12)
    X=np.sort(X,axis=1)
    E=np.zeros(n)
    for i,row in enumerate(X):
        # Contributions from touching each of the other rows once,
        # including self-comparison of two independent uniform indices (zero).
        ranks=np.searchsorted(row,X,'left')+np.searchsorted(row,X,'right')-k
        E+=ranks.sum(1)
    return float(u@E/(2*B*k*k)),float(tied_mass(X))
def sim(y,X,rng,r=4096):
    n,k=X.shape;u=stdrank(y);vals=[]
    for j in range(0,r,128):
        pick=X[np.arange(n),rng.randint(k,size=(128,n))]
        vals.extend(stdrank(pick)@u)
    return [float(np.mean(vals)),float(np.std(vals,ddof=1)/np.sqrt(r)),float(np.std(vals,ddof=1))]
def evaluate(y,F,rng):
    canonical=F[:,0];res=dict(canonical=rho(y,canonical))
    for key,X in [('all31',F),('var30',F[:,1:])]:
        rbar=rho(y,X.mean(1)); rone,bound=rank_expect(y,X)
        s=sim(y,X,rng)
        bycol=stdrank(X.T)@stdrank(y)
        mse_single=float(np.mean((X-y[:,None])**2))
        mse_mean=float(np.mean((X.mean(1)-y)**2))
        v=float(np.mean(X.var(1)))
        assert abs(mse_single-mse_mean-v)<1e-10
        assert abs(s[0]-rone)<=6*s[1]+bound+1e-10
        res[key]=dict(ensemble=rbar,ind_mid=rone,tie_radius=bound,
            indep_mc=s,same_column_mean=float(bycol.mean()),same_column_sd=float(bycol.std(ddof=1)),
            ensemble_minus_single=rbar-rone,canon_minus_ensemble=res['canonical']-rbar,
            changed=float(np.mean(np.ptp(X,axis=1)>0)),
            variance=v,mse_single=mse_single,mse_mean=mse_mean,
            mae_single=float(np.mean(abs(X-y[:,None]))),mae_mean=float(np.mean(abs(X.mean(1)-y))))
    return res

def bootstrap(y,Xa,Xb,rng):
    # Paired rows of predictions, resampling each object as one cluster.
    n=len(y);x=Xa.mean(1);z=Xb.mean(1);v=[]
    for _ in range(32):
        ii=rng.randint(n,size=(128,n))
        delta=np.sum(stdrank(y[ii])*(stdrank(x[ii])-stdrank(z[ii])),axis=1)
        v+=list(delta)
    return [rho(y,x)-rho(y,z),*np.quantile(v,[.025,.975]).tolist()]
def validate():
    rng=np.random.RandomState(61104)
    for n in range(2,7):
        for trial in range(8):
            A=rng.randint(4,size=(n,3));y=np.arange(n)%3
            mid,rad=rank_expect(y,A)
            V=A[np.arange(n),np.array(list(itertools.product(range(3),repeat=n)))]
            rank=rankdata(V,axis=1);center=rank-rank.mean(1,keepdims=True);B=np.sqrt(n*(n*n-1)/12)
            metric=stdrank(V)@stdrank(y)
            assert abs(mid-float((center@stdrank(y)).mean()/B))<1e-11
            assert abs(rad-float(1-np.mean(np.sum(center**2,axis=1))/B**2))<1e-11
            assert abs(mid-metric.mean())<=rad+1e-11
    print('exact checks',40)
def main():
    validate()
    rng=np.random.RandomState(261219)
    results={};allx={}
    for name in CHECK:
        y,X,ids=read(name)
        results[name]=e=evaluate(y,X,rng)
        a=e['all31'];b=e['var30']
        print(name, 'can;mean31;mean30;col30;ind30;tie;MC;SE;ind31;changed',*[round(z,9) for z in (e['canonical'],a['ensemble'],b['ensemble'],b['same_column_mean'],b['ind_mid'],b['tie_radius'],*b['indep_mc'][:2],a['ind_mid'],b['changed'])])
        if ids is not None:allx[name]=(ids,y,X)
    results['paired']={}
    pairs=[('control_smiles_aug','control_duplicate'),('control_smiles_aug','control_noise'),('7x_augment','all'),('1x_augment','all'),('7x_augment','1x_augment')]
    for a,b in pairs:
        ia,ya,xa=allx[a];ib,yb,xb=allx[b]
        ids,i,j=np.intersect1d(ia,ib,return_indices=True)
        row=dict(n=len(ids),raw_order=bool(np.array_equal(ia,ib)),targets=bool(np.array_equal(ya[i],yb[j])))
        if len(ids)==500 and row['targets']:
            row.update(all31=bootstrap(ya[i],xa[i],xb[j],rng),var30=bootstrap(ya[i],xa[i,1:],xb[j,1:],rng),
                       canonical=bootstrap(ya[i],xa[i,:1],xb[j,:1],rng))
        results['paired'][a+'-'+b]=row;print('contrast',a,b,row)
    Path("rank_results.json").write_text(json.dumps(results,allow_nan=False,indent=2)+'\n')
if __name__=='__main__':main()
