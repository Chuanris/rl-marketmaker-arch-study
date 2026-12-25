"""Where the extra bad episodes of lambda 0.8 come from: tail, inventory and position relative to the whale, per market."""
import sys,glob,numpy as np; sys.path.insert(0,'.'); import analyze as A
from scipy import stats
D={}
for f in sorted(glob.glob('out/tricks_mix_s1?.npz')):
    z=np.load(f)
    for i,r in enumerate(z['runs']):
        k,s=r.split('|'); c=lambda x:x.reshape((-1,3,83)+x.shape[1:])
        ret,pos,wh=c(z['ret'][i]),c(z['pos'][i]),c(z['whale'][i]); o={}
        for j,e in enumerate(('noise','flow','strat')):
            x=ret[:,j].ravel(); o['cvar_'+e]=A.met(x)['cvar']; o['absinv_'+e]=np.abs(pos[:,j,:,:-1]).mean()
        q=(pos[:,2]*wh[:,2][...,None]); o['with_whale_early']=q[...,:3].mean(); o['with_whale_late']=q[...,5:9].mean()
        lo=ret<=np.quantile(ret,.05); o['tail_share_strat']=lo[:,2].sum()/lo.sum()
        D.setdefault(k,[]).append(o)
for q in D['MLP:now'][0]:
    print(f'{q:18s}',' '.join(f"{k}:{np.mean([o[q] for o in v]):+.2f}" for k,v in D.items()))
