import numpy as np,pandas as pd
from pathlib import Path
out=Path('Data')
def read(p,n):
 files=sorted(Path('Raw').glob(p+'_*.csv'))
 d=pd.concat([pd.read_csv(f) for f in files],ignore_index=True)
 assert len(d)==24*n and set(d.seed)==set(range(101,125)) and (d.E==60).all()
 assert not d.duplicated(['seed','mode','scenario','k','n','scale']).any()
 for f in files:
  with np.load(f.with_suffix('.npz')) as ar:
   for _,r in pd.read_csv(f).iterrows():
    m=r['mode'];x=ar[m];assert len(x)==60 and np.isfinite(x).all()
    np.testing.assert_allclose(x.mean(0),r[list(ar[m+'_fields'])].astype(float),atol=1e-10)
 d.to_csv(out/(p+'_cells.csv'),index=False)
 return d
def by(d,*keys):
 a=d.groupby(['seed',*keys]).mean(numeric_only=True).reset_index()
 return a
def save(d,n,*keys):
 d.to_csv(out/(n+'_seed.csv'),index=False)
 g=d.groupby(list(keys)).mean(numeric_only=True).drop(columns='seed')
 g.to_csv(out/(n+'.csv'));return g
def signs(v):
 a=np.array([0.])
 for x in v:a=np.r_[a+x,a-x]
 return np.sort(a)
def exact(v):
 a,b=signs(v[:len(v)//2]),signs(v[len(v)//2:])
 t=abs(sum(v))-1.e-12
 if t<=0:return 1.
 return 2*np.searchsorted(b,-t-a,side='right').sum()/(len(a)*len(b))
effects=[]
def pair(g,a,b,k,family):
 x=g.pivot(index='seed',columns='mode',values=k)
 v=(x[a]-x[b]).to_numpy();assert len(v)==24 and np.isfinite(v).all()
 l,h=np.quantile(np.random.default_rng(505).choice(v,(50000,24)).mean(1),[.025,.975])
 effects.append(dict(scope=family,first=a,second=b,endpoint=k,delta=v.mean(),lo=l,hi=h,p=exact(v)))
ia='IA-PPO-CMDP'
d=read('static',108);ref=pd.read_csv(out/'reference05.csv').rename(columns={'timely_cut':'timely'})
ix=['mode','seed','scenario','k'];pub=d[d['mode'].isin(ref['mode'].unique())];assert len(pub)==1944
diff=(pub.set_index(ix)[['V','completion','Mbps','tail','timely']]-ref.set_index(ix)[['V','completion','Mbps','tail','timely']]).abs()
assert not diff.isna().any().any()
print('replay',diff.max(),(diff>1e-10).sum());diff.to_csv(out/'replay_absolute_differences.csv')
a=by(d,'mode');save(a,'static','mode')
for b in ['DQNP-inspired','NA-ORL-inspired','PPO-CMDP']:
 for k in ['V','completion','timely','tail']:pair(a,ia,b,k,'primary' if k=='V' and 'inspired' in b else 'secondary')
for x,y in [(ia,'blind'),('zero','instant'),(ia,'zero')]:pair(a,x,y,'V','components')
s=by(read('shield',15),'mode');save(s,'shield','mode')
for k in ['completion','final_completion','final_timely','final_blocking','final_V','final_tail']:pair(s,'Full','Open',k,'shield')
w=by(read('switch',45),'mode','k');save(w,'switch','mode','k')
l=read('long',12);save(l,'long','scenario','mode')
h=read('density',6);save(h,'density','scenario','n','scale')
base=h.query("scenario=='nominal' and n==24").sort_values('seed')
np.testing.assert_allclose(base.V,d.query("scenario=='nominal' and k==0 and mode==@ia").sort_values('seed').V)
h['mode']=h.scenario+'_'+h.n.astype(str)+'_'+h.scale.astype(str)
for k in ['completion','p10','Mbps']:
 for z in ['sinr_drop_24_1.0','nominal_48_1.0','nominal_48_0.5']:pair(h,z,'nominal_24_1.0',k,'sensitivity')
e=pd.DataFrame(effects)
for f in ('primary','components'):
 j=e[e.scope==f].p.sort_values();e.loc[j.index,'Holm']=np.minimum(1,np.maximum.accumulate(j.values*np.arange(len(j),0,-1)))
e.to_csv(out/'contrasts.csv',index=False)
print(e.round(6).to_string(index=False))
