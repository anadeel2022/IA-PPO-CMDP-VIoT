from pathlib import Path
import pandas as pd,numpy as np,hashlib
p=Path('tables');p.mkdir(exist_ok=True)
def load(ph):
 d=pd.concat([pd.read_csv(f) for f in sorted(Path('raw').glob(ph+'_*.csv'))],ignore_index=True)
 if ph in ['static','stress']:
  ext=pd.concat([pd.read_csv(f) for f in sorted(Path('extra').glob(ph+'_*.csv'))],ignore_index=True)
  a,b=[g[g['mode']=='EDF'].sort_values(['seed','scenario','k']).reset_index(drop=True) for g in (d,ext)]
  pd.testing.assert_frame_equal(a,b,check_exact=True)
  d=pd.concat([d,ext[ext['mode']=='MW']],ignore_index=True)
 counts={'static':(24,9,15,100),'stress':(24,3,13,30),'dev':(5,9,9,60),'switch':(24,2,3,40)}
 n,c,m,e=counts[ph]
 assert d.seed.nunique()==n and len(d)==n*c*m and (d.E==e).all() and not d.isna().any().any()
 assert (d.groupby(['seed','mode']).size()==c).all() and d['mode'].nunique()==m
 assert not d.duplicated(['seed','mode','scenario','k']).any()
 d.to_csv(p/(ph+'_cells.csv'),index=False)
 idx=['mode']+({'stress':['scenario'],'switch':['k']}.get(ph,[]))
 g=d.groupby(idx+['seed']).mean(numeric_only=True).drop(columns=['E']+([] if ph=='switch' else ['k']))
 g.to_csv(p/(ph+'_seed.csv'))
 h=g.groupby(level=list(range(len(idx)))).mean()
 h.to_csv(p/(ph+'.csv'))
 return d,g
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
def test(frame,scope,a,b,col):
 x=frame.xs(a,level='mode')[col];y=frame.xs(b,level='mode')[col]
 v=(x-y).to_numpy();assert len(v)==24 and np.isfinite(v).all()
 lo,hi=np.quantile(np.random.default_rng(704).choice(v,(50000,len(v))).mean(1),[.025,.975])
 effects.append(dict(scope=scope,first=a,second=b,endpoint=col,mean=x.mean(),reference=y.mean(),delta=v.mean(),lo=lo,hi=hi,p=exact(v),positive=int((v>0).sum()),negative=int((v<0).sum())))
if __name__=='__main__':
 dv,_=load('dev');d,g=load('static');h,q=load('stress');w,r=load('switch')
 for a,b in [('full','blind'),('zero','instant'),('full','zero')]:test(g,'primary',a,b,'V')
 for a,b in [('full','blind'),('zero','instant'),('full','zero')]+[('full',b) for b in ['fixed','fixed_on','plain','plain_on','never','MW','EDF','PF','MLWDF','LDF','AMIX']]:
  for col in ['V','tail','completion','exposure','timely_cut','J','Mbps']:
   if col=='V' and b in ['blind','instant','zero']:continue
   test(g,'static',a,b,col)
 for sc in h.scenario.unique():
  z=q.xs(sc,level='scenario')
  for b in ['open','never','fixed','plain','fixed_on','plain_on','EDF','MW','PF','MLWDF','LDF','AMIX']:
   for col in ['active','timely','final','growth','safety_timely','telemetry_timely','best_timely','blocked','J']:test(z,sc,'full',b,col)
 for k in [75,150]:
  z=r.xs(k,level='k')
  for col in z.columns:
   if 'change' not in col:test(z,'switch'+str(k),'full','held',col)
 f=pd.DataFrame(effects)
 order=f.iloc[:3].p.sort_values()
 f.loc[order.index,'Holm']=np.minimum(1,np.maximum.accumulate(order.values*[3,2,1]))
 f.to_csv(p/'contrasts.csv',index=False)
 print(f.iloc[:3].to_string(index=False))
 print('unique episodes',sum(x.E.sum() for x in (dv,d,h,w)))
