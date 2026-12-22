from pathlib import Path
import json,hashlib,numpy as np,pandas as pd
from analyse4 import exact
p=Path('tables');p.mkdir(exist_ok=True)
sel=json.loads(Path('selection.json').read_text())
names={sel['dqnp']:'DQNP-inspired',sel['na']:'NA-ORL-inspired'}
def read(phase):
 path=Path('dev' if phase=='dev' else 'raw')
 files=sorted(path.glob(phase+'_*.csv'))
 expect={'dev':45,'static':216,'stress':72}[phase]
 assert len(files)==expect,(phase,len(files),expect)
 rows=[]
 for f in files:
  frame=pd.read_csv(f);assert len(frame)=={'dev':4,'static':9,'stress':4}[phase]
  assert len(frame['mode'].unique())==len(frame)
  E={'dev':40,'static':60,'stress':30}[phase]
  with np.load(f.with_suffix('.npz')) as u:
   cols=list(u['fields'])
   for _,r in frame.iterrows():
    z=u[r['mode']];assert len(z)==r.E==E and np.isfinite(z).all()
    np.testing.assert_allclose(z.mean(0),r[cols].to_numpy(float),atol=1e-10)
    if 'V' in cols:
     x=z[:,cols.index('V')];np.testing.assert_allclose(r['tail'],x[x>=np.quantile(x,.95)].mean(),atol=1e-10)
    else:
     d=u[r['mode']+'_devices'];assert (d[:,:,0]==d[:,:,5]).all()
     assert (d[:,:,6]+d[:,:,7]<=d[:,:,5]).all() and (d[:,:,9]<=d[:,:,6]).all()
     np.testing.assert_allclose(d[:,:,9].sum(1)/d[:,:,0].sum(1),z[:,cols.index('timely')])
  rows.append(frame)
 d=pd.concat(rows,ignore_index=True)
 assert d.seed.nunique()==(5 if phase=='dev' else 24)
 assert not d.duplicated(['seed','mode','scenario','k']).any() and not d.isna().any().any()
 if phase!='dev':d['mode']=d['mode'].replace(names)
 d.to_csv(p/(phase+'_cells.csv'),index=False)
 ix=['mode']+(['scenario'] if phase=='stress' else [])
 g=d.groupby(ix+['seed']).mean(numeric_only=True).drop(columns=['E','k'])
 g.to_csv(p/(phase+'_seed.csv'))
 g.groupby(level=list(range(len(ix)))).mean().to_csv(p/(phase+'.csv'))
 return d,g
def contrast(g,scope,b,col):
 x=g.xs('IA-PPO-CMDP',level='mode')[col];y=g.xs(b,level='mode')[col]
 v=(x-y).sort_index().to_numpy();assert len(v)==24 and np.isfinite(v).all()
 lo,hi=np.quantile(np.random.default_rng(505).choice(v,(50000,len(v))).mean(1),[.025,.975])
 return dict(scope=scope,baseline=b,metric=col,proposed=x.mean(),reference=y.mean(),change=v.mean(),lo=lo,hi=hi,p=exact(v),positive=int((v>0).sum()),negative=int((v<0).sum()))
if __name__=='__main__':
 dev,_=read('dev');d,g=read('static');stress,h=read('stress')
 effects=[]
 for b in ['DQNP-inspired','NA-ORL-inspired']:
  effects.append(contrast(g,'primary',b,'V'))
 for b in g.index.get_level_values(0).unique():
  if b=='IA-PPO-CMDP':continue
  for col in ['V','tail','completion','timely_cut','interrupt','exposure','blocking','Mbps','J']:
   if col=='V' and b in names.values():continue
   effects.append(contrast(g,'static',b,col))
 for k,x in d.groupby('k'):
  a=x.groupby(['mode','seed']).mean(numeric_only=True)
  for b in names.values():
   for col in ['V','timely_cut','completion']:effects.append(contrast(a,'profile_'+str(k),b,col))
 for sc in stress.scenario.unique():
  a=h.xs(sc,level='scenario')
  for b in a.index.get_level_values(0).unique():
   if b=='IA-PPO-CMDP':continue
   for col in ['active','timely','final','growth','safety_timely','telemetry_timely','best_timely','blocked','J']:effects.append(contrast(a,sc,b,col))
 e=pd.DataFrame(effects);o=e.iloc[:2].p.sort_values()
 e.loc[o.index,'Holm']=np.minimum(1,np.maximum.accumulate(o.values*[2,1]))
 e.to_csv(p/'contrasts.csv',index=False)
 d.groupby(['mode','k','seed']).mean(numeric_only=True).groupby(level=[0,1]).mean().to_csv(p/'profiles.csv')
 # Check checkpoint inventory, finite weights and training history
 import torch
 models=[]
 for f in sorted(Path('models').glob('*.pt')):
  if '.clone.' in f.name:continue
  data=torch.load(f,weights_only=True,map_location='cpu');assert data['history'].shape==(600,3) and torch.isfinite(data['history']).all()
  fingerprint=hashlib.sha256()
  for k,v in data['state'].items():
   assert torch.isfinite(v).all();fingerprint.update(k.encode());fingerprint.update(v.numpy().tobytes())
  models.append([data['seed'],data["mode"],fingerprint.hexdigest()])
 assert len(models)==212 and len(set(x[2] for x in models))==212,len(models)
 pd.DataFrame(models,columns=['seed','mode','state_sha256']).to_csv(p/'model_audit.csv',index=False)
 print('verified',sum(x.E.sum() for x in [dev,d,stress]),'evaluation episodes, 212 trained states including 72 unchanged V04')
 print(e.iloc[:2].to_string(index=False))
 print(g.groupby(level=0).mean()[['V','tail','completion','timely_cut','exposure','interrupt','Mbps','J']].sort_values('V').round(5).to_string())
 print(h.groupby(level=[0,1]).mean()[['active','timely','growth','safety_timely']].round(5).to_string())
