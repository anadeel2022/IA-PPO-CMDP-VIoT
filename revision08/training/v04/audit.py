from analyse4 import *
import torch,sys
def verify():
 models=[];counts={}
 for f in sorted(Path('models').glob('*.pt')):
  data=torch.load(f,weights_only=True,map_location='cpu')
  assert data['history'].shape==(600,3) and torch.isfinite(data['history']).all()
  h=hashlib.sha256()
  for k,v in data['state'].items():
   assert torch.isfinite(v).all();h.update(k.encode());h.update(v.numpy().tobytes())
  models.append([data['seed'],data['mode'],h.hexdigest(),float(data['history'][-50:,0].mean())])
 assert len(set(x[2] for x in models))==len(models)==261
 pd.DataFrame(models,columns=['seed','mode','state_sha256','last50_reward']).to_csv(p/'models.csv',index=False)
 for folder,expected in [('raw',381),('extra',288),('follow',216)]:
  files=sorted(Path(folder).glob('*.csv'))
  assert len(files)==expected,(folder,len(files))
  count=0
  for f in files:
   frame=pd.read_csv(f)
   with np.load(f.with_suffix('.npz')) as u:
    cols=list(u['fields'])
    for _,r in frame.iterrows():
     m=r['mode'];z=u[m];assert len(z)==r.E and np.isfinite(z).all()
     np.testing.assert_allclose(z.mean(0),r[cols].to_numpy(float),atol=1e-10)
     if 'V' in cols:
      x=z[:,cols.index('V')]
      np.testing.assert_allclose(r['tail'],x[x>=np.quantile(x,.95)].mean(),atol=1e-12)
     if 'active' in cols:
      v=u[m+'_devices'];assert (v[:,:,0]==v[:,:,5]).all()
      assert (v[:,:,9]<=v[:,:,6]).all() and (v[:,:,6]+v[:,:,7]<=v[:,:,5]).all()
      np.testing.assert_allclose(z[:,cols.index('timely')],v[:,:,9].sum(1)/v[:,:,0].sum(1))
     count+=len(z)
  counts[folder]=count
 print('Rows by directory including duplicate EDF',counts)
 print('Unique policy episodes including cohort runs',sum(counts.values())-216*100-72*30+48*80)
def follow():
 df=pd.concat([pd.read_csv(f) for f in sorted(Path('follow').glob('*.csv'))])
 assert len(df)==648 and not df.duplicated(['mode','seed','scenario','k']).any()
 df.to_csv(p/'follow_cells.csv',index=False)
 src=pd.read_csv(p/'static_cells.csv')
 f=pd.concat([src,df]).groupby(['mode','seed']).mean(numeric_only=True)
 f.groupby(level=0).mean().to_csv(p/'all_static.csv')
 for a,b in [('t05','full'),('t05','zero'),('w90','zero'),('w90','instant'),('w25','zero'),('w25','instant')]:
  for col in ['V','tail','completion','exposure']:test(f,'follow',a,b,col)
def cohort():
 rows=[]
 for s in range(101,125):
  for k in [75,150]:
   with np.load(f'cohort/{s}_{k}.npz') as u:
    for a in ['rel','lat']:
     for m in ['full','held']:
      r=dict(seed=s,k=k,target=a,mode=m,tv=u[a+'_TV'].mean(),different25=(u[a+'_delay']<25).mean(),delay25=u[a+'_delay'].mean())
      for win in ['early','late','all']:
       A,C=u[m+'_'+a+'_'+win].sum(0)
       assert A>=C and A>0;r[win]=C/A
      rows.append(r)
 d=pd.DataFrame(rows)
 d.to_csv(p/'cohort_seed.csv',index=False)
 d.groupby(['target','k','mode']).mean(numeric_only=True).to_csv(p/'cohort.csv')
 for (a,k),g in d.groupby(['target','k']):
  for col in ['early','late','all']:test(g.set_index(['mode','seed']),a+str(k),'full','held',col)
if __name__=='__main__':
 verify();cohort();follow();pd.DataFrame(effects).to_csv(p/'exploratory.csv',index=False)
