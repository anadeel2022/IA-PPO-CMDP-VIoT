from modern import *
from eval4 import score
from pathlib import Path
import argparse
@functools.lru_cache(48)
def loadw(seed,mode):
 if mode=='MaxWeight':return np.zeros(NWEIGHTS,np.float32)
 key={'IA-PPO-CMDP':'full','PPO':'plain','PPO-CMDP':'fixed','PPO-Lagrangian':'lag','DQN':'dqn','Dueling DDQN':'duel'}.get(mode,mode)
 f=Path('models')/f'{seed}_{key}.pt'
 while not f.exists():time.sleep(3)
 d=torch.load(f,weights_only=True)
 if 'weights' in d:return d['weights'].numpy()
 net=ActorCritic(60,20);net.load_state_dict(d['state']);return weights(net)
def gate(mode):
 return {'IA-PPO-CMDP':1,'MaxWeight':7,'DQN':5,'Dueling DDQN':5}.get(mode,8 if mode.startswith('dqnp') else 9 if mode.startswith('na') else 0)
def job(j):
 phase,s,sc,k=j
 E={'dev':40,'static':60,'stress':30}[phase];T=1500 if phase=='stress' else 300;follow=350 if phase=='stress' else 0
 if phase=='dev':
  modes=['dqnpA','dqnpB','naA','naB'];base=60000+s
 else:
  sel=json.loads(Path('selection.json').read_text())
  modes=['IA-PPO-CMDP','MaxWeight','PPO','PPO-CMDP','PPO-Lagrangian','DQN','Dueling DDQN',sel['dqnp'],sel['na']] if phase=='static' else ['IA-PPO-CMDP','MaxWeight',sel['dqnp'],sel['na']]
  base=(50000 if phase=='static' else 70000)+s
 path=Path(phase if phase=='dev' else 'raw')/f'{phase}_{s}_{sc}_{k}'
 if path.with_suffix('.csv').exists():return
 pr=np.full(T,k,np.int32);seq=base*100+scs.index(sc)*10+k
 par,_=params(base,sc,24);out={};rows=[];exogenous=None
 for mode in modes:
  L,D,tr,_,_=simulate(base,sc,pr,loadw(s,mode),gate=gate(mode),E=E,follow=follow,persistent=phase=='stress',stream=seq)
  A=L[:,T-1];N=A[:,1];Y=L[:,-1];B=D[:,:,:5].sum(1)
  np.testing.assert_allclose(B[:,:4],A[:,[1,2,3,7]],atol=1e-5)
  if exogenous is None:exogenous=L[:,:,[1,10]].copy()
  else:np.testing.assert_array_equal(exogenous,L[:,:,[1,10]])
  rec=dict(seed=s,mode=mode,scenario=sc,k=k,E=E)
  if phase!='stress':
   v=score(A,k);rec['tail']=v[v>=np.quantile(v,.95)].mean()
   data=dict(V=v,completion=A[:,2]/N,exposure=A[:,4]/N,blocking=A[:,3]/N,interrupt=A[:,6]/np.maximum(1,A[:,5]),Mbps=A[:,7]/300000,J=A[:,9],timely_cut=B[:,4]/N)
  else:
   F=D[:,:,5:];tot=F.sum(1);Q=L[:,:,1]-L[:,:,2]-L[:,:,3]
   np.testing.assert_allclose(tot[:,:4],Y[:,[1,2,3,7]],atol=1e-5)
   assert (tot[:,4]==N-Y[:,4]).all()
   data=dict(active=A[:,2]/N,timely=tot[:,4]/N,final=tot[:,1]/N,blocked=tot[:,2]/N,pending=Q[:,T-1],growth=(Q[:,T-1]-Q[:,299])/1.2,residual=Q[:,-1]/N,Mbps=A[:,7]/1.5e6,offered=A[:,10]/1.5e6,J=A[:,9],interrupt=A[:,6]/np.maximum(A[:,5],1))
   for cl,n in enumerate(['safety','telemetry','best']):
    q=F[:,par[:,0]==cl].sum(1);assert (q[:,0]>0).all()
    for ix,z in [(1,'complete'),(2,'reject'),(4,'timely')]:data[n+'_'+z]=q[:,ix]/q[:,0]
   out[mode+'_devices']=D
  assert np.isfinite(np.stack(list(data.values()))).all()
  out[mode]=np.stack(list(data.values()),1);out['fields']=np.array(list(data))
  rows.append({**rec,**{z:x.mean() for z,x in data.items()}})
 np.savez_compressed(path.with_suffix('.npz'),**out)
 pd.DataFrame(rows).to_csv(path.with_suffix('.csv'),index=False)
 print(*j,flush=True)
def select():
 d=pd.concat([pd.read_csv(f) for f in Path('dev').glob('*.csv')]);assert len(d)==5*9*4
 g=d.groupby(['mode','seed']).mean(numeric_only=True).groupby('mode').mean()
 g.to_csv('tables/development.csv');sel={r:g[g.index.str.startswith(r)].V.idxmin() for r in ['dqnp','na']}
 Path('selection.json').write_text(json.dumps(sel,indent=2)+'\n');print(sel,g[['V','timely_cut','completion']],flush=True)
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('phase',choices=['dev','static','stress']);ap.add_argument('--workers',type=int,default=7);a=ap.parse_args()
 ss=range(71,76) if a.phase=='dev' else range(101,125)
 jobs=[(a.phase,s,sc,k) for s in ss for sc in (['nominal','admission_pressure','mixed_stress'] if a.phase=='stress' else static) for k in ([0] if a.phase=='stress' else range(3))]
 with Pool(a.workers) as pool:list(pool.imap_unordered(job,jobs))
 if a.phase=='dev':select()
