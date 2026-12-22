import numpy as np,pandas as pd,ctypes as C,os,hashlib,sys,json,functools
from pathlib import Path
from multiprocessing import Pool
from viot_agentic_intent import *
intents=INTENT_LIBRARY;scenarios=SCENARIO_LIBRARY
os.chdir(Path(__file__).resolve().parent)
OUT=Path('../Raw');OUT.mkdir(exist_ok=True)
modern=C.CDLL('./kernel.so');P=C.c_void_p
modern.simulate.argtypes=[P]+[C.c_int]*7+[P]*12+[C.c_int,P,P]
def stable_int_seed(*parts: object, modulo: int = 2_147_483_647) -> int:
    """Return a process-independent integer seed from structured identifiers."""
    payload = "||".join(str(p) for p in parts).encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:8], "big") % int(modulo)

seedof=stable_int_seed
names=['balanced_agentic','reliability_first','latency_critical']
static=['nominal','congestion_burst','mixed_stress']
def setup(s,name,sc,n,scale,sw):
 return AgenticVIoTEnv(intent=intents[name],scenario=scenarios[sc],n_devices=n,arrival_scale=scale,steps_per_ep=300,seed=seedof('evaluation_sequence',s),class_mix=(3,1,1),bits_scale=2.,device_skew=.15,enable_dynamic_priority=True,intent_switch_to=intents.get(sw))
ks=[intents[k] for k in names]
ctx=np.stack([intent_context_vector(k) for k in ks])
goals=np.array([[k.block_target,k.min_service_success_rate] for k in ks]+[[.9,0.]])
targets=np.array([[k.block_target,k.intr_target,k.max_deadline_exposure_rate,k.min_service_success_rate,k.throughput_floor_mbps,k.deadline_target_ms] for k in ks])
W=np.array([[k.weights[i] for i in ['blocking_prob','interrupt_prob','deadline_exposure','service_success','throughput_mbps']] for k in ks])
alpha=np.array([[.2,.2,.22,.18,.15,.05],[.22,.38,.18,.17,.05,0],[0,.05,.38,.2,.17,.2]])
scs=static+['admission_pressure','emergency_surge']
@functools.lru_cache(128)
def params(s,sc,n):
 e=setup(s,names[0],sc,n,1.,'');z=scenarios[sc]
 hz=e.sampling_hz*z.arrival_multiplier
 if z.emergency_bias:hz*=np.where(e.dev_class==0,1+2*z.emergency_bias,1-z.emergency_bias)
 if z.best_effort_bias:hz*=np.where(e.dev_class==2,1+3*z.best_effort_bias,1-.6*z.best_effort_bias)
 ch=np.array([12.,6.,-6.,12+z.sinr_mu_offset_db,6*z.sinr_sigma_multiplier,-6+z.interference_offset_db])
 factor=np.array([min(1.25,max(.30,10**(float(p-e._tx_ref_dbm)/10)))*(1.-d) for p,d in zip(e.tx_power_dbm,e.drag_penalty)])
 par=np.column_stack([e.dev_class,e.deadline_steps,e.sampling_hz,hz,e.bits_per_sample,np.array(e._prio_w)[e.dev_class],factor,10**(e.tx_power_dbm/10)/1e6,e.energy_per_bit,e.battery_cap_j])
 return par,ch
def score(L,k):
 r,a,c,b,d,h,i,x,age,J,vol,l=L.T
 met=np.stack([b/a,i/np.maximum(h,1),d/a,c/a,J,x/300000,x/5400000],1)
 B,I,D,S,T,A=targets[k]
 short=np.maximum(0,(met/np.array([B,I,D,S,.50,T,.10])-1)*[1,1,1,-1,-1,-1,-1])
 w=np.r_[W[k,:4],ks[k].weights['jain_fairness'],W[k,4],.20]
 v=short@w/(sum(w)+ks[k].weights['energy_eff_bpj'])
 test=weighted_violation_score(dict(zip(['blocking_prob','interrupt_prob','deadline_exposure_rate','service_success_rate','jain_fairness','throughput_mbps','utilization'],met[0])),ks[k])
 assert abs(v[0]-test)<1e-10
 return v
def gate(mode):
 return {'IA-PPO-CMDP':1,'MaxWeight':7,'DQN':5,'Dueling DDQN':5}.get(mode,8 if mode.startswith('dqnp') else 9 if mode.startswith('na') else 0)
@functools.lru_cache(60)
def loadw(seed,mode):
 if mode=='MaxWeight':return np.zeros(26900,np.float32)
 key={'IA-PPO-CMDP':'full','PPO':'plain','PPO-CMDP':'fixed','PPO-Lagrangian':'lag','DQN':'dqn','Dueling DDQN':'duel'}.get(mode,mode)
 return np.load(f'models/{seed}_{key}.npy')
def simu(base,sc,pr,w,g,stream,E=60,n=24,scale=1.,follow=0,blind=False,persistent=False):
 par,ch=params(base,sc,n);par=par.copy();par[:,2:4]*=scale
 T=len(pr);H=T+follow;U=np.random.default_rng([base,stream,524]).random((E,H));rng=np.random.default_rng([base,stream,423]);R=np.zeros((E,16));D=np.zeros((E,n,10));tr=np.zeros((E,H),np.int32);L=np.zeros((E,H,12));context=np.zeros_like(ctx) if blind else ctx
 arrays=[par,ch,context,goals,w,U,R,D,tr,L,None,pr]
 assert all(a is None or a.flags.c_contiguous for a in arrays)
 if follow:
  U[:,:T]=np.random.default_rng([base,stream,524]).random((E,T))
  U[:,T:]=np.random.default_rng([base,stream,525]).random((E,follow))
 states=[]
 @C.CFUNCTYPE(None,C.c_int)
 def branch(restore):
  if restore:rng.bit_generator.state=states.pop()
  else:states.append(rng.bit_generator.state)
 result=modern.simulate(rng.bit_generator.ctypes.bit_generator,n,E,T,follow,g,0,1,*[a.ctypes.data if a is not None else None for a in arrays],int(persistent),None,branch)
 assert result==0 and not states
 A=L[:,T-1];Y=L[:,-1]
 np.testing.assert_allclose(D[:,:,:4].sum(1),A[:,[1,2,3,7]],atol=1e-5)
 if follow:
  np.testing.assert_allclose(D[:,:,5:9].sum(1),Y[:,[1,2,3,7]],atol=1e-5)
  np.testing.assert_array_equal(D[:,:,9].sum(1),Y[:,1]-Y[:,4])
 assert np.all(A[:,1]>0)
 return L,D,tr
def metrics(A,k,B=None):
 N=A[:,1];v=score(A,k)
 return dict(V=v,completion=A[:,2]/N,exposure=A[:,4]/N,blocking=A[:,3]/N,interrupt=A[:,6]/np.maximum(1,A[:,5]),Mbps=A[:,7]/300000,J=A[:,9],pending=(N-A[:,2]-A[:,3])/N,**({} if B is None else {'timely':B[:,4]/N}))
def switch_metrics(L,tr,k):
 T=300
 x=L; a=x[:,:,1];h=x[:,:,5];delivered=x[:,:,7]/(1000*np.arange(1,T+1))
 pr=np.r_[np.zeros(150,dtype=int),np.full(150,k)]
 B,I,D,S,F,_=targets[pr].T
 z=np.stack([(x[:,:,3]-a*B)/(a+10)/B,(x[:,:,6]-h*I)/(h+10)/I,(x[:,:,4]-a*D)/(a+10)/D,(a*S-x[:,:,2])/(a+10)/S,1-delivered/F],-1).clip(0)
 v=(z*W[pr]).sum(-1)/W[pr].sum(-1)
 for j in (0,149,150,299):
  r=x[0,j]
  info=dict(total_arrivals_so_far=r[1],completed_requests_so_far=r[2],blocked_arrivals_so_far=r[3],deadline_exposed_requests_so_far=r[4],scheduled_attempts_so_far=r[5],interrupted_attempts_so_far=r[6],throughput_mean_mbps_so_far=delivered[0,j])
  np.testing.assert_allclose(v[0,j],local_step_violation(info,ks[pr[j]]))
 settle=[switch_settling_time_metrics(row,150) for row in v]
 shift=np.abs(np.stack([(tr[:,150:]%5==i).mean(1)-(tr[:,:150]%5==i).mean(1) for i in range(5)],1)).sum(1)
 return dict(post=v[:,150:].mean(1),shift=shift,adapt=np.array([r['adaptation_time_steps'] for r in settle]),adapt_success=np.array([r['adaptation_success'] for r in settle]))
def job(j):
 phase,s,sc,k,n,scale=j; name=f'{phase}_{s}_{sc}_{k}_{n}_{scale}';dest=OUT/(name+'.csv')
 if dest.exists():return
 sel=json.loads(Path('selection.json').read_text());modes=['MaxWeight','DQN','Dueling DDQN','PPO','PPO-Lagrangian','PPO-CMDP','IA-PPO-CMDP',sel['dqnp'],sel['na']]
 if phase in ('switch','static','long'):pairs=[(m,m,gate(m)) for m in modes]
 elif phase=='shield':pairs=[(m,'IA-PPO-CMDP',g) for m,g in [('Open',0),('Budget',2),('Eligibility',3),('Full',1),('Never',4)]]
 if phase=='static':pairs.extend((m,m,1) for m in ['blind','zero','instant'])
 elif phase=='long':pairs=[pairs[i] for i in [0,6,7,8]]
 elif phase=='density':pairs=[('IA-PPO-CMDP','IA-PPO-CMDP',1)]
 base=(50000 if phase in ('static','density') else {'switch':80000,'shield':90000,'long':70000,'density':110000}[phase])+s
 scix=(scs+['sinr_drop']).index(sc);seq=base*100+(0 if phase=='density' else scix*10)+k
 T=1500 if phase=="long" else 300;pr=np.full(T,k,np.int32)
 if phase=='switch':pr[:150]=0
 follow=350 if phase in ['shield','long'] else 0
 rows=[];raw={};ex=None
 for label,m,g in pairs:
  w=loadw(s,m)
  follow=350 if phase in ('shield','long') or (phase=='static' and label=='IA-PPO-CMDP') else 0
  L,D,tr=simu(base,sc,pr,w,g,seq,n=n,scale=scale,follow=follow,blind=label=='blind',persistent=phase=='long')
  A=L[:,T-1];N=A[:,1]
  if ex is None:ex=L[:,:T,[1,10]].copy()
  else:np.testing.assert_array_equal(ex,L[:,:T,[1,10]])
  data=metrics(A,k,D[:,:,:5].sum(1))
  rec=dict(phase=phase,seed=s,scenario=sc,k=k,n=n,scale=scale,mode={sel['dqnp']:'DQNP-inspired',sel['na']:'NA-ORL-inspired'}.get(label,label),E=len(A))
  if phase=='switch':data=switch_metrics(L,tr,k)
  if phase=='density':
   ar=D[:,:,0].sum(0); comp=D[:,:,1].sum(0);rec['p10']=np.quantile(comp[ar>0]/ar[ar>0],.1)
  if phase=='long':
   data=dict(active=A[:,2]/N,timely=D[:,:,9].sum(1)/N,final=L[:,-1,2]/N,J=A[:,9],growth=((N-A[:,2]-A[:,3])-(L[:,299,1]-L[:,299,2]-L[:,299,3]))/1.2)
  elif follow:
   Y=L[:,-1].copy();assert np.array_equal(N,Y[:,1])
   final=metrics(Y,k,D[:,:,5:].sum(1));Y[:,7]=A[:,7];final['V']=score(Y,k);final['Mbps']=data['Mbps']
   data.update({'final_'+z:x for z,x in final.items()})
   rec['final_tail']=final['V'][final['V']>=np.quantile(final['V'],.95)].mean()
  if phase not in ('switch','long'):rec['tail']=data['V'][data['V']>=np.quantile(data['V'],.95)].mean()
  raw[rec['mode']]=np.stack(list(data.values()),1);raw[rec['mode']+'_fields']=list(data)
  rows.append({**rec,**{z:x.mean() for z,x in data.items()}})
 np.savez_compressed(dest.with_suffix('.npz'),**raw);pd.DataFrame(rows).to_csv(dest,index=False)
 print(name,flush=True)
if __name__=='__main__':
 jobs=[]
 for s in range(101,125):
  jobs.extend([*[('shield',s,'admission_pressure',k,24,1.) for k in range(3)],*[( 'switch',s,sc,k,24,1.) for k in (1,2) for sc in (['congestion_burst','emergency_surge','mixed_stress'] if k==1 else ['congestion_burst','mixed_stress'])],*[('static',s,sc,k,24,1.) for sc in static for k in range(3)],*[('density',s,'nominal',0,n,scale) for n,scale in [(12,1.),(12,2.),(24,1.),(48,1.),(48,.5)]],('density',s,'sinr_drop',0,24,1.),*[('long',s,sc,0,24,1.) for sc in ['nominal','admission_pressure','mixed_stress']]])
 with Pool(8) as p:list(p.imap_unordered(job,jobs))
