from pathlib import Path
import sys,os,csv,time,ctypes as C,functools,json
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'base'))
import torch,numpy as np
from viot_agentic_runner import stable_int_seed as seedof,INTENT_LIBRARY as intents,SCENARIO_LIBRARY as scenarios
from viot_agentic_intent import AgenticVIoTEnv,intent_context_vector,weighted_violation_score,_cvar_upper
torch.set_num_threads(1)
lib=C.CDLL(str(root/'fast.so'))
P=C.c_void_p
lib.simulate.argtypes=[P]+[C.c_int]*7+[P]*10
modes={'full':'Intent-PPO-CMDP','off':'Intent-PPO-CMDP','plain':'PPO','plain_on':'PPO','fixed':'PPO_CMDP','fixed_on':'PPO_CMDP','lag':'PPO-Lagrangian','legacy':'Intent-PPO-CMDP-NoRisk'}
names=['balanced_agentic','reliability_first','latency_critical']
static=['nominal','congestion_burst','mixed_stress']
def weightfile(mode,s):
 k=modes.get(mode,{'host_plain':'PPO','host_fixed':'PPO_CMDP','host_lag':'PPO-Lagrangian','alt_plain':'PPO','alt_fixed':'PPO_CMDP','alt_lag':'PPO-Lagrangian'}.get(mode,'Intent-PPO-CMDP'))
 if s<=15 and mode in modes:return root/f'campaign/weights/{k}__seed{s}.pt'
 if mode=='off':mode='full'
 if mode=='local_off':mode='local'
 return next((root/f'campaign/{mode}_{s}').glob(f'isolated_cache/*/{k}__seed{s}.pt'))
@functools.lru_cache(None)
def weights(mode,s):
 p=torch.load(weightfile(mode,s),weights_only=True,map_location='cpu')
 assert p['n_in']==60 and p['n_actions']==20
 return np.concatenate([p['state_dict'][k].numpy().ravel() for k in ('body.0.weight','body.0.bias','body.2.weight','body.2.bias','pi.weight','pi.bias')]),p['metadata']['policy_fingerprint']
@functools.lru_cache(8)
def draws(s,intent,scenario,E,H):
 key=seedof('v44e_action_stream',s,intent,scenario)
 return np.array([[np.random.default_rng(seedof('v44e_common_action_uniform',key,e,t)).random() for t in range(H)] for e in range(E)])
def setup(s,name,sc,n,scale,sw):
 return AgenticVIoTEnv(intent=intents[name],scenario=scenarios[sc],n_devices=n,arrival_scale=scale,steps_per_ep=300,seed=seedof('evaluation_sequence',s),class_mix=(3,1,1),bits_scale=2.,device_skew=.15,enable_dynamic_priority=True,intent_switch_to=intents.get(sw))
def simulate(mode='full',s=11,name=names[0],sc='nominal',n=24,scale=1.,sw='',drain=False,exogenous=False,E=200):
 env=setup(s,name,sc,n,scale,sw)
 rule=mode.split('@')[0]
 isrule=rule in ('PF','MLWDF')
 if isrule:w,fingerprint=np.zeros(60*128+128+128*128+128+20*128+20,np.float32),'rule'
 else:w,fingerprint=weights(mode,s)
 assert w.size==60*128+128+128*128+128+20*128+20
 k=intents[name];k2=intents.get(sw,k)
 context=np.stack([intent_context_vector(j) for j in (k,k2)])
 if mode=='no_vector':context*=0
 goals=np.array([[j.block_target,j.min_service_success_rate] for j in (k,k2)],float)
 if isrule:goals=np.append(goals,float(mode.split('@')[1]))
 e=env;z=scenarios[sc]
 hz=e.sampling_hz*z.arrival_multiplier
 if z.emergency_bias:hz*=np.where(e.dev_class==0,1+2*z.emergency_bias,1-z.emergency_bias)
 if z.best_effort_bias:hz*=np.where(e.dev_class==2,1+3*z.best_effort_bias,1-.6*z.best_effort_bias)
 ch=np.array([12.,6.,-6.,12+z.sinr_mu_offset_db,6*z.sinr_sigma_multiplier,-6+z.interference_offset_db])
 factor=np.array([min(1.25,max(.30,10**(float(p-e._tx_ref_dbm)/10)))*(1.-d) for p,d in zip(e.tx_power_dbm,e.drag_penalty)])
 par=np.column_stack([e.dev_class,e.deadline_steps,e.sampling_hz,hz,e.bits_per_sample,np.array(e._prio_w)[e.dev_class],factor,10**(e.tx_power_dbm/10)/1e6,e.energy_per_bit,e.battery_cap_j])
 H=800 if drain else 300
 U=np.zeros((E,H)) if isrule else draws(s,name,sc,E,H)
 R=np.empty((E,16));D=np.empty((E,n,4));tr=np.full((E,H),-1,np.int32)
 shield=mode not in ['off','plain','fixed','lag','legacy','alt_plain','alt_fixed','alt_lag','host_plain','host_fixed','host_lag','local_off']
 if isrule:shield=10 if rule=='PF' else 11
 states=[]
 @C.CFUNCTYPE(None,C.c_int)
 def branch(restore):
  if restore:e.rng.bit_generator.state=states.pop()
  else:states.append(e.rng.bit_generator.state)
 arrays=[par,ch,context,goals,w,U,R,D,tr]
 assert all(a.flags.c_contiguous for a in arrays)
 code=lib.simulate(e.rng.bit_generator.ctypes.bit_generator,n,E,300,H-300,int(shield),int(bool(sw)),int(exogenous),*[a.ctypes.data for a in arrays],branch)
 assert code==0 and not states
 arr,cmp,rej,pend,exp,sch,intr,bits,fair,offered,lost,remain,midcmp,midrej,midbits,Hs=R.T
 assert np.all(arr>0) and np.all(D[:,:,0].sum(1)==arr)
 metrics=dict(blocking_prob=rej/arr,interrupt_prob=intr/np.maximum(sch,1),deadline_exposure_rate=exp/arr,service_success_rate=cmp/arr,jain_fairness=fair,throughput_mbps=(midbits if drain else bits)/300000,utilization=(midbits if drain else bits)/5400000)
 v=np.array([weighted_violation_score(dict(zip(metrics,r)),k2) for r in zip(*metrics.values())])
 demand=D[:,:,0].sum(0);success=D[:,:,1].sum(0);rates=success[demand>0]/demand[demand>0]
 summary=dict(mode=mode,seed=s,intent=name,scenario=sc,n=n,scale=scale,switch=sw,drain=drain,exogenous=exogenous,episodes=E,fingerprint=fingerprint,
 weighted_violation_mean=v.mean(),weighted_violation_cvar95=_cvar_upper(v),service_success_rate_mean=(cmp/arr).mean(),blocking_mean=(rej/arr).mean(),deadline_exposure_mean=(exp/arr).mean(),unfinished_rate_mean=(pend/arr).mean(),interruption_mean=metrics['interrupt_prob'].mean(),throughput_mean_mbps=metrics['throughput_mbps'].mean(),fairness_mean=fair.mean(),device_success_p10=np.quantile(rates,.1),arrivals=arr.mean(),offered_mbps=offered.mean()/300000,payload_residual_max_bits=max(abs(offered-lost-bits-remain)),request_residual_max=max(abs(arr-cmp-rej-pend)),second_half_completions=None if drain else (cmp-midcmp).mean(),second_half_mbps=None if drain else (bits-midbits).mean()/150000,slots_mean=Hs.mean())
 return summary,R,D,tr,v
if __name__=='__main__':
 t=time.time();a,R,D,tr,v=simulate();print(time.time()-t,a)
 for x in csv.DictReader(open('evidence/v44ec300_final_static.csv')):
  if x['scheme']=='Intent-PPO-CMDP' and x['intent']==names[0] and x['scenario']=='nominal' and x['seed']=='11':print({k:x[k] for k in a if k in x})
