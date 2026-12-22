from core import *
from viot_agentic_intent import local_step_violation,intent_outcome_pressure
class Link:
 def __init__(self,rng):self.parent=rng
 def __getattr__(self,k):return getattr(self.parent,k)
 def random(self):return self.values[self.current]
for k in range(3):
 for sc in ('mixed_stress','admission_pressure'):
  s=215+k;torch.manual_seed(s);net=ActorCritic(60,20);w=flat(net);pr=np.full(150,k,np.int32)
  L,D,tr,O=sim(s,sc,pr,w,training=True)
  e=setup(s,names[k],sc,24,1.,'');e.steps_per_ep=150;e.configure_admission_shield(True,age_fraction=.7,queue_guard=.35)
  e.rng=Link(np.random.default_rng([s,0,423]));orig=e._attempt_service
  def attempt(i,*a,**kw):
   e.rng.current=i
   r=orig(i,*a,**kw)
   if e.request_queues[i] and e.request_queues[i][0].bits_remaining<e.bits_per_sample[i]:e.request_queues[i][0].admitted=True
   return r
  e._attempt_service=attempt
  obs,_=e.reset();risk=[];rw=[]
  for t,act in enumerate(tr[0]):
   np.testing.assert_allclose(obs,O[t,:60],atol=1e-6)
   np.testing.assert_array_equal(e.get_action_mask(),O[t,60:])
   e.rng.values=e.rng.parent.random(24)
   obs,r,done,info=e.step(int(act));v=local_step_violation(info,ks[k]);o=intent_outcome_pressure(info,ks[k])
   risk.append(.55*v+.45*o);b=np.array(risk[-45:]);m=b.mean();q=b[b>=np.quantile(b,.9)].mean()
   safe=info['deadline_exposure_rate']<=targets[k,2] and info['blocking_rate_so_far']<=targets[k,0] and info['interruption_rate_so_far']<=targets[k,1]
   rw.append(r-.30*(.45*v+.4*o+.15*m)-.18*max(0,q-m)+.012*safe*np.tanh(info['throughput']/1e6/targets[k,4]))
   np.testing.assert_allclose(r,L[0,t,0],atol=1e-9,err_msg=str(t))
  np.testing.assert_allclose(rw,reward(L[0],pr,'full'),atol=1e-9)
  print(k,sc,'passed')
pr=np.repeat(np.arange(3,dtype=np.int32),50)
assert np.unique(ctx,axis=0).shape[0]==3
for mode in set(main+grid+['held','open','never','plain_on','fixed_on']):
 L,D,tr,O=sim(303,'mixed_stress',pr,w,training=True,vector=mode)
 expected=np.zeros_like(ctx[pr]) if mode=='blind' else np.repeat(ctx[:1],150,axis=0) if mode=='held' else ctx[pr]
 np.testing.assert_array_equal(O[:,45:60],expected.astype('float32'))
 print(mode,'profile check passed')
