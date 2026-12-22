from modern import *
from viot_agentic_runner import policy_max_weight
class Link:
 def __init__(self,rng):self.parent=rng
 def __getattr__(self,k):return getattr(self.parent,k)
 def random(self):return self.values[self.current]
def verify():
 for s in (22,23,24):
  for sc in ['nominal','mixed_stress']:
   pr=np.full(150,s%3,np.int32)
   w=weights(StandardQNet(60,20))
   L,D,tr,O,A=simulate(s,sc,pr,w,7,training=True)
   e=setup(s,names[s%3],sc,24,1.,'');e.steps_per_ep=150;e.configure_admission_shield(False)
   e.rng=Link(np.random.default_rng([s,0,423]));orig=e._attempt_service
   def attempt(i,*a,**kw):
    e.rng.current=i;r=orig(i,*a,**kw)
    if e.request_queues[i] and e.request_queues[i][0].bits_remaining<e.bits_per_sample[i]:e.request_queues[i][0].admitted=True
    return r
   e._attempt_service=attempt;obs,_=e.reset()
   for t,act in enumerate(tr[0]):
    a=policy_max_weight(e,obs,ks[s%3]);assert a==act,(s,sc,t,a,act)
    np.testing.assert_allclose(obs,O[t,:60],atol=1.e-6)
    e.rng.values=e.rng.parent.random(24);obs,r,done,info=e.step(int(act))
    np.testing.assert_allclose(r,L[0,t,0],atol=1.e-9)
   print(s,sc,'original MaxWeight 150 decisions matched')
   # Same full actor and original kernels must give identical actions and outcomes with common uniforms.
   for g in (0,1,4):
    new=simulate(s,sc,pr,w,g,training=True);old=sim(s,sc,pr,w,g,training=True)
    for j in range(4):np.testing.assert_array_equal(new[j],old[j])
   print(s,sc,'V04 gate 0,1,4 passed')
 # DQN inference match on 150-step rollouts, including dueling architecture.
 for net in [StandardQNet(60,20),DuelingQNet(60,20)]:
  L,D,tr,O,A=simulate(45,'mixed_stress',np.zeros(150,np.int32),weights(net),5,training=True)
  with torch.no_grad():a=net(torch.from_numpy(O[:,:60])).masked_fill(torch.from_numpy(O[:,60:])<.5,-1e9).argmax(1).numpy()
  np.testing.assert_array_equal(a,tr[0]);assert np.isfinite(A).all()
  print(type(net).__name__,'greedy mask passed')
 for gate in (8,9,13):
  pr=np.repeat(np.arange(3,dtype=np.int32),50)
  L,D,tr,O,A=simulate(45,'mixed_stress',pr,weights(StandardQNet(60,20)),gate,training=True,eps=.5)
  assert O[np.arange(150),60+tr[0]].all()
  assert (tr[0][O[:,0]>0]%5!=4).all() and (tr[0][O[:,0]>0]%5!=0).all()
  np.testing.assert_array_equal(O[:,45:60],ctx[pr])
  assert np.isfinite(A).all()
  print('dispatch and active profile passed',gate)
if __name__=='__main__':verify()
