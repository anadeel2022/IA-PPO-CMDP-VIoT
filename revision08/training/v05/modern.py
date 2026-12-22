from core import *
from hiot_ppo import _gae
from hiot_sota_dqn import StandardQNet,DuelingQNet
from multiprocessing import Pool
from copy import deepcopy
import torch.nn.functional as F
import pandas as pd
import argparse
modern=C.CDLL(str(root/'kernel5.so'))
modern.simulate.argtypes=lib.simulate.argtypes+[P]
NWEIGHTS=60*128+128+128*128+128+20*128+20
def weights(net):
 if isinstance(net,DuelingQNet): ps=list(net.feature.parameters())+list(net.advantage.parameters())
 else:ps=list(net.parameters())[:6]
 return np.concatenate([p.detach().numpy().ravel() for p in ps]).astype(np.float32)
def simulate(s,sc,pr,w,gate=0,E=1,n=24,follow=0,persistent=False,stream=0,training=False,eps=0.):
 par,ch=params(s,sc,n);T=len(pr);H=T+follow
 rng=np.random.default_rng([s,stream,423]);U=np.random.default_rng([s,stream,524]).random((E,H))
 R=np.zeros((E,16));D=np.zeros((E,n,10));tr=np.zeros((E,H),np.int32);L=np.zeros((E,H,12))
 O=np.empty((T,80),np.float32) if training else None
 aux=np.empty((E,H,3)) if training else None
 g=goals.copy();g[3,1]=eps
 arrays=[par,ch,ctx,g,w,U,R,D,tr,L,O,pr]
 assert all(a is None or a.flags.c_contiguous for a in arrays) and w.size==NWEIGHTS
 code=modern.simulate(rng.bit_generator.ctypes.bit_generator,n,E,T,follow,gate,0,1,*[a.ctypes.data if a is not None else None for a in arrays],int(persistent),aux.ctypes.data if aux is not None else None)
 assert code==0,code
 return L,D,tr,O,aux
def curriculum(rng):
 i=rng.integers(3);sc=rng.choice(scs);pr=np.full(150,i,np.int32)
 if rng.random()<.8:pr[round(rng.choice([.35,.65])*150):]=(i+rng.integers(1,3))%3
 return sc,pr
class Buffer:
 def __init__(self,cap=50000):
  self.x=np.empty((cap,80),np.float32);self.y=self.x.copy();self.a=np.empty(cap,np.int64);self.r=np.empty(cap,np.float32);self.d=np.empty(cap,np.float32);self.n=0;self.cap=cap
 def push(self,O,act,reward):
  n=len(O);ix=(np.arange(n)+self.n)%self.cap
  self.x[ix]=O;self.y[ix]=np.r_[O[1:],O[-1:]];self.a[ix]=act;self.r[ix]=reward;self.d[ix]=np.arange(n)==n-1;self.n+=n
 def sample(self,rng):
  ix=rng.choice(min(self.n,self.cap),128,replace=False)
  return tuple(map(torch.from_numpy,(self.x[ix],self.a[ix],self.r[ix],self.y[ix],self.d[ix])))
def atomic(f,data):
 torch.save(data,f.with_suffix('.tmp'));f.with_suffix('.tmp').replace(f)
def train(job):
 s,mode=job;f=Path('models')/f'{s}_{mode}.pt'
 if f.exists():return
 t0=time.time();torch.manual_seed(s);rng=np.random.default_rng([s,45]);rrng=np.random.default_rng([s,819])
 lag=mode=='lag';na=mode.startswith('na');dq=mode.startswith('dqnp');duel=mode=='duel'
 lr=0.0002 if lag else (.0003 if na and not mode.endswith('B') else .0001 if na else .0002 if dq and mode.endswith('B') else .0005)
 net=ActorCritic(60,20) if lag else DuelingQNet(60,20) if duel else StandardQNet(60,20)
 opt=torch.optim.Adam(net.parameters(),lr=lr)
 logs=[];lam=np.full(3,.4);buf=Buffer(10000 if na else 50000)
 if na:
  critics=[StandardQNet(60,20) for _ in range(2)];ct=[deepcopy(q) for q in critics];co=[torch.optim.Adam(q.parameters(),lr=lr) for q in critics]
 else:target=deepcopy(net) if not lag else None
 # NA-ORL uses 60 of the 600 episodes for AMIX-ND teacher traces. Equal budget.
 teacherX=[];teacherA=[]
 for ep in range(600):
  sc,pr=curriculum(rng);eps=max(.05,1.-.95*ep/420)
  gate=0 if lag else 13 if na and ep<60 else 9 if na else 8 if dq else 5
  L,D,tr,O,aux=simulate(s,sc,pr,weights(net),gate=gate,training=True,stream=ep,eps=eps if gate in (5,8) else 0.)
  act=tr[0];mask=O[:,60:].astype(bool);assert mask[np.arange(150),act].all()
  raw=L[0,:,0]
  if lag:
   l=L[0];g=np.stack((l[:,3]/l[:,1],l[:,6]/np.maximum(1,l[:,5]),l[:,4]/l[:,1]),1)-targets[pr,:3]
   rr=[]
   for z,b in zip(g,raw):
    lam=np.clip(lam+.012*z,0,25);rr.append(b-(lam*z.clip(0)).sum())
   rr=np.clip(rr,-2,2).astype(np.float32);obs=torch.from_numpy(O[:,:60]);mask=torch.from_numpy(mask);act=torch.from_numpy(act).long()
   def forward(j):
    x,v=net(obs[j]);lp=x.masked_fill(~mask[j],-1e30).log_softmax(-1)
    return lp.gather(1,act[j,None]).flatten(),v.flatten(),-(lp.exp()*lp).sum(1).mean()
   with torch.no_grad():old,v,_=forward(slice(None))
   ret,adv=map(torch.from_numpy,_gae(rr,v.numpy(),np.arange(150)==149,.99,.95))
   ent=.03-.022*ep/600
   for _ in range(4):
    for j in torch.randperm(150).chunk(2):
     lp,y,H=forward(j);ratio=(lp-old[j]).exp();pg=-torch.minimum(ratio*adv[j],ratio.clamp(.85,1.15)*adv[j]).mean()
     vl=torch.maximum((y-ret[j])**2,(v[j]+(y-v[j]).clamp(-.25,.25)-ret[j])**2).mean()
     loss=pg+.5*vl-ent*H;opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),.5);opt.step()
   logs.append([rr.sum(),loss.item(),float(lam.mean())]);continue
  if dq:
   # Priority-weighted positive slack at actual timely completions; penalize actual radio energy.
   # Normalize energy by 10^-4 J; mapping of the 2024 formula to radio request outcomes.
   rr=(aux[0,:,0]-.1*np.log2(1.+aux[0,:,1]/1e-4)).astype(np.float32)
  elif na:rr=aux[0,:,2].astype(np.float32) # class-level normalized timely-delivery potential change
  else:rr=raw.astype(np.float32)
  if na and ep<60:
   # Teacher and learned policy use the same dispatch-only mask.
   X=O.copy()
   teacherX.append(X);teacherA.append(act.copy());logs.append([rr.sum(),0.,0.])
   if ep==59:
    x=torch.from_numpy(np.concatenate(teacherX));a=torch.from_numpy(np.concatenate(teacherA)).long()
    for it in range(400):
     j=rrng.choice(len(x),128,replace=False)
     logits=net(x[j,:60]).masked_fill(x[j,60:]<.5,-1.e9)
     loss=F.cross_entropy(logits,a[j]);opt.zero_grad();loss.backward();opt.step()
    clone=f.with_suffix('.clone.pt');atomic(clone,{'state':net.state_dict(),'loss':float(loss.item()),'teacher_episodes':60})
   continue
  buf.push(O,act,rr);loss=torch.tensor(0.)
  # Rollout-batched learning for simulator efficiency, DQN original replay cadence ~one update/4 slots.
  # NA-ORL has 16 updates per episode, each with two critics and an actor update (48 gradient steps).
  iters=16 if na else (38 if ep%2==0 else 37)
  if buf.n>=1000:
   for it in range(iters):
    X,a,r,Y,done=buf.sample(rrng);x=X[:,:60];mask=X[:,60:].bool();y=Y[:,:60];m2=Y[:,60:].bool()
    if na:
     with torch.no_grad():
      lp=net(y).masked_fill(~m2,-1.e9).log_softmax(-1);p=lp.exp()
      boot=(p*torch.minimum(ct[0](y),ct[1](y))).sum(1)
      targetq=r+.99*(1-done)*boot
     for q,tgt,o in zip(critics,ct,co):
      loss=F.mse_loss(q(x).gather(1,a[:,None]).flatten(),targetq)
      o.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(q.parameters(),10.);o.step()
      with torch.no_grad():
       for pt,pq in zip(tgt.parameters(),q.parameters()):pt.lerp_(pq,.005)
     lp=net(x).masked_fill(~mask,-1.e9).log_softmax(-1);p=lp.exp()
     with torch.no_grad():Q=(critics[0](x)+critics[1](x))*.5
     loss=-(p*Q).sum(1).mean();opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),10.);opt.step()
    else:
     with torch.no_grad():
      q=target(y).masked_fill(~m2,-1.e9)
      boot=q.gather(1,net(y).masked_fill(~m2,-1.e9).argmax(1,keepdim=True)).flatten() if duel else q.max(1).values
      targetq=r+.99*(1-done)*boot
     loss=F.smooth_l1_loss(net(x).gather(1,a[:,None]).flatten(),targetq)
     opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),10.);opt.step()
   if not na and ((ep+1)*150)//500>(ep*150)//500:target.load_state_dict(net.state_dict())
  logs.append([rr.sum(),loss.item(),eps if not na else 0.])
  if (ep+1)%150==0:print(s,mode,ep+1,round(time.time()-t0,1),flush=True)
 assert np.isfinite(logs).all() and np.isfinite(weights(net)).all()
 atomic(f,dict(seed=s,mode=mode,weights=torch.from_numpy(weights(net)),state=net.state_dict(),history=torch.tensor(np.array(logs)),lr=lr))
 print('done',s,mode,round(time.time()-t0,1),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('phase',choices=['dev','main']);p.add_argument('--workers',type=int,default=7);a=p.parse_args()
 if a.phase=='dev':jobs=[(s,k) for s in range(71,76) for k in ['dqnpA','dqnpB','naA','naB']]
 else:
  sel=json.loads(Path('selection.json').read_text());jobs=[(s,k) for s in range(101,125) for k in [sel['dqnp'],sel['na'],'dqn','duel','lag']]
 with Pool(a.workers) as pool:list(pool.imap_unordered(train,jobs))
