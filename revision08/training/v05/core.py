from evaluate import *
from hiot_ppo import ActorCritic,_gae
import time
lib.simulate.argtypes=[P]+[C.c_int]*7+[P]*12+[C.c_int]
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
def flat(net):
 return np.concatenate([p.detach().numpy().ravel() for p in list(net.parameters())[:6]])
def sim(s,sc,pr,w,gate=1,E=1,n=24,follow=0,persistent=False,vector='normal',training=False,stream=0):
 par,ch=params(s,sc,n)
 context=np.zeros_like(ctx) if vector=='blind' else np.repeat(ctx[:1],3,axis=0) if vector=='held' else ctx
 T=len(pr);H=T+follow
 rng=np.random.default_rng([s,stream,423])
 U=np.random.default_rng([s,stream,524]).random((E,H))
 R=np.zeros((E,16));D=np.zeros((E,n,10));tr=np.zeros((E,H),np.int32);L=np.zeros((E,H,12));O=np.empty((T,80),np.float32) if training else None
 arrays=[par,ch,context,goals,w,U,R,D,tr,L,O,pr]
 assert all(a is None or a.flags.c_contiguous for a in arrays) and w.size==60*128+128+128*128+128+20*128+20 and pr.dtype==np.int32
 code=lib.simulate(rng.bit_generator.ctypes.bit_generator,n,E,T,follow,gate,0,1,*[a.ctypes.data if a is not None else None for a in arrays],int(persistent))
 assert code==0,code
 return L,D,tr,O
def reward(L,pr,mode):
 r,a,c,b,d,h,i,x,age,J,vol,l=L.T
 if mode=='plain':return r
 B,I,D,S,T,A=targets[pr].T
 dev=np.stack([(b-a*B)/(a+10)/B,(i-h*I)/(h+10)/I,(d-a*D)/(a+10)/D,(a*S-c)/(a+10)/S,1-x/1000/np.arange(1,len(a)+1)/T,age/A-.65],1).clip(0)
 nu=(W[pr]*dev[:,:5]).sum(1)/W[pr].sum(1)
 if mode=='fixed':return (r-.165*nu).clip(-5,5)
 omega=(alpha[pr]*dev).sum(1); z=.55*nu+.45*omega
 win={'instant':1,'w10':10,'w25':25,'w90':90}.get(mode,45)
 tail={'t05':.05,'t10':.10,'t30':.30,'full':.18,'blind':.18}.get(mode,0)
 ix=np.arange(len(a));start=(ix+1-win).clip(0);cs=np.r_[0,z.cumsum()]
 mu=(cs[1:]-cs[start])/(ix+1-start);excess=0
 if tail:
  buf=np.lib.stride_tricks.sliding_window_view(np.r_[np.full(44,-np.inf),z],45)
  u=np.sort(buf,axis=1);j=44-.10*np.minimum(ix,44);k=np.floor(j).astype(int)
  q=u[ix,k]+(j-k)*(u[ix,np.ceil(j).astype(int)]-u[ix,k])
  excess=np.maximum(0,np.where(buf>=q[:,None],buf,0).sum(1)/(buf>=q[:,None]).sum(1)-mu)
 ok=(b/a<=B)&(i/np.maximum(h,1)<=I)&(d/a<=D)
 return (r-.30*(.45*nu+.40*omega+.15*mu)-tail*excess+.012*ok*np.tanh(np.diff(x,prepend=0)/1000/T)).clip(-5,5)
main=['full','blind','zero','instant','fixed','plain']
grid=['zero','instant','w10','w25','w90','full','t05','t10','t30']
def train(job):
 s,mode=job;f=Path(f'models/{s}_{mode}.pt')
 if f.exists():return
 t0=time.time();torch.manual_seed(s);net=ActorCritic(60,20);rng=np.random.default_rng([s,45]);A=mode=='fixed'
 opt=torch.optim.Adam(net.parameters(),lr=.0002 if A else .0001)
 logs=[]
 for ep in range(600):
  i=rng.integers(3);sc=rng.choice(scs);pr=np.full(150,i,np.int32)
  if rng.random()<.8:pr[round(rng.choice([.35,.65])*150):]=(i+rng.integers(1,3))%3
  L,D,tr,O=sim(s,sc,pr,flat(net),int(mode not in ('fixed','plain')),training=True,stream=ep,vector=mode)
  rr=reward(L[0],pr,mode).clip(-2,2)
  obs=torch.from_numpy(O[:,:60]);mask=torch.from_numpy(O[:,60:]).bool();act=torch.from_numpy(tr[0]).long()
  assert mask[torch.arange(150),act].all()
  def forward(j):
   x,v=net(obs[j]);lp=x.masked_fill(~mask[j],-1e30).log_softmax(-1)
   return lp.gather(1,act[j,None]).flatten(),v.flatten(),-(lp.exp()*lp).sum(1).mean()
  with torch.no_grad():old,v,_=forward(slice(None))
  ret,adv=map(torch.from_numpy,_gae(rr,v.numpy(),np.arange(150)==149,.99,.95))
  ent=(.03-.022*ep/600) if A else (.04-.03*ep/600)
  for k in range(4):
   for j in torch.randperm(150).chunk(2):
    lp,y,H=forward(j);ratio=(lp-old[j]).exp()
    pg=-torch.minimum(ratio*adv[j],ratio.clamp(.85,1.15)*adv[j]).mean()
    vl=torch.maximum((y-ret[j])**2,(v[j]+(y-v[j]).clamp(-.25,.25)-ret[j])**2).mean()
    loss=pg+.5*vl-ent*H;opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),.5);opt.step()
  logs.append([rr.sum(),loss.item(),H.item()])
  if ep%150==149:print(s,mode,ep+1,round(time.time()-t0,2),flush=True)
 assert np.isfinite(logs).all() and np.isfinite(flat(net)).all()
 torch.save(dict(seed=s,mode=mode,state=net.state_dict(),history=torch.tensor(np.array(logs))),f.with_suffix('.tmp'));f.with_suffix('.tmp').replace(f)
if __name__=='__main__':
 from multiprocessing import Pool
 jobs=[(s,m) for s in range(71,76) for m in grid]+[(s,m) for s in range(101,125) for m in main]
 with Pool(7) as pool:list(pool.imap_unordered(train,jobs))
