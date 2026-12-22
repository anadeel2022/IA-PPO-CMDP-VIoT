from eval4 import *
import subprocess
def build():
 s=Path('fast.cpp').read_text()
 s=s.replace('auto f=obs+80*t','auto f=obs+80*(ep*(T+follow)+t)')
 s=s.replace('double* logdata,float* obs','double* logdata,float* obs')
 s=s.replace('double debt=0','double debt=0')
 s=s.replace('v.arr++;arr++;','deviceout[(ep*(T+1)+max(t,0))*2]++;v.arr++;arr++;')
 s=s.replace('if(!r.exposed)v.timely++;','if(!r.exposed){v.timely++;deviceout[(ep*(T+1)+max(r.start,0))*2+1]++;}')
 i=s.index('   if(t==T-1||t==T+follow-1)');j=s.index('   h=t+1;',i);s=s[:i]+s[j:]
 Path('cohort.cpp').write_text(s)
 subprocess.run(['bash','-c',Path('compile.sh').read_text().replace('fast.cpp','cohort.cpp').replace('fast.so','cohort.so')],check=True)
def run(j):
 s,k=j;stream=s+40000;seq=stream*100+20+k//75;T=900;E=40;H=1250
 pr=np.zeros(T,np.int32);pr[k:]=1+(np.arange(T-k)//k)%2
 p,ch=params(stream,'mixed_stress',24);w=weights4(s,'full')
 # Generate identical observation-period draws to the first episode then independent extra follow-up draws.
 rng=np.random.default_rng([stream,seq,423]);U=np.random.default_rng([stream,seq,524]).random((E,H))
 L=np.zeros((E,H,12));O=np.empty((E,H,80),np.float32);tr=np.empty((E,H),np.int32);R=np.empty((E,16));out={}
 for m,context in [('full',ctx),('held',np.repeat(ctx[:1],3,axis=0))]:
  D=np.zeros((E,T+1,2));rng=np.random.default_rng([stream,seq,423])
  arrays=[p,ch,context,goals,w,U,R,D,tr,L,O,pr]
  assert lib.simulate(rng.bit_generator.ctypes.bit_generator,24,E,T,350,1,0,1,*[a.ctypes.data for a in arrays],0)==0
  np.testing.assert_array_equal(D[:,:,0].sum(1),R[:,0])
  np.testing.assert_array_equal(D[:,:,1].sum(1),R[:,0]-R[:,4])
  if m=='full':
   A=D[:,:,0].copy();trace=tr[:,:k].copy()
   net=ActorCritic(60,20);net.load_state_dict(torch.load(f'models/{s}_full.pt',weights_only=True)['state']);o=torch.tensor(O[:,:T]);mask=o[:,:,60:].bool()
   with torch.no_grad():
    def probs():return net(o[:,:,:60])[0].masked_fill(~mask,-1e30).softmax(-1)
    v=probs();o[:,:,45:60]=torch.tensor(ctx[0]);b=probs()
    tv=(v-b).abs().sum(-1).numpy()*.5
    def sample(x):return (x.cumsum(-1).numpy()<U[:,:T,None]).sum(-1)
    changed=sample(v)!=sample(b)
  else:
   np.testing.assert_array_equal(A,D[:,:,0]);np.testing.assert_array_equal(trace,tr[:,:k])
  for a,name in [(1,'rel'),(2,'lat')]:
   ix=np.arange(k,T,k);ix=ix[pr[ix]==a]
   for lo,hi,win in [(0,25,'early'),(k-25,k,'late'),(0,k,'all')]:
    z=D[:,ix[:,None]+np.arange(lo,hi)].sum((1,2))
    out[m+'_'+name+'_'+win]=z
   if m=='full':
    early=ix[:,None]+np.arange(25)
    out[name+'_TV']=tv[:,early].mean(2)
    out[name+'_delay']=np.argmax(np.concatenate([changed[:,early],np.ones((E,len(ix),1),bool)],axis=2),axis=2)
 np.savez_compressed(f'cohort/{s}_{k}.npz',**out);print(s,k)
if __name__=='__main__':
 Path('cohort').mkdir(exist_ok=True)
 build()
 lib=C.CDLL(str(root/'cohort.so'));lib.simulate.argtypes=[P]+[C.c_int]*7+[P]*12+[C.c_int]
 with Pool(2) as pool:list(pool.imap_unordered(run,[(s,k) for s in range(101,125) for k in [75,150]]))
