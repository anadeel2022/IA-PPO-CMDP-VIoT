from core import *
from multiprocessing import Pool
import pandas as pd
rules={'PF':10,'MLWDF':11,'LDF':12,'AMIX':13,'EDF':14}
@functools.lru_cache(20)
def weights4(s,m):
 if m in rules:return np.zeros(60*128+128+128*128+128+20*128+20,np.float32)
 f=Path(f'models/{s}_{m}.pt')
 while not f.exists():time.sleep(2)
 data=torch.load(f,weights_only=True,map_location='cpu')
 assert data['seed']==s and data['mode']==m and data['history'].shape==(600,3)
 net=ActorCritic(60,20);net.load_state_dict(data['state']);return flat(net)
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
def job(j):
 phase,s,sc,k=j
 path=Path('raw')/f'{phase}_{s}_{sc}_{k}'
 if path.with_suffix('.csv').exists():return
 stream=10000*(['dev','static','stress','switch'].index(phase)+1)+s
 seq=stream*100+scs.index(sc)*10+(k if k<3 else k//75)
 if phase=='dev':modes=grid
 if phase=='static':modes=main+list(rules)+['never','fixed_on','plain_on']
 if phase=='stress':modes=['full','open','never','fixed','plain','fixed_on','plain_on',*rules]
 if phase=='switch':modes=['full','held','blind']
 E={'dev':60,'static':100,'stress':30,'switch':40}[phase]
 T={'stress':1500,'switch':900}.get(phase,300)
 pr=np.full(T,k if k<3 else 0,np.int32)
 if phase=='switch':pr[k:]=1+(np.arange(T-k)//k)%2
 follow=350 if phase=='stress' else 0
 p,_=params(stream,sc,24);out={};rows=[];initial=None
 for m in modes:
  mod={'open':'full','never':'full','held':'full','fixed_on':'fixed','plain_on':'plain'}.get(m,m)
  gate=rules.get(m,0 if m in ('open','plain','fixed') else 4 if m=='never' else 1)
  w=weights4(s,mod)
  L,D,tr,_=sim(stream,sc,pr,w,gate,E,follow=follow,persistent=phase=='stress',vector=m,stream=seq)
  A=L[:,T-1];N=A[:,1];Y=L[:,-1];border=D[:,:,:5].sum(1)
  np.testing.assert_allclose(border[:,:4],A[:,[1,2,3,7]],atol=1e-5)
  if initial is None:initial=L[:,:,[1,10]].copy()
  else:np.testing.assert_array_equal(initial,L[:,:,[1,10]])
  if gate==4 or m in rules:assert not A[:,3].any()
  rec=dict(seed=s,mode=m,scenario=sc,k=k,E=E)
  def save(data):
   out[m]=np.stack(list(data.values()),1)
   out['fields']=np.array(list(data))
   rows.append({**rec,**{z:x.mean() for z,x in data.items()}})
  if phase in ('dev','static'):
   v=score(A,k);rec['tail']=v[v>=np.quantile(v,.95)].mean()
   save(dict(V=v,completion=A[:,2]/N,exposure=A[:,4]/N,blocking=A[:,3]/N,interrupt=A[:,6]/np.maximum(1,A[:,5]),Mbps=A[:,7]/300000,J=A[:,9],timely_cut=border[:,4]/N))
  if phase=='stress':
   F=D[:,:,5:];tot=F.sum(1)
   np.testing.assert_allclose(tot[:,:4],Y[:,[1,2,3,7]],atol=1e-5)
   assert (tot[:,4]==N-Y[:,4]).all()
   Q=L[:,:,1]-L[:,:,2]-L[:,:,3]
   data=dict(active=A[:,2]/N,timely=tot[:,4]/N,final=tot[:,1]/N,blocked=tot[:,2]/N,pending=Q[:,T-1],growth=(Q[:,T-1]-Q[:,299])/1.2,residual=Q[:,-1]/N,Mbps=A[:,7]/1.5e6,offered=A[:,10]/1.5e6,J=A[:,9],interrupt=A[:,6]/np.maximum(A[:,5],1))
   for cl,name in enumerate(['safety','telemetry','best']):
    q=F[:,p[:,0]==cl].sum(1);assert min(q[:,0])>0
    for ix,z in [(1,'complete'),(2,'reject'),(4,'timely')]:data[name+'_'+z]=q[:,ix]/q[:,0]
   out[m+'_devices']=D
   save(data)
  if phase=='switch':
   if m=='full':ref=tr.copy();pre=L[:,:k].copy()
   if m=='held':np.testing.assert_array_equal(L[:,:k],pre)
   data={}
   for target,prefix in [(1,'rel'),(2,'lat')]:
    idx=np.array([j for j in range(k,T,k) if pr[j]==target])
    for a,b,lbl in [(0,25,'early'),(k-25,k,'late'),(0,k,'all')]:
     u=(L[:,idx+b-1]-L[:,idx+a-1]).sum(1)
     for z,num,den in [('exposed_per_arrival',4,1),('interrupt',6,5),('completed_per_arrival',2,1)]:
      data[prefix+'_'+lbl+'_'+z]=u[:,num]/np.maximum(1,u[:,den])
    data[prefix+'_first_change']=(ref[:,idx]!=tr[:,idx]).mean(1)
   save(data)
 np.savez_compressed(str(path)+'.npz',**out)
 pd.DataFrame(rows).to_csv(str(path)+'.csv',index=False)
 print(*j,flush=True)
if __name__=='__main__':
 jobs=[('dev',s,sc,k) for s in range(71,76) for sc in static for k in range(3)]
 for s in range(101,125):
  jobs.extend([('static',s,sc,k) for sc in static for k in range(3)]+[('stress',s,sc,0) for sc in ['nominal','admission_pressure','mixed_stress']]+[('switch',s,'mixed_stress',k) for k in (75,150)])
 with Pool(int(sys.argv[1])) as pool:list(pool.imap_unordered(job,jobs,chunksize=1))
