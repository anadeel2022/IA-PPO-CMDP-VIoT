// Frozen actor evaluation path for the specific 4-candidate, 3-channel paper configuration.
#include <cstdint>
#include <immintrin.h>
#include <algorithm>
#include <vector>
#include <deque>
#include <cmath>
#include <numeric>
#include <array>
#include <cassert>
using namespace std;
extern "C" {
double random_normal(void*,double,double);
double random_rayleigh(void*,double);
double random_standard_uniform(void*);
int64_t random_poisson(void*,double);
}
struct Request{double bits;int start;bool admitted=false,exposed=false;};
struct Device {
 int cl,deadline;double hz,hz2,size,prio,powScale,epabit,energybit,cap,drag;
 deque<Request> q;double served=0,bits=0,battery=0,db=0,ratio=0,urg=0,mw=0,fc=0,co=0,prot=0;
 double debt=0,ewma=1,prev=0;int timely=0;int age=0,arr=0,cmp=0,rej=0;
};
extern "C" int simulate(void* rng,int n,int episodes,int T,int follow,int shield,int switching,int independent,
 double* par,double* channel,float* ctx,double* goals,float* weights,double* uniforms,double* result,double* deviceout,int* trace,double* logdata,float* obs,int* profiles,int persistent,double* aux,void (*branch)(int)){

 float x[60]={},a1[128],a2[128],q[20];
 auto infer=[&](){
  auto layer=[](const float* in,const float* w,float* out,int n,int m){
   for(int i=0;i<m;i++){
    __m256 sum=_mm256_setzero_ps(); int j=0;
    for(;j+8<=n;j+=8)sum=_mm256_fmadd_ps(_mm256_loadu_ps(in+j),_mm256_loadu_ps(w+n*i+j),sum);
    __m128 v=_mm_add_ps(_mm256_castps256_ps128(sum),_mm256_extractf128_ps(sum,1));
    if(j<n)v=_mm_add_ps(v,_mm_mul_ps(_mm_loadu_ps(in+j),_mm_loadu_ps(w+n*i+j)));
    v=_mm_hadd_ps(v,v);v=_mm_hadd_ps(v,v);
    float val=_mm_cvtss_f32(v)+w[n*m+i];out[i]=m==20?val:max(0.f,val);
   }
  };
  layer(x,weights,a1,60,128);layer(a1,weights+7808,a2,128,128);layer(a2,weights+24320,q,128,20);
 };
 vector<Device> d(n);
 double sz=0;int count[3]={};
 for(int i=0;i<n;i++){
  auto &v=d[i];double *p=par+10*i;
  v.cl=p[0];v.deadline=p[1];v.hz=p[2];v.hz2=p[3];v.size=p[4];v.prio=p[5];v.powScale=p[6];v.epabit=p[7];v.energybit=p[8];v.cap=p[9];sz+=v.size;count[v.cl]++;
 }
 for(int j=0;j<3;j++)x[10+j]=float(double(count[j])/n);
 vector<int>a(n),b(n);vector<double>successDraw(n);
 for(int ep=0;ep<episodes;ep++){
  int arr=0,cmp=0,rej=0,expd=0,sch=0,intr=0,used=0,pending=0,late=0;double bits=0,offered=0,lost=0;
  auto enqueue=[&](Device &v,int t,int num){while(num-->0){v.q.push_back({v.size,t});if(shield>=12)v.debt+=goals[2*profiles[max(0,min(t,T-1))]+1];v.arr++;arr++;pending++;v.bits+=v.size;offered+=v.size;}};
  for(auto &v:d){
   v.debt=0;v.timely=0;v.ewma=1;v.prev=0;v.q.clear();v.battery=v.cap;v.bits=v.served=0;v.arr=v.cmp=v.rej=0;
   enqueue(v,-1,min(2,int(random_poisson(rng,min(v.hz*0.1,2.)))));
  }
  auto radio=[&](bool stress){
   auto c=channel+(stress?3:0);
   for(auto &v:d){
    double db=random_normal(rng,c[0],c[1]);db+=random_normal(rng,0,4);
    double amp=random_rayleigh(rng,1);db+=10*log10(max(amp*amp,1.e-12));db+=random_normal(rng,c[2],3);
    v.db=clamp(db,-20.,40.);
   }
  };
  radio(false);
  // Keep a separate branch after the measurement horizon for RNG-preserving follow-up.
  int h=T;int baseline_cmp=0,baseline_rej=0;double baseline_bits=0;
  for(int t=0;t<T+follow;t++){
   if(t==T){branch(0);baseline_cmp=cmp;baseline_rej=rej;baseline_bits=bits;}
   int m=0;double sum=0,ss=0,old=0,ages=0,sinr=0;
   for(int i=0;i<n;i++){
    auto &v=d[i];sinr+=v.db;
    if(v.bits<=0)continue;
    a[m++]=i;sum+=v.bits;ss+=v.served;v.age=t-v.q.front().start;v.ratio=double(v.age)/v.deadline;old=max(old,v.ratio);ages+=v.ratio;
   }
   double scale=max(1.,ss/max(1,m));
   int idx[4]={-1,-1,-1,-1},num=0;
   auto add=[&](int i){if(num<4&&find(idx,idx+num,i)==idx+num)idx[num++]=i;};
   if(m){
    for(int j=0;j<m;j++){
     auto &v=d[a[j]];
     v.urg=2.2*v.prio+3*v.ratio+0.35*log1p(v.bits/1000.);
     v.mw=v.prio*(1.+v.age)*log1p(v.bits)*clamp((v.db+20.)/30.,0.15,2.);
     v.fc=.55*max(0.,1.-v.served/scale)+.45*((v.db+20.)/60.);
     v.prot=4*v.prio+4.5*v.ratio+.25*log1p(v.bits);
    }
    auto best=[&](auto key){int q=a[0];for(int j=1;j<m;j++)if(d[a[j]].*key>d[q].*key)q=a[j];return q;};
    add(best(&Device::urg));add(best(&Device::ratio));add(best(&Device::mw));add(best(&Device::fc));
    while(num<min(m,4)){
     int q=-1;for(int j=0;j<m;j++)if(find(idx,idx+num,a[j])==idx+num&&(q<0||d[a[j]].urg>d[q].urg))q=a[j];add(q);
    }
   }
   x[0]=double(m)/n;x[1]=tanh(sum/(4*sz));x[2]=min(old,2.)/2;x[3]=min(ages/max(1,m),2.)/2;
   x[4]=tanh(sinr/n/20);x[5]=double(sch-intr)/max(1,sch);x[6]=double(rej)/max(1,arr);x[7]=double(expd)/max(1,arr);
   x[8]=double(cmp)/max(1,arr);x[9]=min(1.,double(used)/max(1,t));
   int intent=profiles[min(t,T-1)];
   copy(ctx+intent*15,ctx+intent*15+15,x+45);
   fill(x+13,x+45,0.f);
   bool allowed[20]={};
   for(int k=0;k<4;k++){
    allowed[5*k]=true;if(k>=num)continue;
    auto &v=d[idx[k]];auto &r=v.q.front();float* f=x+13+8*k;
    f[0]=1;f[1]=v.prio/1.4;f[2]=tanh(v.bits/(4*v.size));f[3]=min(v.ratio,2.)/2;f[4]=tanh(v.db/20);
    f[5]=v.battery/v.cap;f[6]=(clamp(1.-v.served/scale,-1.,1.)+1)/2;f[7]=r.admitted;
    allowed[5*k+1]=allowed[5*k+2]=allowed[5*k+3]=true;
    allowed[5*k+4]=!r.admitted&&((!shield||shield==5||shield==6)|| (shield==2&&double(rej+1)/max(1,arr)<=goals[2*intent])||
   (shield==3&&v.cl==2&&v.age<.70*v.deadline&&double(m)/n>=.35)||
   (shield==1&&v.cl==2&&v.age<.70*v.deadline&&double(m)/n>=.35&&
      double(rej+1)/max(1,arr)<=goals[2*intent]&&double(cmp+pending-1)/max(1,arr)>=goals[2*intent+1]));
   }
   if(shield==8||shield==9||shield==13){
    for(int j=0;j<20;j++)if(j%5==0||j%5==4)allowed[j]=false;
    if(!num)allowed[0]=true;
   }
   if(obs){auto f=obs+80*t;copy(x,x+60,f);copy(allowed,allowed+20,f+60);}
   int act=0;
   if(shield==7){
    if(m){
     int jbest=a[0];double best=-1;
     const double prio[]={3.,1.8,1.};
     for(int j=0;j<m;j++){auto &v=d[a[j]];
      double z=prio[v.cl]*(1.+v.age)*log1p(v.bits)*clamp((v.db+20.)/30.,.15,2.);
      if(z>best){best=z;jbest=a[j];}
     }
     int k=0;for(int j=0;j<num;j++)if(idx[j]==jbest)k=j;
     auto &v=d[jbest];int md=(v.ratio>=.70||(v.cl==0&&v.db<0))?2:m>=2?3:1;
     act=5*k+md;
    }
   }else if(shield==5||shield==8){
    infer();
    
    double u=uniforms[ep*(T+follow)+t],eps=clamp(goals[7],0.,1.);
    if(u<eps){int nvalid=0;for(bool p:allowed)nvalid+=p;
      int ix=min(nvalid-1,int(u/eps*nvalid));for(int j=0;j<20;j++)if(allowed[j]&&ix--==0){act=j;break;}
    }else{double best=-1.e99;for(int j=0;j<20;j++)if(allowed[j]&&q[j]>best){best=q[j];act=j;}}
   }else if(shield==14&&num>0){
    int k=0;for(int j=1;j<num;j++)if(d[idx[j]].deadline-d[idx[j]].age<d[idx[k]].deadline-d[idx[k]].age)k=j;
    act=5*k+((d[idx[k]].ratio>=goals[6])?2:(m>=2?3:1));
   }else if(shield>=12&&num>0){
     int order[4]={0,1,2,3},nd[4],l=0;
     auto slack=[&](int j){auto &v=d[idx[j]];return v.deadline-v.age;};
     auto debt=[&](int j){return d[idx[j]].debt;};
     stable_sort(order,order+num,[&](int j,int k){return debt(j)==debt(k)?slack(j)<slack(k):debt(j)>debt(k);});
     for(int j=0;j<num;j++)if(!l||slack(order[j])<slack(nd[l-1]))nd[l++]=order[j];
     int k=nd[0];
     if(shield==13){
      double u=uniforms[ep*(T+follow)+t];
      for(int j=0;j<l;j++){
       k=nd[j];if(j+1==l||debt(k)<=0)break;
       u-=1.-debt(nd[j+1])/debt(k);if(u<0)break;
      }
     }
     act=5*k+((d[idx[k]].ratio>=goals[6])?2:(m>=2?3:1));
   }else if(shield>=10){
     // PF and M-LWDF adapted to the common four candidates. Fixed warm-start EWM rate.
     double best=-1;
     for(int k=0;k<num;k++){
      auto &v=d[idx[k]];
      double rate=nearbyint(min(6.,log2(1+pow(10.,v.db/10)))*1e6*.001)*v.powScale;
      double score=rate/max(1.e-9,v.ewma);
      if(shield==11)score*=(-log(.01))*v.ratio;
      if(score>best){best=score;act=5*k+((v.ratio>=goals[6])?2:(m>=2?3:1));}
     }
   }else{
   infer();
   float pr[20],peak=*max_element(q,q+20),all=0;for(int j=0;j<20;j++)all+=(pr[j]=expf(q[j]-peak));for(auto &p:pr)p/=all;double tot=0;
   for(int j=0;j<20;j++)if(allowed[j])tot+=pr[j];
   double u=uniforms[ep*(T+follow)+t]*tot;
   for(int j=0;j<20;j++)if(allowed[j]){act=j;u-=pr[j];if(u<0)break;}
   }
   auto minnorm=[&](){
    int ar[3]={},ti[3]={};for(auto &v:d){ar[v.cl]+=v.arr;ti[v.cl]+=v.timely;}
    double ans=1e9;for(int j=0;j<3;j++)if(ar[j])ans=min(ans,double(ti[j])/ar[j]/goals[2*intent+1]);
    return ans==1e9?0.:ans;
   };
   double pre=aux?minnorm():0.,dqnp=0.;
   int mode=act%5,i=idx[act/5];
   
   if(trace)trace[ep*(T+follow)+t]=(act/5)*5+mode;
   double deltaE=0,weighted=0,startBits=bits;int intr0=intr,late0=late;
   if(independent)for(auto &z:successDraw)z=random_standard_uniform(rng);
   auto serve=[&](int id,double factor,double offset,int copies){
    Device &v=d[id];v.q.front().admitted=true;sch++;used+=copies;
    double db=v.db+offset;double p=clamp(1./(1+exp(-db/3.)),.01,.999);
    double cost=v.epabit*copies*factor;
    if(v.battery<=0){intr++;return;}
    if((independent?successDraw[id]:random_standard_uniform(rng))>1-pow(1-p,copies)){deltaE+=min(v.battery,.25*cost);v.battery=max(0.,v.battery-.25*cost);intr++;return;}
    double avail=nearbyint(min(6.,log2(1+pow(10.,db/10)))*1e6*.001)*factor*v.powScale;
    if(avail<=0||cost>=v.battery){intr++;return;}
    avail=min(avail,(v.battery-cost)/v.energybit);
    double sent=0;
    while(avail>1.e-9&&!v.q.empty()){
     auto &r=v.q.front();r.admitted=true;double part=min(r.bits,avail);sent+=part;r.bits-=part;avail-=part;
     if(r.bits<=1.e-9){if(shield>=12&&!r.exposed)v.debt=max(0.,v.debt-1.);if(!r.exposed){v.timely++;if(aux){
       const double prio[]={3.,1.8,1.};double slack=max(0.,double(v.deadline-(t+1-r.start))/v.deadline);
       dqnp+=prio[v.cl]*log2(1.+slack);
    }}else late++;cmp++;v.cmp++;pending--;v.q.pop_front();}
    }
    if(!sent){intr++;return;}
    weighted+=sent*v.prio;deltaE+=cost+sent*v.energybit;bits+=sent;v.served+=sent;v.battery=max(0.,v.battery-cost-sent*v.energybit);v.bits=v.q.empty()?0:max(0.,v.bits-sent);
   };
   if(mode==4){
    auto &v=d[i];auto &r=v.q.front();if(!r.exposed)expd++;
    v.bits=max(0.,v.bits-r.bits);lost+=r.bits;v.q.pop_front();if(v.q.empty())v.bits=0;rej++;v.rej++;pending--;
   }else if(mode==1)serve(i,1,0,1);
   else if(mode==2){
    int q=a[0];for(int j=1;j<m;j++)if(d[a[j]].prot>d[q].prot)q=a[j];
    serve(d[i].prot>=.90*d[q].prot?i:q,.9,2,2);
   }else if(mode==3){
    int l=0;double other=0;for(int j=0;j<m;j++)if(a[j]!=i){b[l++]=a[j];other+=d[a[j]].served;}
    for(int j=0;j<l;j++){auto &v=d[b[j]];v.co=1.2*v.ratio+.8*v.prio+.5*max(0.,1.-v.served/max(1.,other/l));}
    stable_sort(b.begin(),b.begin()+l,[&](int x,int y){return d[x].co>d[y].co;});
    serve(i,.92,-1.5,1);for(int j=0;j<min(l,2);j++)serve(b[j],.92,-1.5,1);
   }
   if(shield>=10)for(auto &v:d){v.ewma=.99*v.ewma+.01*(v.served-v.prev);v.prev=v.served;}
   bool stress=persistent||(t>=int(nearbyint(T*.35))&&t<int(nearbyint(T*.70)));
   if(t<T)for(auto &v:d)enqueue(v,t+1,random_poisson(rng,(stress?v.hz2:v.hz)*.001));
   for(auto &v:d)for(auto &r:v.q){if(r.start+v.deadline>t+1)break;if(!r.exposed){expd++;r.exposed=true;}}
   radio(stress);
   double sum2=0,db=0;int ageMax=0;
   for(auto &v:d){sum2+=v.served*v.served;db+=v.db;if(!v.q.empty())ageMax=max(ageMax,t+1-v.q.front().start);}
   double cap=3*nearbyint(min(6.,log2(1+pow(10.,db/n/10)))*1000.);
   double J=sum2?bits*bits/(n*sum2):0;
   double rew=weighted/max({1.,cap,bits-startBits})+.06*(J-.6)-.0002*deltaE-.35*(intr-intr0)-.2*(late-late0)-.03*(mode==2);
   if(i>=0){
     auto &v=d[i];rew-=.0025*v.age;
     if(mode==0)rew-=.1*(1+v.ratio)*v.prio;
     if(mode==4)rew+=v.cl==2?1.15*max(0.,double(m)/n-.35)+.20*min(1.,double(pending)/(2*n))-.06*v.prio-.08*min(v.ratio,2.):-.32*v.prio-.12*min(v.ratio,2.);
   }
   double row[]={clamp(rew,-5.,5.),double(arr),double(cmp),double(rej),double(expd),double(sch),double(intr),bits,double(ageMax),J,offered,lost};
   copy(row,row+12,logdata+12*(ep*(T+follow)+t));
   if(aux){auto p=aux+3*(ep*(T+follow)+t);p[0]=dqnp;p[1]=deltaE;p[2]=minnorm()-pre;}
   if(t==T-1||t==T+follow-1){
    for(int j=0;j<n;j++){auto &v=d[j];auto a=deviceout+10*(ep*n+j)+5*(t>=T);
      a[0]=v.arr;a[1]=v.cmp;a[2]=v.rej;a[3]=v.served;a[4]=v.timely;}
   }
   h=t+1;
   if(follow&&h>=T+follow){
     bool open=false;for(auto &v:d)if(!v.q.empty()&&v.q.back().start+v.deadline>h)open=true;
     if(!open)break;
     if(h==T+follow)return -2;
   }
   if(t==T/2-1){baseline_cmp=cmp;baseline_rej=rej;baseline_bits=bits;}
  }
  
  if(follow)branch(1);double squares=0,remain=0,check=0;int qc=0;
  for(int i=0;i<n;i++){auto &v=d[i];squares+=v.served*v.served;check+=v.served;
   for(auto &r:v.q){remain+=r.bits;qc++;}
   
  }
  if(arr!=cmp+qc+rej||qc!=pending||abs(check-bits)>1e-5||abs(offered-bits-lost-remain)>1.e-4)return -1;
  double vals[]={double(arr),double(cmp),double(rej),double(pending),double(expd),double(sch),double(intr),bits,squares?bits*bits/(n*squares):0,offered,lost,remain,double(baseline_cmp),double(baseline_rej),baseline_bits,double(h)};
  copy(vals,vals+16,result+ep*16);
 }
 return 0;
}
