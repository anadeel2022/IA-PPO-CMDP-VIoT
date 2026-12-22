from pathlib import Path
s=Path('fast.cpp').read_text()
def rep(a,b):
 global s
 assert s.count(a)==1,a
 s=s.replace(a,b)
rep('int* profiles,int persistent){','int* profiles,int persistent,double* aux){')
rep('profiles[min(t,T-1)]+1','profiles[max(0,min(t,T-1))]+1') # Initial requests arrive at t=-1
rep('(!shield|| (shield==2','((!shield||shield==5||shield==6)|| (shield==2')
# Correctly reproduce the *original* named MaxWeight policy, including fallback candidate slot 0.
rep('if(shield==14&&num>0){','''if(shield==7){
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
    auto logits=at::linear(at::relu(at::linear(at::relu(at::linear(input,w1,b1)),w2,b2)),w3,b3);
    const float* q=logits.data_ptr<float>();
    double u=uniforms[ep*(T+follow)+t],eps=clamp(goals[7],0.,1.);
    if(u<eps){int nvalid=0;for(bool p:allowed)nvalid+=p;
      int ix=min(nvalid-1,int(u/eps*nvalid));for(int j=0;j<20;j++)if(allowed[j]&&ix--==0){act=j;break;}
    }else{double best=-1.e99;for(int j=0;j<20;j++)if(allowed[j]&&q[j]>best){best=q[j];act=j;}}
   }else if(shield==14&&num>0){''')
rep('if(obs){auto f=obs+80*t;', '''if(shield==8||shield==9||shield==13){
    for(int j=0;j<20;j++)if(j%5==0||j%5==4)allowed[j]=false;
    if(!num)allowed[0]=true;
   }
   if(obs){auto f=obs+80*t;''')
rep('int mode=act%5,i=idx[act/5];','''auto minnorm=[&](){
    int ar[3]={},ti[3]={};for(auto &v:d){ar[v.cl]+=v.arr;ti[v.cl]+=v.timely;}
    double ans=1e9;for(int j=0;j<3;j++)if(ar[j])ans=min(ans,double(ti[j])/ar[j]/goals[2*intent+1]);
    return ans==1e9?0.:ans;
   };
   double pre=aux?minnorm():0.,dqnp=0.;
   int mode=act%5,i=idx[act/5];''')
rep('if(!r.exposed)v.timely++;else late++;','''if(!r.exposed){v.timely++;if(aux){
       const double prio[]={3.,1.8,1.};double slack=max(0.,double(v.deadline-(t+1-r.start))/v.deadline);
       dqnp+=prio[v.cl]*log2(1.+slack);
    }}else late++;''')
rep('copy(row,row+12,logdata+12*(ep*(T+follow)+t));','''copy(row,row+12,logdata+12*(ep*(T+follow)+t));
   if(aux){auto p=aux+3*(ep*(T+follow)+t);p[0]=dqnp;p[1]=deltaE;p[2]=minnorm()-pre;}''')
Path('modern.cpp').write_text(s)
