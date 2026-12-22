from pathlib import Path
s=Path('strict.cpp').read_text()
def rep(a,b):
 global s
 assert s.count(a)==1,a
 s=s.replace(a,b)
rep('void (*branch)(int)','double* logdata,float* obs,int* profiles,int persistent')
rep('int age=0','int timely=0;int age=0')
rep('v.ewma=1;','v.timely=0;v.ewma=1;')
rep('int intent=switching&&t>T/2;', 'int intent=profiles[min(t,T-1)];')
rep('if(switching&&t==T/2&&mode==4&&shield&&(double(rej+1)/max(1,arr)>goals[2]||double(cmp+pending-1)/max(1,arr)<goals[3]))mode=1;', '')
rep('   int act=0;', '''   if(obs){auto f=obs+80*t;copy(x,x+60,f);copy(allowed,allowed+20,f+60);}
   int act=0;''')
rep('if(shield>=12&&num>0){','''if(shield==14&&num>0){
    int k=0;for(int j=1;j<num;j++)if(d[idx[j]].deadline-d[idx[j]].age<d[idx[k]].deadline-d[idx[k]].age)k=j;
    act=5*k+((d[idx[k]].ratio>=goals[6])?2:(m>=2?3:1));
   }else if(shield>=12&&num>0){''')
s=s.replace('>=goals[4]','>=goals[6]').replace('v.debt+=goals[1]','v.debt+=goals[2*profiles[min(t,T-1)]+1]')
rep('if(independent)for','''double deltaE=0,weighted=0,startBits=bits;int intr0=intr,late0=late;
   if(independent)for''')
rep('v.battery=max(0.,v.battery-.25*cost);','deltaE+=min(v.battery,.25*cost);v.battery=max(0.,v.battery-.25*cost);')
rep('cmp++;v.cmp++;','if(!r.exposed)v.timely++;else late++;cmp++;v.cmp++;')
rep('bits+=sent;','weighted+=sent*v.prio;deltaE+=cost+sent*v.energybit;bits+=sent;')
rep('bool stress=t>=','bool stress=persistent||(t>=')
rep('T*.70));','T*.70)));')
rep('   radio(stress);','''   radio(stress);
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
   if(t==T-1||t==T+follow-1){
    for(int j=0;j<n;j++){auto &v=d[j];auto a=deviceout+10*(ep*n+j)+5*(t>=T);
      a[0]=v.arr;a[1]=v.cmp;a[2]=v.rej;a[3]=v.served;a[4]=v.timely;}
   }''')
rep('branch(0);','')
rep('if(follow)branch(1);','')
rep('if(follow&&h>=T+250){','if(follow&&h>=T+follow){')
rep('double *o=deviceout+4*(ep*n+i);o[0]=v.arr;o[1]=v.cmp;o[2]=v.rej;o[3]=v.served;','')
Path('fast.cpp').write_text(s)
