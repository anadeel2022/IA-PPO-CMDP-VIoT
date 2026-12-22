from pathlib import Path
import subprocess
text=Path('fast.cpp').read_text()
code="""if(shield==15&&num>0){
    // Conditional expected timely completions weighted by each current deficit.
    // Break ties by expected useful bits. No knowledge of the next channel draw.
    auto gain=[&](int id,double factor,double offset,int copies){
      auto &v=d[id];double db=v.db+offset,p=clamp(1./(1+exp(-db/3.)),.01,.999);
      double prob=1-pow(1-p,copies);
      double cap=nearbyint(min(6.,log2(1+pow(10.,db/10)))*1e6*.001)*factor*v.powScale;
      cap=max(0.,min(cap,(v.battery-v.epabit*copies*factor)/v.energybit));
      double left=cap;int ok=0;
      for(const auto &r:v.q){left-=r.bits;if(left< -1e-9)break;if(!r.exposed)ok++;}
      return make_pair(v.debt*prob*ok,prob*min(cap,v.bits));
    };
    pair<double,double> best={-1,-1};
    auto take=[&](int decision,pair<double,double> z){if(z>best){best=z;act=decision;}};
    int q=a[0];for(int j=1;j<m;j++)if(d[a[j]].prot>d[q].prot)q=a[j];
    for(int k=0;k<num;k++){
      int i=idx[k];take(5*k+1,gain(i,1,0,1));take(5*k+2,gain(d[i].prot>=.90*d[q].prot?i:q,.9,2,2));
      int l=0;double other=0;for(int j=0;j<m;j++)if(a[j]!=i){b[l++]=a[j];other+=d[a[j]].served;}
      for(int j=0;j<l;j++){auto &v=d[b[j]];v.co=1.2*v.ratio+.8*v.prio+.5*max(0.,1.-v.served/max(1.,other/l));}
      stable_sort(b.begin(),b.begin()+l,[&](int x,int y){return d[x].co>d[y].co;});
      auto g=gain(i,.92,-1.5,1);
      for(int j=0;j<min(l,2);j++){auto z=gain(b[j],.92,-1.5,1);g.first+=z.first;g.second+=z.second;}
      take(5*k+3,g);
    }
   }else """
assert text.count('if(shield==14&&num>0)')==1
Path('extended.cpp').write_text(text.replace('if(shield==14&&num>0)',code+'if(shield==14&&num>0)'))
subprocess.run(['bash','-c',Path('compile.sh').read_text().replace('fast.cpp','extended.cpp').replace('fast.so','extended.so')],check=True)
