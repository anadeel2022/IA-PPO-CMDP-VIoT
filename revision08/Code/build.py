from pathlib import Path
import numpy as np,subprocess
s=Path('modern.cpp').read_text();s=s[:s.index('#include')]+'''#include <cstdint>
#include <immintrin.h>
'''+s[s.index('#include <algorithm>'):]
s=s[:s.index(' auto tensor')]+'''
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
'''+s[s.index(' vector<Device>'):]
s=s.replace('auto logits=at::linear(at::relu(at::linear(at::relu(at::linear(input,w1,b1)),w2,b2)),w3,b3);','infer();').replace('const float* q=logits.data_ptr<float>();','').replace('auto probs=at::softmax(logits,-1);auto pr=probs.data_ptr<float>();','float pr[20],peak=*max_element(q,q+20),all=0;for(int j=0;j<20;j++)all+=(pr[j]=expf(q[j]-peak));for(auto &p:pr)p/=all;')
s=s.replace('double* aux){','double* aux,void (*branch)(int)){').replace('if(t==T){baseline','if(t==T){branch(0);baseline').replace('double squares=0','if(follow)branch(1);double squares=0')
Path('kernel.cpp').write_text(s)
p=Path(np.__path__[0])
subprocess.run(['g++','-O3','-march=native','-ffp-contract=off','-fPIC','-shared','kernel.cpp',str(p/'random/lib/libnpyrandom.a'),str(p/'_core/lib/libnpymath.a'),'-o','kernel.so'],check=True)
