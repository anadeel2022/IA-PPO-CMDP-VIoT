from pathlib import Path
import numpy as np,pandas as pd
for f in Path('Raw').glob('*.npz'):
 if f.name.startswith(('switch','long')):continue
 p=f.with_suffix('.csv');d=pd.read_csv(p,float_precision='round_trip')
 with np.load(f) as ar:
  for i,r in d.iterrows():
   m=r['mode'];fields=list(ar[m+'_fields'])
   for key,name in [('V','tail'),('final_V','final_tail')]:
    if key in fields:
     v=ar[m][:,fields.index(key)];d.loc[i,name]=v[v>=np.quantile(v,.95)].mean()
 d.to_csv(p,index=False)
