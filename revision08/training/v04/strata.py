from analyse4 import *
d=pd.read_csv(p/'static_cells.csv')
for col in ['k','scenario']:
 for v,x in d.groupby(col):
  g=x.groupby(['mode','seed']).mean(numeric_only=True)
  for a,b in [('full','blind'),('zero','instant'),('full','zero')]:
   for ep in ['V','tail','timely_cut','completion','exposure','interrupt']:
    test(g,col+'_'+str(v),a,b,ep)
pd.DataFrame(effects).to_csv(p/'strata.csv',index=False)
