from eval4 import *
if __name__=='__main__':
 jobs=[]
 for s in range(124,100,-1):
  items=[('static',s,sc,k) for sc in static for k in range(3)]+[('stress',s,sc,0) for sc in ['nominal','admission_pressure','mixed_stress']]+[('switch',s,'mixed_stress',k) for k in (75,150)]
  jobs.extend(items[::-1])
 with Pool(4) as pool:list(pool.imap_unordered(job,jobs,chunksize=1))
