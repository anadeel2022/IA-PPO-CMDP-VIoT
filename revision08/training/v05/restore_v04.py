from core import train
from multiprocessing import Pool
if __name__=='__main__':
 with Pool(7) as p:list(p.imap_unordered(train,[(s,m) for s in range(101,125) for m in ['full','plain','fixed']]))
