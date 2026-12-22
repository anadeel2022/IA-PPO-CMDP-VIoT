from eval4 import *
import core
ext=C.CDLL(str(root/'extended.so'));ext.simulate.argtypes=core.lib.simulate.argtypes;core.lib=ext
rules['MW']=15
source=Path('eval4.py').read_text().split('def job(j):')[1].split("if __name__")[0]
source=source.replace("Path('raw')","Path('extra')").replace('for m in modes:',"for m in ['MW','EDF']:")
exec('def job(j):'+source)
if __name__=='__main__':
 Path('extra').mkdir(exist_ok=True)
 jobs=[('static',s,sc,k) for s in range(101,125) for sc in static for k in range(3)]+[('stress',s,sc,0) for s in range(101,125) for sc in ['nominal','admission_pressure','mixed_stress']]
 with Pool(2) as pool:list(pool.imap_unordered(job,jobs,chunksize=1))
