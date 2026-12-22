from eval4 import *
src=Path('eval4.py').read_text().split('def job(j):')[1].split("if __name__")[0].replace("Path('raw')","Path('follow')").replace('for m in modes:',"for m in ['t05','w90','w25']:")
exec('def replay(j):'+src)
def follow(s):
 for m in ['t05','w90','w25']:train((s,m))
 for sc in static:
  for k in range(3):replay(('static',s,sc,k))
if __name__=='__main__':
 Path('follow').mkdir(exist_ok=True)
 with Pool(4) as pool:list(pool.imap_unordered(follow,range(101,125)))
