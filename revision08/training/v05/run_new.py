from modern import *
if __name__=='__main__':
 while not Path('selection.json').exists():time.sleep(2)
 sel=json.loads(Path('selection.json').read_text())
 with Pool(6) as pool:list(pool.imap_unordered(train,[(s,m) for s in range(101,125) for m in [sel['dqnp'],sel['na']]]))
