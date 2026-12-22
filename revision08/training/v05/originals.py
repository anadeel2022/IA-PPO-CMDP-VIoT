from modern import *
if __name__=='__main__':
 with Pool(3) as pool:list(pool.imap_unordered(train,[(s,m) for s in range(101,125) for m in ['dqn','duel','lag']]))
