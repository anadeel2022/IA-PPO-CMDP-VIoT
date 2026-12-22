import hashlib,pathlib,zipfile
P=pathlib.Path
files=sorted(x for x in P('.').rglob('*') if x.is_file() and x.suffix in ['.py','.cpp','.pt','.md','.npz','.csv','.sh','.log','.pdf','.txt'] and x.name!='SHA256SUMS.txt' and '__pycache__' not in x.parts)
m=P('SHA256SUMS.txt')
m.write_text(''.join(hashlib.sha256(x.read_bytes()).hexdigest()+'  '+str(x)+'\n' for x in files))
out=P('/mnt/data/CAEE_Evidence_04.zip')
with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED,compresslevel=5) as z:
 for x in files+[m]:z.write(x)
with zipfile.ZipFile(out) as z:assert z.testzip() is None
print(out.stat().st_size,len(files))
