import fitz,glob,pandas as pd
from pathlib import Path
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.utils import simpleSplit
from reportlab.lib.colors import HexColor
for k,t in [('R',''),('B','-Bold')]:fm.registerFont(TTFont(k,'/usr/share/fonts/truetype/dejavu/DejaVuSans'+t+'.ttf'))
W,H=750,875
c=Canvas('CAEE_Figures_08.pdf',pagesize=(W,H));c.setTitle('IA-PPO-CMDP | Figures and results')
navy='#192D47';teal='#016A66';gray='#455970';vio='#7030A0'
def put(x,y,t,s=12,b=False,color=navy,r=False):
 c.setFillColor(HexColor(color));c.setFont('B' if b else 'R',s);(c.drawRightString if r else c.drawString)(x,H-y,t)
def box(y,h,col):
 c.setFillColor(HexColor(col));c.rect(33,H-y-h,684,h,stroke=0,fill=1)
def head(i,l,t):
 put(34,35,'IA-PPO-CMDP     /     '+l,11,1,teal);put(716,35,'24-SEED REVIEW     •     08',10,1,gray,True);box(47,1,'#C6D5DE');put(34,81,t,24,1)
 box(831,1,'#C6D5DE');put(34,851,'RSU-assisted vehicular IoT scheduling',10,False,gray);put(716,851,'%02d   /   10'%(i+1),10,1,gray,True)
 c.bookmarkPage(str(i));c.addOutlineEntry(t,str(i))
def para(y,t,s=13):
 for line in simpleSplit(t,'R',s,680):
  put(34,y,line,s);y+=s*1.4
 return y
def block(y,l,t,s=13):
 put(34,y,l,11,1,teal);return para(y+21,t,s)+10
head(0,'MATCHED EVALUATION','Nine policies across nine service conditions')
para(114,'The expanded static benchmark uses 24 paired seeds, three intents and three traffic patterns. Each policy ran 60 episodes of 300 slots per seed and condition. The nine conditions carry equal weight.')
a=pd.read_csv('Data/static.csv').set_index('mode')
names=['MaxWeight','DQN','Dueling DDQN','PPO','PPO-Lagrangian','PPO-CMDP','IA-PPO-CMDP','DQNP-inspired','NA-ORL-inspired']
cols=['V','tail','completion','timely','Mbps','interrupt','J']
xx=[231,308,392,468,545,639,709]
box(171,30,navy)
put(40,191,'Policy',11,1,'#ffffff')
for x,h in zip(xx,['Risk ↓','CVaR₉₅ ↓','Done ↑','Timely ↑','Mb/s ↑','Interrupt ↓','Jain ↑']):put(x,191,h,10.5,1,'#ffffff',True)
for i,n in enumerate(names):
 y=201+i*27;box(y,27,'#F1EBFA' if i==6 else '#EFF5F7' if i%2==0 else '#FFFFFF')
 put(40,y+18,n,11,i==6,vio if i==6 else navy)
 for x,k in zip(xx,cols):
  z=a.loc[n,k];best=z==(a[k].min() if k in ['V','tail','interrupt'] else a[k].max())
  put(x,y+18,f'{z*100:.2f}%' if k in ['completion','timely','interrupt'] else f'{z:.4f}' if k in ['V','tail'] else f'{z:.3f}',11,best,teal if best else navy,True)
y=para(464,'Risk is mean weighted violation. Done and timely denote completion and on-time completion by slot 300. Jain measures delivered-bit fairness. Bold entries identify the best observed means.',11.7)+12
y=block(y,'PAIRED DIFFERENCES IN WEIGHTED VIOLATION','Subtracting each comparator from IA-PPO-CMDP gave −0.1196 against DQNP-inspired (95% interval −0.1507 to −0.0894) and −0.1020 against NA-ORL-inspired (−0.1410 to −0.0679). Both Holm-adjusted sign-flip p values were below 0.001. The two dispatch policies adapt published ideas to the same simulator.',12.5)
y=block(y,'COMPARISON WITH PPO-CMDP','IA-PPO-CMDP had higher mean completion by 2.94 percentage points (−0.62 to 6.20). Its mean violation was higher by 0.0094 (−0.0023 to 0.0214). Both paired 95% intervals include zero. DQN had the fewest interruptions and DQNP-inspired had the highest Jain index.',12.5)
y=block(y,'REPLAY CHECK','All 216 IA-PPO-CMDP cells matched the previous static results across five audited measures within 10⁻¹⁰. The portable inference routine produced small differences in 27 of 1,944 cells across all policies. The largest policy-level mean violation change was 0.00005. Every plot uses the current evaluation.',12.5)
print(y);c.showPage()
for i,part in enumerate(Path('captions.txt').read_text().strip().split('\n\n'),1):
 h,cap,note=part.splitlines();head(i,'FIGURE '+h[:2]+('     /     UPDATED SERIES' if i<=6 else '     /     ADDITIONAL EVIDENCE'),h[5:])
 doc=fitz.open(glob.glob('Figures/Fig'+h[:2]+'*.pdf')[0]);p=doc[0];assert len(p.get_images())==1 and not p.get_text().strip()
 pix=p.get_pixmap(matrix=fitz.Matrix(2.3,2.3));pix.save('review_preview.png');w=min(686,430*pix.width/pix.height);hh=w*pix.height/pix.width
 from reportlab.lib.utils import ImageReader
 c.drawImage(ImageReader('review_preview.png'),(W-w)/2,H-109-hh,w,hh)
 y=block(140+hh,'PROPOSED CAPTION',cap,12.5)
 y=block(y+5,'INTERPRETATION AND PLACEMENT',note,12.5);print(i,y);assert y<831
 c.showPage()
c.save()
