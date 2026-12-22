import pandas as pd,numpy as np
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.pagesizes import A4
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.utils import simpleSplit
from pathlib import Path
for f,t in [('D','DejaVuSans'),('B','DejaVuSans-Bold'),('S','DejaVuSerif')]:
 pdfmetrics.registerFont(TTFont(f,'/usr/share/fonts/truetype/dejavu/'+t+'.ttf'))
W,H=A4;L=42;R=W-L;A=R-L
c=Canvas('CAEE_Simulations_04.pdf',pagesize=A4)
c.setTitle('Request scheduling in vehicular networks | Simulation revision 04')
ink='#142F43';teal='#006C70';gray='#425869';bg='#EAF4F3';amber='#A14320';pale='#F1F5F7'
def txt(x,y,s,f='D',size=10,color=ink,align='left'):
 c.setFont(f,size);c.setFillColor(HexColor(color));getattr(c,{'right':'drawRightString','left':'drawString','center':'drawCentredString'}[align])(x,y,str(s))
def box(x,y,w,h,color):
 c.setFillColor(HexColor(color));c.rect(x,y,w,h,stroke=0,fill=1)
def start(i,title,sub):
 global y
 box(L,H-43,A,2,teal);txt(L,H-63,'COMPELECENG-D-26-10841     /     SIMULATION REVISION 04','B',8,teal)
 txt(R,H-63,'21 DEC 2026','B',8,gray,'right')
 txt(L,H-103,title,'S',20)
 txt(L,H-125,sub,'D',9.5,gray)
 box(L,45,A,.6,'#A0B8BD');txt(L,29,'VEHICULAR REQUEST SCHEDULING     /     RESEARCH WORKING PAPER','B',7.2,gray)
 txt(R,29,f'{i:02d}   /   07','B',8.4,teal,'right')
 y=H-149
def end():
 print('page',c.getPageNumber(),'end',round(y));assert y>40;c.showPage()
def para(s,size=10.2,col=ink):
 global y
 for line in simpleSplit(s,'D',size,A):
  txt(L,y,line,'D',size,col);y-=1.45*size
 y-=8
def head(s):
 global y
 y-=5;txt(L,y,s,'B',11.5,teal);y-=19
def table(heads,rows,first=140,mark=(),fontsize=8.4):
 global y
 w=np.array([max(pdfmetrics.stringWidth(str(r[j]),'B',fontsize) for r in [heads]+rows)+11 for j in range(len(heads))])
 w=w/w.sum()*A;offset=np.cumsum(w)
 for i,line in enumerate([heads]+rows):
  box(L,y-6,A,19 if c.getPageNumber()==4 else 20,ink if not i else bg if i in mark else pale if i%2 else '#FFFFFF')
  for j,t in enumerate(line):
   font='B' if not i or i in mark else 'D';sz=fontsize
   while pdfmetrics.stringWidth(str(t),font,sz)>w[j]-9:sz-=.2
   assert sz>=6.4,(t,sz)
   txt(L+6 if not j else L+offset[j]-5,y,t,font,sz,'#FFFFFF' if not i else teal if i in mark else ink,'right' if j else 'left')
  y-=19 if c.getPageNumber()==4 else 20
 y-=6
def read(name):return pd.read_csv('tables/'+name+'.csv')
a=read('all_static').set_index('mode')
d=read('dev').set_index('mode')
s=read('stress').set_index(['scenario','mode'])
q=read('cohort').set_index(['target','k','mode'])
z=pd.concat([read('contrasts'),read('exploratory')])
def row(scope,b,col='V',f='full'):
 return z[(z.scope==scope)&(z['first']==f)&(z.second==b)&(z.endpoint==col)].iloc[0]
def fmt(x):return f'{x:.5f}'
def pc(x):return f'{100*x:.2f}'
def ci(r,m=1):
 return ('[%+.5f, %+.5f]' if m==1 else '[%+.3f, %+.3f]')%(m*r.lo,m*r.hi)
def diff(r,m=1):return ('%+.5f' if m==1 else '%+.3f')%(m*r.delta)
def pval(x):return f'{x:.4g}'
names=dict(full='Full policy',zero='Zero tail',blind='Zero context',instant='Instantaneous',fixed='Fixed penalty',plain='Plain PPO',plain_on='Plain + shield',fixed_on='Fixed + shield',never='Reject disabled',MW='Max-Weight',MLWDF='M-LWDF',AMIX='AMIX-ND',open='Shield off',t05='Tail 0.05',w25='Window 25',w90='Window 90')
def nm(x):return names.get(x,x)
def note(t):para(t,9.1,gray)
def quote(t):para(t,10.4,teal)
from interpretation import *
start(1,'What the component tests establish','Independent replication of the intent-aware vehicular scheduler  /  Primary analysis')
para(verdict)
head('Mean weighted violation across nine conditions')
rows=[]
for lab,(_,r) in zip(['Context input','Rolling mean','Upper-tail term'],z.iloc[:3].iterrows()):
 rows.append([lab,fmt(r['mean']),fmt(r.reference),diff(r),ci(r),pval(r.p),pval(r.Holm)])
table(['Component','With','Without','Change','95% interval','Raw p','Holm p'],rows,96,fontsize=8)
note('Lower is better. Each row subtracts the control from the configuration containing the component. Intervals are marginal. The three Holm-adjusted p values determine the primary decisions at familywise 0.05.')
head('What changed within each pair')
para('For explicit intent, we zeroed the 15 context inputs to the actor and critic throughout training and testing. The reward and shield still followed the current profile. This measures the additional information conveyed through the network input.')
para('For memory, we compared a 45-slot rolling mean with the current risk alone, setting the tail weight to zero in both cases. For the upper-tail term, we changed its coefficient from 0 to 0.18 at a fixed 45-slot window. These comparisons do not estimate interactions among all three components.')
head('Consistency across the 24 training seeds')
g=read('static_seed').set_index(['mode','seed'])
table(['Component','Lower V','Equal V','Higher V','Paired SD'],[[l,int(r.negative),24-int(r.negative+r.positive),int(r.positive),fmt((g.loc[r['first']].V-g.loc[r.second].V).std())] for l,(_,r) in zip(['Context input','Rolling mean','Upper-tail term'],z.iloc[:3].iterrows())],145)
head('Secondary outcomes in the same pairs')
table(['Component','Δ test tail ↓','Δ completion (pp) ↑','Δ exposure (pp) ↓'],[[lab,diff(row('static',b,'tail',f)),diff(row('static',b,'completion',f),100),diff(row('static',b,'exposure',f),100)] for lab,f,b in [('Context input','full','blind'),('Rolling mean','zero','instant'),('Upper-tail term','full','zero')]],125)
note('All nine secondary intervals include zero. pp denotes percentage points.')
para(primary_note,9.8)
end()
start(2,'Scheduling outcomes under common traffic','Static tests  /  24 seeds × 3 traffic patterns × 3 intent profiles × 100 episodes per policy')
note('Each 300-slot episode uses 24 vehicles. Means weight every seed and condition equally. Cutoff results include pending requests in the denominator. Exposure includes rejections and requests reaching their deadline unfinished. J measures fairness in delivered bits.')
def staticrow(m):
 r=a.loc[m];return [nm(m),fmt(r.V),fmt(r['tail']),pc(r.completion),pc(r.exposure),pc(r.timely_cut),f'{r.Mbps:.3f}',f'{r.J:.3f}']
order=a.drop(['t05','w90','w25']).sort_values('V').index.tolist()
table(['Policy','V ↓','Tail ↓','Done % ↑','Exp. % ↓','Timely % ↑','Mb/s ↑','J ↑'],[staticrow(m) for m in order],112,[order.index('full')+1],8.3)
note('Sorted by mean V. Tail is the mean score at or above the within-cell 95th percentile. The colored row identifies the proposed configuration. The three additional sensitivity settings appear on page 3.')
head('Which comparisons support the manuscript?')
para(static_note)
for b in ['fixed_on','plain_on','MW']:
 r=row('static',b)
 para(f'Full minus {nm(b)} on V was {diff(r)} with a 95% interval of {ci(r)}.',9.6)
note('V averages weighted relative shortfalls against profile targets. A smaller V can coexist with fewer timely completions. The simulator provides model-based link probabilities and exact queue contents to Max-Weight, while the network sees a compressed observation.')
end()
start(3,'Sensitivity and replication','Development grid  /  Separate seeds 71–75  /  Exploratory checks on seeds 101–124')
para('The development grid changes one parameter at a time. Each setting uses 60 episodes per seed and condition. Two checks were motivated by a pilot with a profile-input error. We discarded the affected runs, froze the two checks and repeated the grid with corrected inputs. The corrected grid led us to add a 25-slot check. The primary policy remained unchanged.',9.8)
order=['instant','w10','w25','zero','w90','t05','t10','full','t30']
table(['Window','Tail weight','Dev. V ↓','Dev. tail ↓','Test V ↓','Test tail ↓'],[[str(w),f'{l:.2f}',fmt(d.loc[m,'V']),fmt(d.loc[m,'tail']),fmt(a.loc[m,'V']) if m in a.index else 'n/a',fmt(a.loc[m,'tail']) if m in a.index else 'n/a'] for m,w,l in zip(order,[1,10,25,45,90,45,45,45,45],[0,0,0,0,0,.05,.10,.18,.30])],94,[8])
note('n/a indicates a development-only configuration. The training penalty uses excess above the rolling mean among values at or above the 90th percentile. The evaluation tail uses episode-level scores.')
head('Paired differences on the test seeds')
table(['Comparison','Δ V ↓','95% interval','Δ tail ↓','Δ done (pp) ↑'],[[nm(f)+' vs '+nm(b),diff(row('follow',b,'V',f)),ci(row('follow',b,'V',f)),diff(row('follow',b,'tail',f)),diff(row('follow',b,'completion',f),100)] for f,b in [('t05','full'),('t05','zero'),('w90','zero'),('w90','instant'),('w25','zero'),('w25','instant')]],170)
para(sensitivity_note)
note('The 25-slot setting reduced V in 18 of 24 paired seeds relative to instantaneous risk (unadjusted two-sided p = 0.00754). Because the window was selected on the development grid, we retain the original 45-slot comparison as primary.')
note('pp denotes percentage points. All six comparisons share the primary test seeds. Their intervals are exploratory and cannot validate a replacement selected from the test results.')
end()
start(4,'Service under sustained demand','Balanced intent  /  30 episodes per seed and load  /  1,500 active slots + 350 follow-up slots')
note('All rates use all arrivals. Active measures completion at the cutoff. Final and timely include service during follow-up without new arrivals. Pending is the mean queue count at cutoff. Growth is the change from slot 300 to slot 1,500 in requests per second. Positive growth signals accumulation over this interval.')
scs=['nominal','admission_pressure','mixed_stress']
labs=['Nominal','Sustained admission pressure','Sustained mixed stress']
for sc,l in zip(scs,labs):
 h=s.loc[sc]
 head(l+'   /   '+f'{h.loc["full","offered"]:.2f} Mb/s offered including initial work')
 rows=[]
 for m in ['full','open','never','fixed_on','plain_on','EDF','MW']:
  r=h.loc[m]
  rows.append([nm(m),pc(r.active),pc(r.final),pc(r.timely),pc(r.blocked),f'{r.pending:.1f}',f'{r.growth:+.1f}',pc(r.residual)])
 table(['Policy','Active %','Final %','Timely %','Reject %','Pending','Growth','Left %'],rows,104,[1],8.1)
note('Left is the fraction still pending after follow-up. The full comparison of all 13 policies appears in tables/stress.csv. Finite-window growth cannot establish long-run queue stability.')
end()
start(5,'Who receives timely service?','Class-specific deadline attainment and the effect of allowing rejection')
para('A request counts as timely only if it completes by its own deadline. Rejected, late and still-pending requests remain in the denominator. Each class uses its own arrivals. Percentages include the follow-up period.',9.8)
rows=[]
for sc,l in zip(scs,['Nominal','Pressure','Mixed']):
 for m in ['full','open','never','MW']:
  r=s.loc[sc,m]
  rows.append([l+' / '+nm(m),pc(r.safety_timely),pc(r.telemetry_timely),pc(r.best_timely),pc(r.best_reject),f'{r.J:.3f}'])
table(['Load / policy','Safety %','Telemetry %','Best effort %','Best rejected %','J at cutoff'],rows,165,[1,5,9])
head('Paired impact of the shield on timely service')
rows=[]
for sc,l in zip(scs,['Nominal','Pressure','Mixed']):
 u,v=[row(sc,b,'timely') for b in ['open','never']]
 rows.append([l,diff(u,100),ci(u,100),diff(v,100),ci(v,100)])
table(['Load','vs off (pp)','95% interval','vs disabled (pp)','95% interval'],rows,90)
note('Off enables feasible rejections without the additional guard. Disabled prohibits any rejection. Both reuse the full checkpoint. J concerns delivered bits and can mask differences in timely service.')
para(stress_note)
end()
start(6,'Response to changing service priorities','Mixed traffic  /  900 active slots  /  40 episodes per seed, interval and policy')
para('After one balanced interval, reliability and latency profiles alternate every 75 or 150 slots. The full policy receives each new vector immediately. The control retains the balanced vector in the same trained network. Both use the current admission shield. This isolates the response to the explicit input at deployment.')
head('Does the actor respond to the profile?')
pairs=[(t,k) for t in ['rel','lat'] for k in [75,150]]
def label(t,k):return ('Reliability' if t=='rel' else 'Latency')+f' / {k}'
rows=[]
for t,k in pairs:
 r=q.loc[t,k,'full'];b=row('switch'+str(k),'held',t+'_all_interrupt')
 rows.append([label(t,k),f'{r.tv:.5f}',pc(r.different25),f'{r.delay25:.2f}',diff(b,100)])
table(['Profile / slots','Mean TV','Changed %','Delay (slots)','Δ interrupt (pp)'],rows,125)
note('TV is total variation distance between action distributions for current and balanced inputs on identical full-policy states and feasible actions in the first 25 slots. Changed means any sampled action difference under shared uniforms. Delay starts at zero and is capped at 25 for no change. Interruptions use attempts within the interval.')
head('Do newly arriving requests benefit?')
rows=[]
for t,k in pairs:
 v=q.loc[t,k,'full'];h=q.loc[t,k,'held'];r=row(t+str(k),'held','all')
 rows.append([label(t,k),pc(v['all']),pc(h['all']),diff(r,100),ci(r,100),diff(row(t+str(k),'held','early'),100),diff(row(t+str(k),'held','late'),100)])
table(['Profile / slots','Full %','Held %','Δ pp','95% interval','First Δ','Last Δ'],rows,108)
note('First and last refer to the first and final 25 arrival slots in each interval. Changes are full minus held in percentage points. A separate paired replay follows arrivals for up to 350 additional slots and excludes the boundary arrival index 900. Counts are pooled within seed and profile before averaging across seeds.')
para(switch_note)
head('Relation to the five-seed revision 03 analysis')
para('Only the rolling mean favored lower violation in both studies. The earlier context difference was +0.0059 and the tail difference was −0.0031. Both changed sign in this replication. We kept the studies separate because revision 04 changes successor marking, switch timing, training implementation and evaluation streams. The five-seed estimates come from the revision 03 component table.',9.4)
end()
start(7,'Evidence for the response letter','Recommended wording and limits for the next manuscript revision')
head('Editor E2 and E9, Reviewer 5.6  /  Component evidence')
quote(rebuttal)
head('Editor E1 and E8, Reviewers 3.10 and 5.7  /  Scope')
para(scope_note,9.8)
head('Training, replication and statistical checks')
para('The 261 checkpoints comprise 45 development, 144 main and 72 exploratory runs. Each used 600 episodes of 150 slots, giving 23.49 million training decisions. Training draws from five traffic patterns with a profile change in 80% of episodes in expectation. The fixed-penalty baseline uses learning rate 0.0002 and entropy 0.030 to 0.008. Other variants use 0.0001 and 0.040 to 0.010. These settings follow the earlier validation exercise. Historical tuning records are unavailable.',9.4)
para('A partially served successor is marked admitted immediately. Vehicle-specific channel draws and indexed action uniforms support paired comparisons. We checked 900 decisions against the Python reference with the same marking rule, verified every input mode across profile switches and compared repeated EDF evaluations. The audit covers 450,780 policy episodes excluding duplicate EDF checks. Data and code are in the accompanying local archive.',9.4)
para('The paired unit is the seed, including its matched evaluation conditions. We used all 16,777,216 sign assignments for a two-sided test of the mean under sign exchangeability and 50,000 paired seed bootstrap samples for marginal percentile intervals. Holm correction covers the three tests on page 1. All other comparisons are exploratory. The analysis does not establish equivalence.',9.4)
head('Reference for the model-based adaptation')
note('C. Tsanikidis and J. Ghaderi, “Randomized Scheduling of Real-Time Traffic in Wireless Networks Over Fading Channels,” IEEE/ACM Transactions on Networking, 31(4), 2023. https://arxiv.org/abs/2101.04815. The adaptation weights expected timely completions by vehicle deficits and breaks ties by expected bits. It uses the simulated channel law. No theoretical guarantee is transferred.')
end()
c.save()
