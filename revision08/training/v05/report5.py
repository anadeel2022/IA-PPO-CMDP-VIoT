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
c=Canvas('CAEE_Simulations_05.pdf',pagesize=A4)
c.setTitle('Request scheduling in vehicular networks | Simulation revision 05')
ink='#142F43';teal='#006C70';gray='#425869';bg='#EAF4F3';amber='#A14320';pale='#F1F5F7'
def txt(x,y,s,f='D',size=10,color=ink,align='left'):
 c.setFont(f,size);c.setFillColor(HexColor(color));getattr(c,{'right':'drawRightString','left':'drawString','center':'drawCentredString'}[align])(x,y,str(s))
def box(x,y,w,h,color):
 c.setFillColor(HexColor(color));c.rect(x,y,w,h,stroke=0,fill=1)
def start(i,title,sub):
 global y
 box(L,H-43,A,2,teal);txt(L,H-63,'COMPELECENG-D-26-10841     /     SIMULATION REVISION 05','B',8,teal)
 txt(R,H-63,'21 DEC 2026','B',8,gray,'right')
 txt(L,H-103,title,'S',20)
 txt(L,H-125,sub,'D',9.5,gray)
 box(L,45,A,.6,'#A0B8BD');txt(L,29,'VEHICULAR REQUEST SCHEDULING     /     RESEARCH WORKING PAPER','B',7.2,gray)
 txt(R,29,f'{i:02d}   /   05','B',8.4,teal,'right')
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
  box(L,y-6,A,19 if c.getPageNumber() in (3,4) else 20,ink if not i else bg if i in mark else pale if i%2 else '#FFFFFF')
  for j,t in enumerate(line):
   font='B' if not i or i in mark else 'D';sz=fontsize
   while pdfmetrics.stringWidth(str(t),font,sz)>w[j]-9:sz-=.2
   assert sz>=6.4,(t,sz)
   txt(L+6 if not j else L+offset[j]-5,y,t,font,sz,'#FFFFFF' if not i else teal if i in mark else ink,'right' if j else 'left')
  y-=19 if c.getPageNumber() in (3,4) else 20
 y-=6
def read(name):return pd.read_csv('tables/'+name+'.csv')
a=read('static').set_index('mode')
h=read('stress').set_index(['scenario','mode'])
e=read('contrasts')
g=read('profiles').set_index(['mode','k'])
d=read('development').set_index('mode')
new=['DQNP-inspired','NA-ORL-inspired'];full='IA-PPO-CMDP'
def fx(x):return f'{x:.5f}'
def pc(x):return f'{100*x:.2f}'
def pair(b,ep,scope=None):
 r=e[(e.baseline==b)&(e.metric==ep)]
 if scope:r=r[r.scope==scope]
 else:r=r[r.scope.isin(['primary','static'])]
 return r.iloc[0]
def diff(r,m=1):return f'{m*r.change:+.5f}' if m==1 else f'{m*r.change:+.3f}'
def ci(r,m=1):return f'[{m*r.lo:+.5f}, {m*r.hi:+.5f}]' if m==1 else f'[{m*r.lo:+.3f}, {m*r.hi:+.3f}]'
def note(t):para(t,9.2,gray)
def label(x):return x
start(1,'Nine scheduling policies under matched traffic','Independent test streams  /  24 seeds  /  Three profiles × three traffic patterns')
order=a.sort_values('V').index.tolist()
v=a.loc[full,'V'];rank=order.index(full)+1
para(f'IA-PPO-CMDP retains its original 45-slot memory and 0.18 upper-tail coefficient. It ranks {rank} of 9 by mean weighted violation on the new streams. The two new literature-inspired learners were selected on separate validation seeds. All six original baseline names and reward or ranking definitions are retained.')
head('Static service outcomes at the 300-slot cutoff')
def outcome(m):
 r=a.loc[m]
 return [m,fx(r.V),fx(r['tail']),pc(r.completion),pc(r.timely_cut),pc(r.exposure),pc(r.interrupt),f'{r.Mbps:.3f}',f'{r.J:.3f}']
table(['Policy','V ↓','Tail ↓','Done % ↑','Timely % ↑','Exp. % ↓','Intr. % ↓','Mb/s ↑','J ↑'],[outcome(m) for m in order],mark=[rank],fontsize=8.1)
note('Lower weighted violation and tail scores are preferable. Timely delivery uses all arrivals, including requests still pending at the cutoff. Exposure counts rejections and requests missing their deadlines unfinished. Tail is the mean episode score at or above each cell’s 95th percentile. J measures delivered-bit fairness.')
head('Primary paired differences versus the additional methods')
rows=[]
for b in new:
 r=pair(b,'V')
 rows.append([b,diff(r),ci(r),f'{r.p:.4g}',f'{r.Holm:.4g}',f'{int(r.negative)}/24'])
table(['Reference','Δ V','95% interval','Raw p','Holm p','Lower V'],rows,fontsize=8.4)
for b in new:
 r=pair(b,'V')
 if r.Holm<.05:
  s='lower' if r.change<0 else 'higher'
  t=f'The proposed policy has {s} mean violation than {b} after the two-test Holm adjustment.'
 else:t=f'The mean violation difference against {b} remains uncertain after correction.'
 para(t,10)
para('IA-PPO-CMDP leads the static means for completion, timely completion and throughput. PPO-CMDP has the lowest V and the lowest tail score. The V differences versus PPO and PPO-CMDP both have intervals spanning zero. DQNP-inspired leads delivered-bit fairness, and DQN records the lowest interruption rate. This is a multi-metric trade-off.',9.4)
note('The paired unit is the independent training and evaluation seed. Exact two-sided sign-flips assume sign exchangeability; the percentile intervals use 50,000 paired bootstrap draws. The other comparisons are exploratory.')
end()
start(2,'Service trade-offs and objective changes','Same test cells  /  Results by active profile and secondary paired estimates')
head('Profile-specific means')
rows=[]
for i,n in enumerate(['Balanced','Reliability','Latency']):
 for m in [full,*new,'MaxWeight']:
  r=g.loc[m,i];rows.append([n+' / '+m,fx(r.V),pc(r.completion),pc(r.timely_cut),pc(r.blocking),pc(r.interrupt)])
table(['Profile / method','V ↓','Done % ↑','Timely % ↑','Reject % ↓','Intr. % ↓'],rows,mark=[1,5,9])
note('Each row averages 24 seeds and three traffic conditions. Intent-dependent scores use the thresholds of the active profile. Cross-profile score magnitudes need not represent equivalent service difficulty. These contrasts are exploratory.')
head('Secondary paired differences, proposed minus reference')
rows=[]
for b in new:
 for ep,lab,scale in [('completion','Completion (pp)',100),('timely_cut','Timely (pp)',100),('exposure','Exposure (pp)',100),('tail','Tail',1)]:
  r=pair(b,ep);rows.append([b,lab,diff(r,scale),ci(r,scale)])
table(['Reference','Endpoint','Difference','95% interval'],rows)
note('Percentage-point differences (pp) are absolute differences in rates. Marginal intervals are unadjusted. A larger completion rate may coincide with lower on-time delivery; report both.')
end()
start(3,'Persistent demand and class service','Balanced profile  /  1,500 active slots + 350 no-arrival follow-up slots')
for sc,n in zip(['nominal','admission_pressure','mixed_stress'],['Nominal','Admission pressure','Mixed stress']):
 head(n+f' / {h.loc[sc,full].offered:.2f} Mb/s offered')
 rows=[]
 for m in [full,'MaxWeight',*new]:
  r=h.loc[sc,m];rows.append([m,pc(r.active),pc(r.final),pc(r.timely),pc(r.blocked),f'{r.growth:+.1f}',pc(r.safety_timely),pc(r.telemetry_timely),pc(r.best_timely)])
 table(['Policy','Done %','Final %','Timely %','Reject %','Growth','Safety %','Telem. %','Best %'],rows,mark=[1],fontsize=8.1)
note('Done is completion at the active cutoff. Final and timely include service during follow-up. The class columns are per-class timely percentages; every generated request is counted. Growth is the net pending-request change per second from slot 300 to 1,500. Finite-window growth alone cannot establish stability.')
head('Transporting the comparisons to longer horizons')
for sc,n in zip(['nominal','admission_pressure','mixed_stress'],['Nominal','Admission pressure','Mixed stress']):
 s=', '.join(f'{b} {100*pair(b,"timely",sc).change:+.2f} pp' for b in new)
 para(f'{n}: differences in timely service (IA-PPO-CMDP minus comparator) are {s}.',9.6)
note('DQNP-inspired has greater timely service in sustained mixed stress (exploratory interval for IA-PPO-CMDP minus DQNP: −1.67 to −0.42 pp). The proposed policy has substantially higher total completion. The admission-pressure timely difference remains uncertain.')
note('The stress results use different seeds/streams from the development procedure and separate streams from static tests. They support boundary-condition analysis, rather than replacing the static primary tests.')
end()
start(4,'What was preserved and what was adapted','Literature mapping and fair comparison protocol')
head('Original architecture and names')
para('The seven submitted methods are retained: MaxWeight, DQN, Dueling DDQN, PPO, PPO-Lagrangian, PPO-CMDP and IA-PPO-CMDP. The restored MaxWeight matches 900 reference Python decisions, including original class weights, channel and queue score, age and low-SINR protection rule and fallback candidate encoding. It is distinct from the model-based adaptation reported separately in V04. Reused IA-PPO-CMDP, PPO and PPO-CMDP checkpoints are unchanged. Other learned comparators were retrained on the common curriculum, preserving their original reward/target rules and grouping replay updates by rollout.')
head('Mapping the two external algorithms')
para('DQNP-inspired uses standard masked DQN, replay, epsilon-greedy exploration and target-network learning. Completion reward is weighted by the service class and the logarithm of one plus relative deadline slack. It subtracts a logarithmic cost of measured radio energy. The mapping follows priority-scaled deadline and energy incentives in Uddin et al.; CPU frequency and server placement are outside this radio simulator. The 2025 journal abstract and 2024 conference method were accessible; the complete journal implementation was unavailable.',9.9)
para('NA-ORL-inspired imitates AMIX-ND-derived dispatch decisions in the first 60 training episodes. The remaining 540 episodes train a two-critic, target-smoothed actor-critic with mean critic policy improvement. The reward is the difference in the minimum class timely delivery ratio normalized by the active intent target. Class aggregation and the common 60-feature state are adaptations of Wan et al.’s per-link reward and link-state formulation. The teacher and learners select transmission modes when service is pending. Both implementations use the same scenario, channels and resource constraints as IA-PPO-CMDP.',9.9)
head('Independent tuning')
rows=[]
for m in ['dqnpA','dqnpB','naA','naB']:
 lr={'dqnpA':'.0005','dqnpB':'.0002','naA':'.0003','naB':'.0001'}[m];r=d.loc[m]
 rows.append([m,lr,fx(r.V),pc(r.completion),pc(r.timely_cut)])
table(['Validation variant','Adam LR','V ↓','Done %','Timely %'],rows)
note('Five development seeds, 40 episodes per condition, disjoint from 24 test seeds. The minimum V selected the learning rate for each family. An initial development pass revealed that rejection/idling was absent from the core published action definitions. We corrected the dispatch mask and reran the entire grid before held-out evaluation. The archived pilot is excluded from final results.')
end()
start(5,'Rebuttal-ready experimental evidence','Evidence, limitations and reproduction')
head('Scope of the evidence')
para('The benchmark is synthetic, with 24 vehicles, 3 service classes, 3 channels and 1 ms simulation slots. Every learner uses 600 × 150 training slots per seed. There are 212 completed trained states (including 72 unchanged states from V04), 140 new training runs, 216 static context cells and 72 separate stress cells. The 132,480 policy evaluation episodes comprise 7,200 development, 116,640 static and 8,640 stress episodes. Duplicate pilot evaluations are excluded.')
para('The result supports comparisons under common model assumptions. It cannot be cited as a reproduction of published performance figures or validation on a public trace. The proposed policy is held fixed, as requested. The two baselines do not use the proposed reward compiler or shield. The new literature-based learner masks reflect each source’s dispatch action definition and do not add physical resources. Training materials, checkpoints, episode arrays and statistical scripts accompany this report.',9.8)
head('Suggested response to the Editor')
r1,r2=[pair(b,'V') for b in new]
para(f'In response to the request for contemporary comparisons, we added DQNP-inspired and NA-ORL-inspired schedulers and evaluated them in the same RSU-assisted network. The adaptations retain their principal priority-aware and deadline-aware learning mechanisms, respectively, while sharing common traffic and physical resources. All nine configurations were evaluated on 24 matched independent seeds. IA-PPO-CMDP obtained mean violation {fx(v)}; the corresponding scores for DQNP-inspired and NA-ORL-inspired were {fx(a.loc[new[0],"V"])} and {fx(a.loc[new[1],"V"])}. We report paired estimates and uncertainty, alongside timely delivery and class-specific stress outcomes. These results are independently generated, with the mappings and limitations explicitly identified.',10.2,teal)
head('References')
note('A. Uddin, A. H. Sakr, and N. Zhang, Adaptive Prioritization and Task Offloading in Vehicular Edge Computing Through Deep Reinforcement Learning, IEEE Transactions on Vehicular Technology, 74(3), pp. 5038–5052, 2025. DOI 10.1109/TVT.2024.3499962. Related VTC Spring 2024 paper: https://ieeevtc.org/vtc2024spring/DATA/PID2024002413.pdf.')
note('J. Wan, S. Lin, Z. Zhang, J. Zhang, and T. Zhang, Scheduling Real-Time Wireless Traffic: A Network-Aided Offline Reinforcement Learning Approach, IEEE Internet of Things Journal, 10(24), pp. 22331–22340, 2023. DOI 10.1109/JIOT.2023.3304969. https://tsapps.nist.gov/publication/get_pdf.cfm?pub_id=934470.')
end()
c.save()
