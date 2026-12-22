from pathlib import Path
import fitz, numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt, font_manager as fm
from matplotlib.ticker import MaxNLocator
from matplotlib.patches import Patch
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
import shutil
D=Path('Data');F=Path('Figures');F.mkdir(exist_ok=True)
def read(n):return pd.read_csv(D/(n+'.csv'))
C=['#595959','#4472C4','#5B9BD5','#70AD47','#ED7D31','#A5A5A5','#7030A0','#00847C','#B55776']
dark='#202732';vio=C[6];green=C[7]
names=['MaxWeight','DQN','Dueling DDQN','PPO','PPO-Lagrangian','PPO-CMDP','IA-PPO-CMDP','DQNP-inspired','NA-ORL-inspired']
keys=['MaxWeight','SOTA-DQN','SOTA-DuelingDDQN','PPO','PPO-Lagrangian','PPO_CMDP','Intent-PPO-CMDP']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'text.color':dark,'axes.labelcolor':dark,'axes.edgecolor':'#596270','xtick.color':dark,'ytick.color':dark,'axes.linewidth':.65,'axes.titlesize':11,'axes.titleweight':'medium','axes.titlepad':8,'xtick.labelsize':9,'ytick.labelsize':9.5,'axes.axisbelow':True,'savefig.facecolor':'white','hatch.linewidth':.7})
def out(fig,name):
 fig.savefig(F/(name+'.png'),dpi=600,bbox_inches='tight',pad_inches=.07)
 plt.close(fig)
def frame(ax,which='y'):
 ax.grid(axis=which,color='#dbe1e8',lw=.65);ax.tick_params(length=3,width=.6)
def bar(ax,y,l,h,colors,xx=None,width=.7,hatch='',label=None):
 if xx is None:xx=np.arange(len(y))
 ax.bar(xx,y,width=width,color=colors,edgecolor=dark,linewidth=.55,hatch=hatch,label=label)
 ax.errorbar(xx,y,yerr=[y-l,h-y],fmt='none',capsize=2.8,ecolor=dark,lw=1,capthick=.9)
def labels(ax,n):
 ax.set_xticks(range(n),names[:n],rotation=32,ha='right',rotation_mode='anchor');ax.set_xlim(-.62,n-.38)
 ax.yaxis.set_major_locator(MaxNLocator(5,min_n_ticks=4));frame(ax);ax.set_ylim(bottom=0)
def heat(ax,M,title):
 n=M.shape[0];norm=Normalize(0,np.ceil(M.max()*20)/20);cm=plt.get_cmap('YlGnBu_r')
 im=ax.imshow(M,aspect='auto',cmap=cm,norm=norm)
 for i in range(n):
  for j in range(9):
   v=M[i,j];lum=np.dot(cm(norm(v))[:3],[.2126,.7152,.0722])
   ax.text(j,i,f'{v:.3f}',color='white' if lum<.53 else '#101820',va='center',ha='center',fontsize=9.8,weight='bold' if i==M[:,j].argmin() else 'normal')
 ax.set_xticks(range(9),['Nominal','Burst','Mixed']*3);ax.set_yticks(range(n),names[:n]);ax.tick_params(length=0,pad=5)
 for j,s in enumerate(['Balanced','Reliability-first','Latency-critical']):ax.text((1.5+3*j)/9,1.026,s,transform=ax.transAxes,ha='center',va='bottom',fontsize=10.5,weight='medium')
 for x in [2.5,5.5]:ax.axvline(x,color='white',lw=2)
 ax.set_title(title,pad=29);cb=ax.figure.colorbar(im,ax=ax,pad=.018,fraction=.034,aspect=22);cb.set_label('Weighted violation ↓')
def ci(v):
 v=np.array(v);idx=np.random.default_rng(5051).integers(0,len(v),(50000,len(v)));return np.array([v.mean(),*np.quantile(v[idx].mean(1),[.025,.975])])
q=read('static_seed');g=read('static_cells')
assert len(g)==216*12 and set(q.seed)==set(range(101,125))
def groupvals(d,k,order,field='mode'):
 z=[]
 for name in order:
  x=d[d[field]==name];assert len(x)==24 and x.seed.nunique()==24
  z.append(ci(x[k]))
 return np.array(z).T
fig,axs=plt.subplots(2,2,figsize=(11.2,7.9),layout='constrained')
for ax,k,t,y,f in zip(axs.flat,['V','tail','completion','Mbps'],['(a) Mean weighted violation ↓','(b) Episode-level CVaR$_{95}$ ↓','(c) Service-success rate ↑','(d) Mean throughput ↑'],['Weighted violation','CVaR$_{95}$','Completion (%)','Throughput (Mb/s)'],[1,1,100,1]):
 z=groupvals(q,k,names)*f;bar(ax,*z,C);labels(ax,9);ax.set_ylabel(y);ax.set_title(t);ax.set_ylim(0,z[2].max()*1.08)
out(fig,'Fig02_Static_Benchmark')
ctx=g.groupby(['mode','k','scenario']).V.mean().unstack(['k','scenario']).loc[names,[(k,s) for k in range(3) for s in ['nominal','congestion_burst','mixed_stress']]]
np.testing.assert_allclose(ctx.mean(1),q.groupby('mode').V.mean().loc[names]);ctx.to_csv(D/'Fig03_context.csv')
fig,ax=plt.subplots(figsize=(10.8,4.9),layout='constrained');heat(ax,ctx.values,'Mean weighted violation by intent and traffic condition');out(fig,'Fig03_Context_Heatmap')
s=read('shield_seed')
fig,axs=plt.subplots(2,2,figsize=(10.5,6.4),layout='constrained')
for ax,k,t,y,f in zip(axs.flat,['final_blocking','final_completion','final_V','final_tail'],['(a) Blocking ↓','(b) Service success ↑','(c) Weighted violation ↓','(d) Episode-level CVaR$_{95}$ ↓'],['Blocking (%)','Completion (%)','Weighted violation','CVaR$_{95}$'],[100,100,1,1]):
 z=groupvals(s,k,['Open','Budget','Eligibility','Full','Never'])*f;bar(ax,*z,['#C65C50',C[2],C[3],vio,green]);ax.set_xticks(range(5),['Open','Budget','Eligibility','Full shield','Never reject']);ax.set_ylabel(y);ax.set_title(t);frame(ax);ax.set_ylim(0,z[2].max()*1.08)
out(fig,'Fig04_Causal_Shield')
s=read('switch_seed')
fig,axs=plt.subplots(1,3,figsize=(14,5.0),layout='constrained')
for ax,k,t,y in zip(axs,['post','shift','adapt'],['(a) Post-switch violation ↓','(b) Scheduling response','(c) Adaptation time ↓'],['Mean local violation','Mode shift ($L_1$)','Decision steps']):
 for j in range(2):
  z=groupvals(s[s.k==j+1],k,names);bar(ax,*z,C,np.arange(9)+(.19 if j else -.19),.37,'///' if j else '')
 labels(ax,9);ax.set_ylabel(y);ax.set_title(t)
fig.legend(handles=[Patch(fc='#CCD2DA',ec=dark,hatch=h,label=t) for h,t in zip(['','///'],['Balanced to reliability-first','Balanced to latency-critical'])],loc='outside upper center',ncol=2,frameon=False)
out(fig,'Fig05_Intent_Switching')
fig,axs=plt.subplots(1,3,figsize=(10.9,3.5),layout='constrained')
for ax,k,t in zip(axs,['pending','completion','exposure'],['(a) Unfinished requests ↓','(b) Service-success rate ↑','(c) Deadline exposure ↓']):
 vals=q[q['mode']==names[6]][[k,'final_'+k]].values*100
 for r in vals:ax.plot([0,1],r,'o-',ms=2.5,lw=.9,c=C[1],alpha=.38)
 ax.plot([0,1],vals.mean(0),'D-',ms=6,lw=2.1,c=vio,label='Mean');ax.set_xticks([0,1],['300-slot cutoff','After follow-up']);ax.set_title(t);ax.set_xlim(-.11,1.11);frame(ax);ax.set_ylabel('Rate (%)');ax.set_ylim(bottom=max(ax.get_ylim()[0],0))
axs[0].legend(loc='upper right',frameon=False);out(fig,'Fig06_Terminal_Drain')
a=read('contrasts').query("scope=='components'");d=read('static_seed').pivot(index='seed',columns='mode',values='V')
fig,ax=plt.subplots(figsize=(8.9,3.8),layout='constrained');ax.axvline(0,ls='--',lw=1,c='#687887')
for i,(_,r) in enumerate(a.iterrows()):
 v=d[r['first']]-d[r['second']];assert np.isclose(v.mean(),r.delta)
 ax.scatter(v,i+np.random.default_rng(45).uniform(-.14,.14,24),s=22,color=C[1],alpha=.5)
 ax.plot([r.lo,r.hi],[i,i],c=vio,lw=2.5);ax.scatter(r.delta,i,c=vio,marker='D',s=52,zorder=4)
 ax.text(.98,i+.31,'Δ = %+.4f     Holm p = %.3f'%(r.delta,r.Holm),transform=ax.get_yaxis_transform(),ha='right',fontsize=9)
ax.set_yticks([0,1,2],['Intent input','Rolling mean','Tail penalty']);ax.set_ylim(2.57,-.46);ax.set_xlabel('Change in weighted violation (enabled − disabled)');frame(ax,'x');ax.set_title('Isolated training effects (24 paired seeds)')
out(fig,'Fig07_Component_Ablations')
s=read('density_seed');fig,axs=plt.subplots(2,2,figsize=(10.4,6.9),layout='constrained')
for ax,k,t in zip(axs[0],['completion','p10'],['(a) Overall completion ↑','(b) Device completion, 10th percentile ↑']):
 for j,(lab,clr,marker) in enumerate([('Fixed per-vehicle rate',vio,'o'),('Rate scaled by 24 / N',green,'s')]):
  u=s[(s.scenario=='nominal')&((s.scale==1) if not j else (s.n*s.scale==24))]
  y,l,h=groupvals(u,k,[12,24,48],'n')*100;ax.errorbar([12,24,48],y,[y-l,h-y],ls='--' if j else '-',fmt=marker,lw=1.7,c=clr,ms=6,capsize=3,label=lab,mfc='white' if j else clr)
 ax.set_xticks([12,24,48]);ax.set_xlim(9,51);ax.set_ylim(0,104);ax.set_xlabel('Vehicles (N)');ax.set_ylabel('Completion (%)');ax.set_title(t);frame(ax);ax.legend(loc='lower left',frameon=False,fontsize=9)
for ax,k,t,f in zip(axs[1],['completion','Mbps'],['(c) Channel effect on completion ↑','(d) Channel effect on throughput ↑'],[100,1]):
 z=groupvals(s[s.n==24],k,['nominal','sinr_drop'],'scenario')*f;bar(ax,*z,[vio,C[4]],width=.5);ax.set_xticks([0,1],['Nominal','Channel impairment']);ax.set_ylabel('Completion (%)' if f==100 else 'Throughput (Mb/s)');ax.set_title(t);frame(ax);ax.set_ylim(0,z[2].max()*1.15)
out(fig,'Fig08_Density_and_Channel')
scs=['nominal','admission_pressure','mixed_stress'];short=['Nominal','Admission pressure','Mixed stress']
s=read('long_seed');fig,axs=plt.subplots(2,2,figsize=(10.8,6.7),layout='constrained')
for ax,k,t,f in zip(axs.flat,['active','timely','J','growth'],['(a) Completion at cutoff ↑','(b) On-time completion ↑','(c) Delivered-bit fairness ↑','(d) Pending queue growth ↓'],[100,100,1,1]):
 for j,i in enumerate([0,6,7,8]):
  u=s[s['mode']==names[i]];z=np.array([ci(u[u.scenario==sc][k]*f) for sc in scs]).T
  bar(ax,*z,[C[i]]*3,np.arange(3)+.2*(j-1.5),.184,['','//','..','xx'][j],names[i])
 ax.set_xticks(range(3),short);ax.set_ylabel('Share of arrivals (%)' if f==100 else 'Jain index' if k=='J' else 'Requests/s');ax.set_title(t);frame(ax)
fig.legend(*axs[0,0].get_legend_handles_labels(),loc='outside lower center',ncol=4,frameon=False)
out(fig,'FigS1_Sustained_Load')
# Use image-only PDFs for journal compatibility.
for f in sorted(F.glob('*.png')):
 im=fitz.Pixmap(f.read_bytes());doc=fitz.open();p=doc.new_page(width=720,height=720*im.height/im.width);p.insert_image(p.rect,stream=f.read_bytes());doc.save(f.with_suffix('.pdf'),deflate=True);doc.close()
