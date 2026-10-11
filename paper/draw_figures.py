"""Rebuild paper figures from explicit architecture settings and official scores."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
D=Path(__file__).resolve().parent
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42})
INK='#253746'; BLUE='#245b83'; GRAY='#566673'
def base(h):
 f,a=plt.subplots(figsize=(7.2,h));f.subplots_adjust(0,0,1,1);a.set(xlim=(0,100),ylim=(0,100));a.axis('off');return f,a
def t(a,x,y,s,size=9,bold=False):a.text(x,y,s,ha='center',va='center',fontsize=size,color=INK,weight='bold' if bold else 'normal')
def arrow(a,x,y,u,v):a.annotate('',(u,v),(x,y),arrowprops={'arrowstyle':'->','color':GRAY,'lw':1.1})
def save(f,n):f.savefig(D/'figures'/f'{n}.pdf');plt.close(f)
f,a=base(1.1)
for x,s in [(13,'English document'),(48,'2,048-token passages\n256-token overlap'),(84,'Qwen passage vectors\n+ lexical index')]:t(a,x,60,s)
arrow(a,27,60,32,60);arrow(a,65,60,69,60)
t(a,50,15,'Index preparation happens before question answering',8)
save(f,'corpus-build')
f,a=base(2.2)
t(a,50,91,'SINGLE-PASS RETRIEVAL',9,True)
for x,s in [(12,'Dense rank\n500 documents'),(38,'≤8 passages/doc\nKeep best 500'),(65,'Qwen passage\nreranker'),(90,'Top 50\npassages')]:t(a,x,68,s,8.5)
for x,u in [(24,26),(50,53),(77,81)]:arrow(a,x,68,u,68)
a.plot([0,100],[49,49],color='#c4cdd4',lw=.7)
t(a,50,38,'AGENTIC RETRIEVAL · CALLED AS NEEDED',9,True)
for x,s in [(13,'128 dense +\n≤32 BM25 passages'),(39,'Deduplicate'),(65,'Qwen passage\nreranker'),(90,'≤10 docs\n≤3 snippets/doc')]:t(a,x,15,s,8.5)
for x,u in [(25,28),(50,53),(77,80)]:arrow(a,x,15,u,15)
save(f,'retrieval-lanes')
d=json.loads((D/'evidence/official-leaderboard-2026-10-10.json').read_text())
f,a=plt.subplots(figsize=(7.2,2.35));f.subplots_adjust(left=.1,right=.97,bottom=.25,top=.93)
for track,color,marker in [('Multilingual Track',BLUE,'o'),('Indic Track','#967131','s')]:
 rows=[r for r in d['tracks'][track]['values'] if len(r)>10 and r[1]=='NP']
 for r in rows:
  x,y=float(r[10]),float(r[8]);a.scatter(x,y,color=color,marker=marker,s=40)
  label=track.split()[0]+' '+('agentic' if x>1 else ('embedding' if r[2]=='2' else 'single-pass'))
  a.annotate(label,(x,y),xytext=(6,((-19 if r[2]=='2' else 5) if x==1 and track.startswith('Indic') else (-12 if track.startswith('Indic') else 7))),textcoords='offset points',fontsize=8,ha='left' if x==1 else 'right')
a.set(xlim=(-.5,23),ylim=(0,105),xlabel='Mean search turns per question',ylabel='Official EM (%)');a.spines[['right','top']].set_visible(False);a.grid(axis='y',alpha=.18)
save(f,'turns-vs-em')
f,a=base(1.1)
for x,n,label in [(11,'6','researcher reports'),(36,'37','unique searches'),(62,'19','document reads'),(87,'75','packet findings')]:
 t(a,x,65,n,18,True);t(a,x,23,label,8.5)
save(f,'e2e-summary')
