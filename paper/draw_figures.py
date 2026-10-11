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
f,a=base(2.2)
t(a,50,91,'SINGLE-PASS RETRIEVAL',9,True)
for x,s in [(12,'Dense rank\n500 documents'),(38,'≤8 passages/doc\nKeep best 500'),(65,'Qwen passage\nreranker'),(90,'Top 50\npassages')]:t(a,x,68,s,8.5)
for x,u in [(24,26),(50,53),(77,81)]:arrow(a,x,68,u,68)
a.plot([0,100],[49,49],color='#c4cdd4',lw=.7)
t(a,50,38,'AGENTIC RETRIEVAL · CALLED AS NEEDED',9,True)
for x,s in [(13,'128 dense +\n≤32 BM25 passages'),(39,'Deduplicate'),(65,'Qwen passage\nreranker'),(90,'≤10 docs\n≤3 snippets/doc')]:t(a,x,15,s,8.5)
for x,u in [(25,28),(50,53),(77,80)]:arrow(a,x,15,u,15)
save(f,'retrieval-lanes')
# Agent graph and context controls: distinct roles, explicit tool boundary.
f,a=base(3.4)
a.axvline(70,color='#ccd4da',lw=.8)
t(a,34,96,'LANGCHAIN DEEP AGENTS / LANGGRAPH',9,True)
t(a,85,96,'CONTEXT',9,True)
t(a,16,82,'Lead agent',11,True);t(a,16,70,'task → focused objective\nread/write research brief',8.5)
t(a,50,82,'Researcher',11,True);t(a,50,68,'search(query)\nread_document(id, question)\ndismiss_search_results(reason)',8)
arrow(a,28,83,37,83);arrow(a,38,58,26,58);t(a,32,51,'report',8)
t(a,17,35,'Finalizer · no tools',10,True);t(a,17,24,'lead packet →\nEnglish answer',8)
arrow(a,16,61,16,43);t(a,6,51,'stop',8)
t(a,51,35,'Isolated reader',10,True);t(a,51,23,'full document → exact excerpts\nsource check → findings',8)
arrow(a,45,56,45,42);arrow(a,60,42,60,56)
t(a,85,80,'Lead state',9,True);t(a,85,70,'brief.md + conversation\nDeep Agents compaction',8)
t(a,85,50,'Researcher history',9,True);t(a,85,39,'160k tokens → summarize\nkeep 16 recent messages',8)
t(a,85,20,'Tool-result context',9,True);t(a,85,10,'100k tokens → clear older results\nkeep 4 recent results',7.5)
t(a,34,4,'First search: exact original question · later searches: agent-written',8)
save(f,'agents-tools-context')
f,a=base(1.95)
rows=[('1','Identify the business link','6 findings; address candidate'),('2','Check the building clue','3 findings; conflict remains'),('3','Test the building–address link','14 findings; partial report'),('4','Recheck the remaining constraint','8 findings; uncertainty retained')]
for y,(num,obj,out) in zip([87,64,41,18],rows):
 t(a,3,y,num,11,True);a.text(9,y,obj,ha='left',va='center',fontsize=9,color=INK);arrow(a,57,y,64,y);a.text(68,y,out,ha='left',va='center',fontsize=8,color=INK)
save(f,'recorded-case')
