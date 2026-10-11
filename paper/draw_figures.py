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
def save(f,n):
 f.savefig(D/'figures'/f'{n}.pdf')
 if n == 'recorded-case': f.savefig(D/'figures'/f'{n}.png',dpi=180)
 plt.close(f)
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
# A recorded search trajectory, with author-written paraphrases rather than raw logs.
from matplotlib.patches import FancyBboxPatch
f,a=base(6.05)
a.set_ylim(-12,100)
def left(x,y,s,size=9,color=INK,bold=False):
 a.text(x,y,s,ha='left',va='top',fontsize=size,color=color,weight='bold' if bold else 'normal',linespacing=1.35)
a.add_patch(FancyBboxPatch((0,85),100,15,boxstyle='round,pad=0,rounding_size=1',facecolor='#edf3f7',edgecolor='none'))
left(3,97,'QUESTION  ·  Which award links five unnamed films?',11,BLUE,True)
left(3,92,'No film titles are given. Clues: directors’ birthplaces, animal / creature titles,\nand two writer–director overlaps. Find the category and year. [Paraphrased]',9)
left(10,82,'SEARCH / NEXT ACTION',8,GRAY,True);left(54,82,'WHAT CHANGED',8,GRAY,True)
a.plot([5,5],[13,77],color='#c4cdd4',lw=2,zorder=0)
rows=[
 ('1–11',77,'Start with the original question.\nExplore director / birthplace lists.','No matching five-film slate.\nKeep one lead: Fincher → Colorado.','#a56b32'),
 ('12–15',65,'Try animal and creature titles.\nExplore alternative film candidates.','Still no matching category or year.\nSecond report returns unresolved.','#a56b32'),
 ('16',53,'Narrow the search to Fincher’s\nOscar-nominated films.','Use an identified director as the anchor;\nstop repeating broad clue searches.',BLUE),
 ('17',41,'Search for a complete awards list.\nRead a returned ceremony record.','Turning point: a five-film slate includes\nWar Horse + The Girl with the Dragon Tattoo.',BLUE),
 ('18–20',29,'Check remaining birthplaces.\nRe-read the slate and ceremony date.','Evidence now points to the category/year.\nOne writer–director overlap still unchecked.','#297567')]
for n,y,action,evidence,c in rows:
 a.scatter([5],[y-2],s=150,color=c,zorder=2)
 left(10,y,n,9,c,True);left(20,y,action,8.5);left(54,y,evidence,8.5)
 a.plot([10,99],[y-9,y-9],color='#e2e7ea',lw=.65)
a.add_patch(FancyBboxPatch((0,-12),100,27,boxstyle='round,pad=0,rounding_size=1',facecolor='#edf5f1',edgecolor='none'))
left(3,13,'FINAL ANSWER  ·  Best Cinematography, 2012',11,'#225f51',True)
left(3,8,'Winner: Hugo. Other nominees: The Artist, The Girl with the Dragon Tattoo,',8.5)
left(3,4,'The Tree of Life, and War Horse. Finalizer cites the matching ceremony record.',8.5)
left(3,-2,'20 searches · 22 reads · 3 reports. Numbers follow recorded search dispatch order.',8)
left(3,-7,'Rows group actions; a search is not the same as a model call.',7.5,GRAY)
save(f,'recorded-case')
