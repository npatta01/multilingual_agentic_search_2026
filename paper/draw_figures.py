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
f,a=base(3.1)
a.set_ylim(0,145)
t(a,50,136,'OFFLINE: documents → passages → Qwen embeddings → index',9,True)
t(a,50,121,'Fixed English corpus · distinct deployed indexes and retrieval settings',8)
t(a,50,105,'INPUT: original-language question',8,True)
t(a,50,91,'SINGLE-PASS RETRIEVAL',9,True)
for x,s in [(12,'Dense rank\n500 documents'),(38,'≤8 passages/doc\nKeep best 500'),(65,'Qwen passage\nreranker'),(90,'Top 50 passages\n→ one-shot reader')]:t(a,x,68,s,8.5)
for x,u in [(24,26),(50,53),(77,81)]:arrow(a,x,68,u,68)
a.plot([0,100],[49,49],color='#c4cdd4',lw=.7)
t(a,50,38,'AGENTIC RETRIEVAL · CALLED AS NEEDED',9,True)
for x,s in [(13,'128 dense +\n≤32 BM25 passages'),(39,'Deduplicate'),(65,'Qwen passage\nreranker'),(90,'≤10 docs\n≤3 snippets/doc\n→ researcher')]:t(a,x,15,s,8.5)
for x,u in [(25,28),(50,53),(77,80)]:arrow(a,x,15,u,15)
save(f,'retrieval-lanes')
# Agent graph and context controls: distinct roles, explicit tool boundary.
f,a=base(3.4)
a.axvline(70,color='#ccd4da',lw=.8)
t(a,34,96,'LANGCHAIN DEEP AGENTS / LANGGRAPH',9,True)
t(a,85,96,'CONTEXT',9,True)
t(a,16,82,'Lead agent',11,True);t(a,16,70,'task → focused objective\nread/write research brief',8.5)
t(a,50,82,'Researcher',11,True);t(a,50,68,'search(query)\nread_document(id, question)\ndismiss_search_results(reason)',8)
arrow(a,28,83,37,83);arrow(a,38,58,26,58);t(a,32,51,'findings + gaps',7.5)
t(a,17,35,'Finalizer · no tools',10,True);t(a,17,24,'lead packet →\nEnglish answer',8)
arrow(a,16,61,16,43);t(a,6,51,'stop',8)
t(a,51,35,'Isolated reader',10,True);t(a,51,23,'full document → exact excerpts\nsource-location check → findings',8)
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
left(3,13,'EXPORTED ANSWER  ·  Best Cinematography, 2012',11,'#225f51',True)
left(3,8,'Winner: Hugo. Other nominees: The Artist, The Girl with the Dragon Tattoo,',8.5)
left(3,4,'The Tree of Life, and War Horse. Finalizer cites the matching ceremony record.',8.5)
left(3,-2,'20 searches · 22 reads · 3 reports. Numbers follow recorded search dispatch order.',8)
left(3,-7,'Category/year checked after the run; one writer–director clue remained unchecked.',7.5,GRAY)
save(f,'recorded-case')

# Distribution and paired comparison: aggregate frequencies, no query identities.
effort=json.loads((D/'evidence/matched-language-effort.json').read_text())
case=json.loads((D/'evidence/trace-audit-2026-10-10.json').read_text())['illustrative_cases']
f,(ax,bx)=plt.subplots(2,1,figsize=(7.2,5.1),gridspec_kw={'height_ratios':[1.65,1]})
f.subplots_adjust(left=.14,right=.98,top=.82,bottom=.12,hspace=.85)
f.suptitle('The expensive address case is not the typical run',x=.02,ha='left',fontsize=12,fontweight='bold',color=INK)
for axis in [ax,bx]:
 axis.spines[['top','right','left']].set_visible(False)
 axis.spines['bottom'].set_color('#a7b2bb');axis.tick_params(axis='both',labelsize=9,length=0,pad=6)
 axis.set_axisbelow(True);axis.grid(axis='x',color='#e6eaed',lw=.7)
ax.set_title('A  Search effort across all 50 matched questions',loc='left',fontsize=10,color=INK,pad=15)
for y,(lang,name) in enumerate([('en','English'),('cy','Welsh'),('sw','Swahili')]):
 m=effort['languages'][lang]['metrics']['searches']
 for x,n in m['frequencies'].items():
  offsets=[(j-(n-1)/2)*.085 for j in range(n)]
  ax.scatter([int(x)]*n,[y+o for o in offsets],s=11,color=BLUE,alpha=.75,edgecolors='none')
 median=m['median'];ax.plot([median,median],[y-.32,y+.32],color=INK,lw=2)
 ax.text(102,y,f'median {median:g}',va='center',fontsize=8,color=INK)
 address=case['address_'+name.lower()]['searches']
 ax.scatter([address],[y],s=85,facecolors='none',edgecolors='#9b631d',linewidths=1.7,zorder=4)
 ax.annotate(f'{address}',(address,y),xytext=(7,8),textcoords='offset points',fontsize=8,color='#875416')
ax.set(yticks=[0,1,2],yticklabels=['English','Welsh','Swahili'],xlim=(-1,118),ylim=(2.55,-.55),xticks=[0,20,40,60,80,100],xlabel='Successful searches per selected run')
ax.text(0,1.04,'Each dot = one run    | = median    outlined circle = address example',transform=ax.transAxes,fontsize=8,color=GRAY)
bx.set_title('B  Compared with English on the same question',loc='left',fontsize=10,color=INK,pad=24)
colors=['#a4bbc4','#e2e6e9','#dfb78d'];labels=['Fewer searches','Same','More searches']
for y,lang in enumerate(['cy','sw']):
 m=effort['languages'][lang]['metrics']['searches'];start=0
 for key,color,label in zip(['less_than_english','equal_to_english','more_than_english'],colors,labels):
  n=m[key];bx.barh(y,n,left=start,height=.48,color=color,label=label if y==0 else None)
  bx.text(start+n/2,y,str(n),ha='center',va='center',fontsize=10,color=INK,fontweight='bold')
  start+=n
bx.set(yticks=[0,1],yticklabels=['Welsh','Swahili'],xlim=(0,50),ylim=(1.55,-.55),xticks=[0,10,20,30,40,50],xlabel='Number of matched questions (50 per comparison)')
bx.legend(loc='lower left',bbox_to_anchor=(0,1.0),ncol=3,frameon=False,fontsize=8,handlelength=1.3,columnspacing=2)
f.savefig(D/'figures/language-effort.pdf');f.savefig(D/'figures/language-effort.png',dpi=180);plt.close(f)
