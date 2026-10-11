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
from matplotlib.patches import FancyBboxPatch, Rectangle

def card(a,x,y,w,h,title,detail='',color=BLUE):
 a.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0,rounding_size=1.1',facecolor='#f5f8fa',edgecolor=color,linewidth=.8))
 t(a,x+w/2,y+h*(.70 if detail else .5),title,9,True)
 if detail:t(a,x+w/2,y+h*.31,detail,8)

def label(a,x,y,s,size=9,color=INK,bold=False):
 a.text(x,y,s,ha='left',va='center',fontsize=size,color=color,weight='bold' if bold else 'normal')

# Explicit indexing and runtime data objects, aligned for comparison.
f,a=base(3.8)
label(a,1,97,'Offline: build an index for each system',10,BLUE,True)
card(a,0,73,19,17,'English corpus','documents')
card(a,25,73,24,17,'Passages','2,048 tokens\n256-token overlap')
card(a,55,73,23,17,'Qwen embeddings','passage vectors')
card(a,84,73,16,17,'Dense index','per system')
for x,u in [(19,25),(49,55),(78,84)]:arrow(a,x,81,u,81)
label(a,26,66,'Passage text also supplies the agentic BM25 index.',8,GRAY)
a.plot([0,100],[61,61],color='#ccd4da',lw=.7)
label(a,1,55,'A  One-shot: one retrieval, then an answer',10,BLUE,True)
for args in [(0,33,21,16,'Original question','query embedding'),(26,33,22,16,'Dense retrieval','500 documents'),(53,33,21,16,'Rerank passages','top 50'),(79,33,21,16,'Read → answer','fixed packet')]:card(a,*args)
for x,u in [(21,26),(48,53),(74,79)]:arrow(a,x,41,u,41)
label(a,1,24,'B  Agentic tool: repeat retrieval when more evidence is needed',10,BLUE,True)
for args in [(0,2,21,16,'Search query','original, then focused'),(26,2,22,16,'Dense + BM25','128 + ≤32 passages'),(53,2,21,16,'Merge → rerank','remove duplicates'),(79,2,21,16,'Document snippets','≤10 docs; ≤3 each')]:card(a,*args)
for x,u in [(21,26),(48,53),(74,79)]:arrow(a,x,10,u,10)
save(f,'retrieval-lanes')

# Roles and exchanged evidence, not a list of framework components.
f,a=base(3.1)
label(a,1,97,'Agentic research with LangChain Deep Agents / LangGraph',10,BLUE,True)
card(a,0,60,25,27,'Lead agent','question + brief\nchoose next evidence need')
card(a,37,60,28,27,'Researcher','one focused assignment\nup to 2 active at a time')
card(a,78,60,22,27,'Search tool','hybrid retrieval\nranked snippets')
arrow(a,25,79,37,79);t(a,31,84,'assign',7.5)
arrow(a,37,66,25,66);t(a,31,58,'findings\n+ gaps',7.5)
arrow(a,65,79,78,79);t(a,71.5,84,'query',7.5)
arrow(a,78,66,65,66);t(a,71.5,70,'snippets',7.5)
card(a,0,22,25,22,'Finalizer','brief → English answer\nno tools')
arrow(a,12.5,60,12.5,44);t(a,20,51,'finish',7.5)
card(a,37,22,63,22,'Isolated document reader','full document → exact excerpts → source-location check → findings')
arrow(a,44,60,44,44);t(a,58,50,'read_document(id, question)',7)
t(a,82,49,'findings',7.5)
arrow(a,91,44,91,54);a.plot([91,64],[54,54],color=GRAY,lw=1.1);arrow(a,64,54,64,60)
label(a,1,13,'Before searching again, the researcher reads or dismisses the current results.',8,GRAY)
a.plot([0,100],[8,8],color='#ccd4da',lw=.7)
label(a,1,3,'Researcher history: 160k tokens → summary + 16 recent messages',8,BLUE)
label(a,1,-3,'Tool context: 100k tokens → clear old results, retain 4 recent results',8,BLUE)
a.set_ylim(-6,100)
save(f,'agents-tools-context')

# Recorded actions; clue card is an author-written paraphrase of the full question.
f,a=base(6.15)
def left(x,y,s,size=9,color=INK,bold=False):
 a.text(x,y,s,ha='left',va='top',fontsize=size,color=color,weight='bold' if bold else 'normal',linespacing=1.3)
a.add_patch(FancyBboxPatch((0,75),100,25,boxstyle='round,pad=0,rounding_size=1',facecolor='#edf3f7',edgecolor='none'))
left(2,98,'QUESTION  ·  Find the Oscar category and ceremony year',11,BLUE,True)
left(2,93,'Five films in one category, 1980–2020; no film titles are supplied.',9)
left(2,88.5,'Director birthplaces: winner → New York; nominees → France, Colorado,',9)
left(2,85,'Illinois, Ohio. Two films have the same person as writer and director.',9)
left(2,80.5,'One title contains an animal, another a mythical creature. [Clues paraphrased]',9)
left(2,72,'SEARCH',8,GRAY,True);left(15,72,'ACTION',8,GRAY,True);left(56,72,'EVIDENCE / NEXT DECISION',8,GRAY,True)
rows=[
 ('1',67,'Submit the complete original question.','Read a director list and an Oscar record.\nNo matching film group yet.',BLUE),
 ('2–11',58,'Explore director / birthplace clues.','Retain Fincher → Colorado.\nFirst report is incomplete.','#a56b32'),
 ('12–15',49,'Try animal and creature titles.','No matching category or year.\nSecond report is incomplete.','#a56b32'),
 ('16',40,'Search Fincher’s Oscar-nominated films.','Use a director from the earlier report\nto narrow the next search.',BLUE),
 ('17',31,'Search for a complete ceremony list;\nread a returned ceremony record.','Find the five-film group: War Horse +\nThe Girl with the Dragon Tattoo.',BLUE),
 ('18–20',22,'Check birthplaces, films and date.','Category/year identified; one writer–\ndirector overlap still unchecked.','#297567')]
for n,y,action,evidence,c in rows:
 left(2,y,n,9,c,True);left(15,y,action,8.5);left(56,y,evidence,8.5)
 a.plot([1,99],[y-7,y-7],color='#dce3e8',lw=.65)
a.add_patch(FancyBboxPatch((0,0),100,12,boxstyle='round,pad=0,rounding_size=1',facecolor='#edf5f1',edgecolor='none'))
left(2,11,'ANSWER  ·  Best Cinematography, 2012',11,'#225f51',True)
left(2,6.5,'Winner: Hugo. Nominees: The Artist, The Girl with the Dragon Tattoo,',8.5)
left(2,3,'The Tree of Life, War Horse. 20 searches · 22 reads · 3 research reports.',8.5)
save(f,'recorded-case')

# All languages in each track: full distributions and directly labelled summaries.
for track,filename,out in [('Multilingual','matched-language-effort.json','language-effort'),('Indic','indic-language-effort.json','language-effort-indic')]:
 effort=json.loads((D/'evidence'/filename).read_text());langs=list(effort['languages'].items());n=len(langs)
 highlights=json.loads((D/'evidence/effort-outliers.json').read_text())['cases'] if track=='Multilingual' else {}
 by_language={v['language']:(label,v) for label,v in highlights.items()}
 f,ax=plt.subplots(figsize=(7.2,1.05+n*.245+(.38 if highlights else 0)))
 f.subplots_adjust(left=.145,right=.99,top=.83,bottom=.20 if highlights else .12)
 ax.spines[['top','right','left']].set_visible(False)
 ax.spines['bottom'].set_color('#a7b2bb');ax.tick_params(axis='both',labelsize=9,length=0,pad=5)
 ax.set_axisbelow(True);ax.grid(axis='x',color='#e6eaed',lw=.6)
 f.suptitle(f'Search effort across all {n} {track} languages',x=.015,ha='left',fontsize=11,fontweight='bold',color=INK)
 f.text(.145,.89,'Each dot = one run    dark bar = median    50 runs per language',fontsize=8,color=GRAY)
 for y,(lang,v) in enumerate(langs):
  m=v['metrics']['searches']
  for x,count in m['frequencies'].items():
   offsets=[(j-(count-1)/2)*.067 for j in range(count)]
   ax.scatter([int(x)]*count,[y+o for o in offsets],s=9,color=BLUE,alpha=.65,edgecolors='none')
  ax.plot([m['median']]*2,[y-.29,y+.29],color=INK,lw=2)
  for pos,key in [(109,'median'),(122,'p90'),(134,'max')]:
   highlighted=key=='max' and lang in by_language
   value=f'{m[key]:g}'+(' '+by_language[lang][0] if highlighted else '')
   ax.text(pos,y,value,ha='center',va='center',fontsize=8,color='#94421b' if highlighted else INK,weight='bold' if highlighted else 'normal',bbox=dict(boxstyle='round,pad=.22',facecolor='#fff0df',edgecolor='none') if highlighted else None)
  if lang in by_language:
   ax.scatter([m['max']],[y],s=55,facecolors='none',edgecolors='#94421b',linewidths=1.3,zorder=5)
 for pos,title in [(109,'Median'),(122,'P90'),(134,'Max')]:ax.text(pos,-.8,title,ha='center',va='bottom',fontsize=8,color=INK,fontweight='bold')
 ax.set(yticks=range(n),yticklabels=[v['name'] for _,v in langs],xlim=(-1,141),ylim=(n-.4,-.8),xticks=[0,20,40,60,80,100],xlabel='Successful search calls per selected run')
 if highlights:
  for y,label in [(.055,'A'),(.017,'B')]:
   v=highlights[label];name='English' if v['language']=='en' else 'Bengali'
   f.text(.015,y,f"{label}  {name}: {v['search_calls']} searches → {v['reads']} reads → no answer found",fontsize=8.5,color='#94421b',weight='bold')
 f.savefig(D/'figures'/f'{out}.pdf');f.savefig(D/'figures'/f'{out}.png',dpi=180);plt.close(f)
