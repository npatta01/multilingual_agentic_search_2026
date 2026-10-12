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

# Use document, passage, vector and ranked-list marks rather than process boxes.
def page(a,x,y,w=9,h=13,color=BLUE):
 a.add_patch(Rectangle((x,y),w,h,facecolor='white',edgecolor=color,lw=.8))
 for frac in [.25,.5,.75]:a.plot([x+1.2,x+w-1.2],[y+h*frac]*2,color=color,lw=.7)
def stack(a,x,y):
 for offset in [3,1.5,0]:page(a,x+offset,y+offset)
def ranked(a,x,y,color=BLUE):
 for i,width in enumerate([13,10,8,5]):
  a.plot([x,x+width],[y-3*i]*2,color=color,lw=2.5,solid_capstyle='round')
def passage_marks(a,x,y):
 for i in range(3):
  a.add_patch(Rectangle((x+i*1.5,y-i*4),14,3,facecolor='#dce6ed',edgecolor='none'))
  a.add_patch(Rectangle((x+i*1.5,y-i*4),3,3,facecolor=BLUE,edgecolor='none'))
f,a=base(3.3)
label(a,0,97,'Prepare searchable passages',10,BLUE,True)
stack(a,5,75)
passage_marks(a,29,86)
for row in range(4):
 for col in range(8):
  a.add_patch(Rectangle((56+col*1.8,76+row*2.5),1.4,1.8,facecolor=['#dce6ed','#82a7bd',BLUE][(row+col*2)%3],edgecolor='none'))
for y in [77,81,85]:
 a.scatter([84],[y],s=10,color=BLUE);a.plot([87,98],[y,y],color='#82a7bd',lw=2)
for x,u in [(19,27),(46,53),(72,80)]:arrow(a,x,82,u,82)
for x,s in [(10,'English documents'),(36,'Overlapping passages'),(63,'Qwen embeddings'),(91,'Dense index')]:t(a,x,68,s,8.5,True)
t(a,36,61,'2,048 tokens · overlap 256',8)
t(a,86,61,'Built per system',8)
a.plot([0,100],[56,56],color='#ccd4da',lw=.7)
label(a,0,51,'One-shot · retrieve once',10,BLUE,True)
t(a,9,39,'Original\nquestion',9,True);ranked(a,28,43);ranked(a,55,43);stack(a,86,31)
for x,u in [(17,25),(43,52),(70,82)]:arrow(a,x,38,u,38)
t(a,34,26,'Dense: 500 docs',8.5);t(a,63,26,'Rerank passages',8.5);t(a,91,26,'50 passages',8.5)
a.plot([0,100],[21,21],color='#ccd4da',lw=.7)
label(a,0,16,'Agentic · retrieve as needed',10,BLUE,True)
t(a,9,3,'Search\nquery',9,True)
ranked(a,27,7);ranked(a,35,7,'#468478');ranked(a,56,7)
for x,u in [(17,25),(49,53),(70,82)]:arrow(a,x,2,u,2)
for y in [-4,1,6]:
 a.scatter([84],[y],s=12,color='#468478');a.plot([87,99],[y+1,y+1],color=BLUE,lw=1.6);a.plot([87,94],[y-1,y-1],color='#a6b9c7',lw=1.2)
t(a,37,-10,'128 dense + ≤32 BM25',8);t(a,63,-10,'Merge + rerank',8.5);t(a,91,-10,'≤10 docs · ≤3 snippets',8)
a.set_ylim(-15,100)
save(f,'retrieval-lanes')

# Role scopes: tool names stay inside the researcher boundary.
f,a=base(2.45)
label(a,1,95,'Who can do what?',11,BLUE,True)
card(a,0,48,27,41,'Lead agent','sees question + brief\nassigns research tasks\nupdates findings and gaps')
a.add_patch(FancyBboxPatch((39,48),61,41,boxstyle='round,pad=0,rounding_size=1',facecolor='#eef4f8',edgecolor=BLUE,lw=.8))
t(a,69.5,83,'Researcher · sees snippets and findings',9,True)
t(a,69.5,71,'search(query) → ranked snippets',9)
t(a,69.5,62,'read_document(id, question)   |   dismiss_search_results(reason)',8)
t(a,69.5,52,'Read or dismiss results before the next search',7.5)
arrow(a,27,80,39,80);t(a,33,85,'task',8)
arrow(a,39,55,27,55);t(a,33,43,'report',8)
card(a,0,1,27,28,'Finalizer','sees evidence brief\nno tools → English answer')
arrow(a,13.5,48,13.5,29)
card(a,39,1,61,28,'Isolated reader · full document stays here','extract excerpts → check source locations → write findings')
arrow(a,50,48,50,29);t(a,65,40,'document ID + focused question',8)
arrow(a,92,29,92,48);t(a,85,35,'findings',7.5)
save(f,'agents-tools-context')

# Main one-shot path; raw-input frequency is reported in the caption.
f,a=base(1.05)
card(a,0,16,24,68,'50 passages','retrieved evidence')
card(a,34,16,28,68,'Luna reader','facts + source spans')
card(a,74,16,26,68,'Answer stage','answer + citations')
arrow(a,24,50,34,50);arrow(a,62,50,74,50)
save(f,'one-shot-reader')

# Before/after compaction, separated from retrieval/agent tool scope.
f,a=base(1.55)
label(a,1,96,'Separate researcher conversation',10,BLUE,True)
label(a,1,72,'Messages',9,INK,True)
for x in range(21,47,5):
 a.add_patch(Rectangle((x,61),3.5,20,facecolor='#cad7e0',edgecolor='white'))
arrow(a,49,71,65,71);t(a,57,88,'160k tokens',8)
card(a,67,55,33,30,'Summary + recent messages','retain the latest 16')
label(a,1,25,'Tool results',9,INK,True)
for x in range(21,47,5):
 a.add_patch(Rectangle((x,15),3.5,20,facecolor='#ccdcd3',edgecolor='white'))
arrow(a,49,25,65,25);t(a,57,42,'100k tokens',8)
card(a,67,9,33,30,'Recent tool results','retain the latest 4')
save(f,'context-compaction')

# Additional evidence after the pooled median, not counterfactual accuracy.
late=json.loads((D/'evidence/late-cited-evidence.json').read_text())
c=late['counts'];total=c['above_median']
f,a=base(1.55)
label(a,0,94,'Did later searches find sources cited in the final answer?',10,BLUE,True)
items=[('late_cited_source','Yes: new cited source','#367c80'),('all_cited_sources_early','All cited sources found by 14','#adbcc7'),('no_citations','No final citations','#d5c6b1')]
x=0
for key,title,color in items:
 width=100*c[key]/total
 a.add_patch(Rectangle((x,42),width,33,facecolor=color,edgecolor='white',lw=1))
 a.text(x+width/2,58,f'{c[key]} ({100*c[key]/total:.0f}%)',ha='center',va='center',fontsize=10,weight='bold',color='white' if key=='late_cited_source' else INK)
 x+=width
for x,(key,title,color) in zip([0,32,76],items):
 a.add_patch(Rectangle((x,14),2,9,facecolor=color,edgecolor='none'))
 label(a,x+3,18,title,7.8)
label(a,0,3,'366 runs continued beyond the median of 14 searches; final citations checked against traces.',8,GRAY)
save(f,'late-evidence')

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
