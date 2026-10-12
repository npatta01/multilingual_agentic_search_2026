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

# Compact visual grammar: lane color identifies purpose; marks show artifacts.
TEAL='#247e78'; GOLD='#a66520'; PURPLE='#73518c'
LANES=[
 ('INDEX','prepare once',BLUE,[('English documents','Corpus'),('Overlapping passages','2,048 tokens · overlap 256'),('Qwen embeddings','Separate dense index')]),
 ('ONE-SHOT','retrieve once',TEAL,[('Original question','Native language'),('Dense retrieval','500 documents'),('Rerank passages','Keep the best 50')]),
 ('AGENTIC','repeat as needed',GOLD,[('Search query','Original, then focused'),('Hybrid retrieval','128 dense + ≤32 BM25'),('Merge + rerank','≤10 docs · ≤3 snippets each')])]

def retrieval_panel(a,style='editorial',offset=0,scale=1):
 def yy(y):return offset+scale*y
 for row,(name,subtitle,color,stages) in enumerate(LANES):
  center=83-row*32
  if style=='mono':color=INK
  if style=='editorial':
   a.add_patch(Rectangle((0,yy(center-15)),100,scale*30,facecolor=['#eff4f8','#eef6f4','#faf3e9'][row],edgecolor='none'))
   a.add_patch(Rectangle((0,yy(center-15)),.65,scale*30,facecolor=color,edgecolor='none'))
  else:a.plot([0,100],[yy(center-16)]*2,color='#d3d8dc',lw=.6)
  label(a,2,yy(center+5),name,9,color,True)
  label(a,2,yy(center-7),subtitle,7.8,GRAY)
  if style=='route':a.plot([28,86],[yy(center+7)]*2,color=color,lw=2)
  for col,(title,detail) in enumerate(stages):
   x=[30,56,85][col]
   if style=='route':
    a.scatter([x],[yy(center+7)],s=60,facecolor='white',edgecolor=color,lw=1.5,zorder=3)
   else:
    # Sheets, passage strips, and ranked lists, each at the same small scale.
    if col==0 and row>0:
     t(a,x,yy(center+9),'?',10,True)
    elif row==0 and col==0:
     for dx in [1.3,0]:
      a.add_patch(Rectangle((x-3+dx,yy(center+5)),5.5,scale*9,facecolor='white',edgecolor=color,lw=.7))
      for dy in [7,10]:a.plot([x-2+dx,x+1.5+dx],[yy(center+dy)]*2,color=color,lw=.6)
    elif row==0 and col==2:
     for r in range(3):
      for c in range(5):a.add_patch(Rectangle((x-3+c*1.4,yy(center+4+r*3)),1,scale*2,facecolor=color if (r+c)%2 else '#aec0cc',edgecolor='none'))
    elif row==0 and col==1:
     for dy,dx in [(6,0),(10,1)]:a.plot([x-4+dx,x+3+dx],[yy(center+dy)]*2,color=color,lw=2)
    else:
     for dy,w in [(5,3),(9,5),(13,7)]:a.plot([x-3,x-3+w],[yy(center+dy)]*2,color=color,lw=1.8)
    if col<2:arrow(a,x+9,yy(center+8),[30,56,85][col+1]-11,yy(center+8))
   t(a,x,yy(center-3),title,8.6,True)
   t(a,x,yy(center-13),detail,8.2)

f,a=base(2.05)
retrieval_panel(a)
save(f,'retrieval-lanes')

# A local comparison sheet makes the visual alternatives inspectable.
f,a=base(7.1)
for style,offset,title in [('editorial',66,'A  Editorial strips  ·  selected'),('route',33,'B  Route map'),('mono',0,'C  Monochrome schematic')]:
 label(a,0,offset+32,title,11,INK,True)
 retrieval_panel(a,style,offset,.30)
f.savefig(D/'figures'/'method-style-comparison.png',dpi=180)
plt.close(f)

# Role labels and a small reader boundary replace four large cards.
f,a=base(1.85)
for x,name,color in [(9,'Lead',BLUE),(45,'Researcher',GOLD),(85,'Isolated reader',PURPLE)]:
 a.scatter([x],[85],s=85,color=color)
 t(a,x,70,name,9,True)
t(a,9,57,'question + brief',7.8)
t(a,45,57,'snippets + findings',7.8)
t(a,85,57,'full document',7.8)
arrow(a,14,85,38,85);t(a,26,94,'assign task',7.5)
arrow(a,38,48,14,48);t(a,26,40,'report findings',7.5)
arrow(a,52,85,77,85);t(a,65,94,'ID + question',7.5)
arrow(a,77,48,52,48);t(a,65,40,'excerpts + findings',7.5)
# Tool scope is explicit; exact names remain readable at paper width.
a.add_patch(Rectangle((33,3),67,29,facecolor='#faf3e9',edgecolor='none'))
label(a,35,23,'Researcher tools',8,GOLD,True)
label(a,35,10,'search  ·  read_document  ·  dismiss_search_results',8)
label(a,0,23,'Lead → Finalizer',8,BLUE,True)
label(a,0,10,'brief → answer; no tools',7.8)
save(f,'agents-tools-context')

# One-shot evidence flow is an inline strip rather than a row of cards.
f,a=base(.56)
a.plot([0,100],[5,5],color='#d4e5df',lw=2)
for x,title,detail in [(12,'50 passages','retrieved evidence'),(49,'Luna reader','facts + source spans'),(87,'Answer stage','answer + citations')]:
 t(a,x,72,title,9,True);t(a,x,30,detail,8)
arrow(a,25,58,35,58);arrow(a,64,58,73,58)
save(f,'one-shot-reader')

# Compact history strips preserve thresholds and retained context.
f,a=base(.83)
for y,name,trigger,color,out in [(74,'Messages','160k tokens',BLUE,'Summary + latest 16 messages'),(26,'Tool results','100k tokens',TEAL,'Latest 4 tool results')]:
 label(a,0,y,name,8.5,INK,True)
 for i in range(10):
  a.add_patch(Rectangle((17+i*2,y-11),1.4,22,facecolor=color if i>=6 else '#d6dfe5',edgecolor='none'))
 arrow(a,38,y,57,y);t(a,47.5,y+15,trigger,7.5)
 label(a,59,y,out,8.5,color,True)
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
f,a=base(4.5)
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
