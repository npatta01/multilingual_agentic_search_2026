"""Matched descriptive trace analysis; writes aggregates, never query/answer text.
Run audit_traces.py first to verify restored inputs. Selected finalized runs only.
"""
import collections
import json
import statistics
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
private=ROOT/'artifacts/private/paper-audit'
all_paths=json.loads((private/'selected_paths.json').read_text())
names={'ar':'Arabic','bn':'Bengali','cy':'Welsh','de':'German','en':'English','es':'Spanish','fi':'Finnish','fr':'French','hi':'Hindi','ru':'Russian','sw':'Swahili','ta':'Tamil','th':'Thai','ur':'Urdu','zh':'Chinese','gu':'Gujarati','kn':'Kannada','ml':'Malayalam','or':'Odia','pa':'Punjabi','te':'Telugu'}
failed_run_paths=[]
for track, paths in all_paths.items():
 languages={lang:names[lang] for lang in sorted({k.split('-')[0] for k in paths},key=lambda x:names[x])}
 ids={lang:{k.split('-',1)[1] for k in paths if k.startswith(lang+'-')} for lang in languages}
 reference=next(iter(ids.values()))
 assert all(v==reference for v in ids.values()) and len(reference)==50
 values={}
 failure_counts=collections.Counter()
 for lang in languages:
  values[lang]={}
  for q in sorted(ids[lang]):
   d=json.loads(Path(paths[f'{lang}-{q}']).read_text());events=d['events']
   first=next(e for e in events if e['kind'] in ('search_result','search_failure','search_cache_hit'))
   if first['kind']=='search_failure':
    failure_counts[first['details']['error_category']]+=1
    failed_run_paths.append(paths[f'{lang}-{q}'])
   nodes={e['run_id']:e for e in events if e['kind']=='chain_start'}
   def summarized(e):
    parent=e['parent_run_id'];seen=set()
    while parent and parent not in seen:
     seen.add(parent);node=nodes.get(parent)
     if node is None:return False
     if (node.get('details') or {}).get('source')=='summarization':return True
     parent=node['parent_run_id']
    return False
   counts=collections.Counter(e['kind'] for e in events)
   values[lang][q]={'searches':counts['search_result']+counts['search_cache_hit'],'reads':counts['document_read'],
    'summaries':sum(summarized(e) for e in events if e['kind']=='model_start'),
    'reports':counts['researcher_report']}
 result={'scope':f'All {len(languages)} languages, 50 matched question identities per language in selected {track} exports. Descriptive effort, not correctness or causal language effect. Successful search_result and search_cache_hit events; document_read events; model_start under a summarization ancestor.', 'n_questions':50,'first_search_failure_categories':dict(failure_counts),'languages':{}}
 for lang,name in languages.items():
  result['languages'][lang]={'name':name,'metrics':{}}
  for metric in ['searches','reads','summaries','reports']:
   xs=[values[lang][q][metric] for q in ids[lang]]
   m={'frequencies':{str(x):xs.count(x) for x in sorted(set(xs))},'median':statistics.median(xs),'mean':statistics.mean(xs),'min':min(xs),'max':max(xs),'p90':sorted(xs)[44]}
   if 'en' in values:
    ds=[values[lang][q][metric]-values['en'][q][metric] for q in ids[lang]]
    m.update(more_than_english=sum(x>0 for x in ds),equal_to_english=sum(x==0 for x in ds),less_than_english=sum(x<0 for x in ds),median_paired_difference=statistics.median(ds))
   result['languages'][lang]['metrics'][metric]=m
 xs=[v['searches'] for l in values.values() for v in l.values()]
 result['pooled_searches']={'n':len(xs),'median':statistics.median(xs),'p90':sorted(xs)[int(.9*len(xs))-1],'max':max(xs),'at_least_50':sum(x>=50 for x in xs)}
 filename='matched-language-effort.json' if track=='global' else 'indic-language-effort.json'
 (ROOT/'paper/evidence'/filename).write_text(json.dumps(result,indent=2)+'\n')
 print(track,result['pooled_searches'],'medians', {v['name']:v['metrics']['searches']['median'] for v in result['languages'].values()})
(ROOT/'paper/evidence/first-search-failures.json').write_text(json.dumps({'affected_submission_rows':len(failed_run_paths),'distinct_runs':len(set(failed_run_paths)),'reused_rows':len(failed_run_paths)-len(set(failed_run_paths))},indent=2)+'\n')
paths=all_paths['global']

# User-requested original English query: verify the displayed quote verbatim,
# ignoring LaTeX layout whitespace. Only this reviewed query is included.
case_map=json.loads((private/'case-map.json').read_text())
d=json.loads(Path(paths[case_map['address_english']]).read_text())
original=next(e['details']['query'] for e in d['events'] if e['kind']=='search_result')
body=(ROOT/'paper/working-note-body.tex').read_text()
shown=body.split(r'\begin{quote}\small',1)[1].split(r'\end{quote}',1)[0]
assert ' '.join(shown.split()) == ' '.join(original.split())
print('Displayed original English query verified against archived first search.')
