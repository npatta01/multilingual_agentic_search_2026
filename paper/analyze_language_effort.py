"""Matched descriptive trace analysis; writes aggregates, never query/answer text.
Run audit_traces.py first to verify restored inputs. Selected finalized runs only.
"""
import collections
import json
import statistics
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
private=ROOT/'artifacts/private/paper-audit'
paths=json.loads((private/'selected_paths.json').read_text())['global']
languages={'en':'English','cy':'Welsh','sw':'Swahili'}
ids={lang:{k.split('-',1)[1] for k in paths if k.startswith(lang+'-')} for lang in languages}
assert all(v==ids['en'] for v in ids.values()) and len(ids['en'])==50
values={}
for lang in languages:
 values[lang]={}
 for q in sorted(ids[lang]):
  d=json.loads(Path(paths[f'{lang}-{q}']).read_text());events=d['events']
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
  values[lang][q]={'searches':counts['search_result'],'reads':counts['document_read'],
   'summaries':sum(summarized(e) for e in events if e['kind']=='model_start'),
   'reports':counts['researcher_report']}
result={'scope':'50 matched question identities in the selected Multilingual exports; descriptive effort, not correctness or a causal language effect. Successful search_result events; document_read events; model_start under a summarization ancestor.', 'n_questions':50,'languages':{}}
for lang,name in languages.items():
 result['languages'][lang]={'name':name,'metrics':{}}
 for metric in ['searches','reads','summaries','reports']:
  xs=[values[lang][q][metric] for q in ids[lang]]
  ds=[values[lang][q][metric]-values['en'][q][metric] for q in ids[lang]]
  result['languages'][lang]['metrics'][metric]={'frequencies':{str(x):xs.count(x) for x in sorted(set(xs))},'median':statistics.median(xs),'mean':statistics.mean(xs),'min':min(xs),'max':max(xs),'more_than_english':sum(x>0 for x in ds),'equal_to_english':sum(x==0 for x in ds),'less_than_english':sum(x<0 for x in ds),'median_paired_difference':statistics.median(ds)}
(ROOT/'paper/evidence/matched-language-effort.json').write_text(json.dumps(result,indent=2)+'\n')
for lang,v in result['languages'].items():print(lang,{m:(z['median'],z['more_than_english'],z['median_paired_difference']) for m,z in v['metrics'].items()})

# User-requested original English query: verify the displayed quote verbatim,
# ignoring LaTeX layout whitespace. Only this reviewed query is included.
case_map=json.loads((private/'case-map.json').read_text())
d=json.loads(Path(paths[case_map['address_english']]).read_text())
original=next(e['details']['query'] for e in d['events'] if e['kind']=='search_result')
body=(ROOT/'paper/working-note-body.tex').read_text()
shown=body.split(r'\begin{quote}\small',1)[1].split(r'\end{quote}',1)[0]
assert ' '.join(shown.split()) == ' '.join(original.split())
print('Displayed original English query verified against archived first search.')
