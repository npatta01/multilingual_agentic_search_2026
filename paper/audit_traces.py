"""Audit restored private traces; emit only aggregates and deidentified case metrics.
Run from the repository root after the checksummed trace restore documented in README.
Requires decrypted-queries/paper-audit and artifacts/private/paper-audit/restored.
The private case-map.json maps publication aliases to benchmark IDs; no raw text is emitted.
"""
from pathlib import Path
import json,collections,statistics
ROOT=Path.cwd();D=ROOT/'artifacts/private/paper-audit';rest=D/'restored'
queries={}
for p in (ROOT/'decrypted-queries/paper-audit').rglob('*.jsonl'):
 for line in p.read_text().splitlines():
  r=json.loads(line);k=r['case_id'];q=r['question'];assert k not in queries or queries[k]==q;queries[k]=q
paths=list(rest.rglob('trajectory.json'))
def resolve(s,k=None):
 s=s[s.index('artifacts/private/'):] if 'artifacts/private/' in s else s
 if s.endswith('answers.jsonl'):
  row=next(json.loads(l) for l in (rest/s).read_text().splitlines() if json.loads(l).get('case_id')==k)
  return resolve(row['trace_path'])
 found=[p for p in paths if str(p).endswith(s)]
 if len(found)!=1:raise ValueError((s,len(found)))
 return found[0]
g=json.load(open('submissions/mast-2026/agentic-global-r1/manifest.json'))['selected'];i=json.load(open('submissions/mast-2026/agentic-indic-r2/manifest.json'))['cases']
selected={'global':{r['case_id']:resolve(r['source'],r['case_id']) for r in g},'indic':{k:resolve(v['trace_path']) for k,v in i.items()}}
cache={}
def trace(p):
 if str(p) not in cache:cache[str(p)]=json.loads(p.read_text())
 return cache[str(p)]
def stats(d):
 ev=d['events'];ct=collections.Counter(e['kind'] for e in ev)
 first=next(e for e in ev if e['kind'] in ['search_result','search_failure','search_cache_hit'])
 fin=next(e['details'] for e in reversed(ev) if e['kind']=='final_answer')
 return {'first_matches_original':first['details']['query']==queries[d['metadata']['case_id']], 'first_kind':first['kind'],'override':first['details'].get('requested_query',first['details']['query'])!=first['details']['query'],'searches':ct['search_result'],'reads':ct['document_read'],'reports':ct['researcher_report'],'model_calls':ct['model_end'],'seconds':max(e['elapsed_seconds'] for e in ev),'support':fin['support_status'],'answer':fin['exact_answer'],'citations':fin['cited_document_ids']}
for paths_by_case in selected.values():
 for path in paths_by_case.values():
  rc=trace(path)['metadata']['config']['researcher']
  assert [rc[k] for k in ['compaction_trigger_tokens','compaction_keep_messages','tool_context_trigger_tokens','tool_context_keep_results']]==[160000,16,100000,4]
st={t:{k:stats(trace(p)) for k,p in m.items()} for t,m in selected.items()}
summary={'selected_first_search':{t:{'rows':len(m),'matches_original':sum(x['first_matches_original'] for x in m.values()),'overrode_agent_request':sum(x['override'] for x in m.values()),'first_event_kinds':dict(collections.Counter(x['first_kind'] for x in m.values()))} for t,m in st.items()}}
# Private map selects illustrative cases without publishing query identities.
case_map=json.loads((D/'case-map.json').read_text())
case_metrics={}
for alias,k in case_map.items():
 d=trace(selected['global'][k]);ev=d['events'];nodes={e['run_id']:e for e in ev if e['kind']=='chain_start'}
 def summary_call(e):
  parent=e['parent_run_id'];seen=set()
  while parent and parent not in seen:
   seen.add(parent);n=nodes.get(parent)
   if not n:return False
   if (n.get('details') or {}).get('source')=='summarization':return True
   parent=n['parent_run_id']
  return False
 v={a:b for a,b in st['global'][k].items() if a not in ['answer','citations']}
 anchor=case_map[alias.split('_')[0]+'_english'];docs=set(st['global'][anchor]['citations'])
 v['summary_model_calls']=sum(summary_call(e) for e in ev if e['kind']=='model_start')
 v['english_citation_in_first_result']=bool(docs & set(next(e['details']['document_ids'] for e in ev if e['kind']=='search_result')))
 v['english_citation_ever_retrieved']=bool(docs & {x for e in ev if e['kind']=='search_result' for x in e['details']['document_ids']})
 v['english_citation_ever_read']=bool(docs & {e['details']['document_id'] for e in ev if e['kind']=='document_read'})
 export=ROOT/'submissions/mast-2026/agentic-global-r1/submission-files'/f'{k.split("-")[0]}.jsonl'
 row=next(json.loads(line) for line in export.read_text().splitlines() if str(json.loads(line)['query_id']) in [k,k.split('-')[1]])
 output=row['result'][-1]['output'].rsplit('Exact Answer:',1)[-1].strip()
 assert output==st['global'][k]['answer'].strip(), 'case export/trace mismatch'
 v['export_matches_trace']=True
 v['report_finding_counts']=[len(e['details']['findings']) for e in ev if e['kind']=='researcher_report']
 case_metrics[alias]=v
summary['illustrative_cases']=case_metrics
summary['scope']='Selected exports, not all attempts. Reused cross-track rows counted twice. Case aliases are deidentified; English citations are comparison anchors, not relevance judgments.'
(ROOT/'paper/evidence/trace-audit-2026-10-10.json').write_text(json.dumps(summary,indent=2)+'\n')
print('Audited',sum(len(v) for v in st.values()),'selected rows; saved sanitized summary.')
