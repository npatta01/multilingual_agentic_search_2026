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
# Equality here means the same text in the same language, not a translation.
summary['verbatim_original_followups'] = {}
for track, by_case in selected.items():
 repeats = []
 for key, path in by_case.items():
  calls = [e for e in trace(path)['events'] if e['kind'] in ['search_result', 'search_cache_hit', 'search_failure']]
  repeats.append(sum(e['details'].get('query') == queries[key] for e in calls[1:]))
 summary['verbatim_original_followups'][track] = {'calls': sum(repeats), 'run_rows': sum(n > 0 for n in repeats)}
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
# Additional selected walkthrough: map stays private; public evidence contains only counts.
walk_map = json.loads((D/'walkthrough-map.json').read_text())
k = walk_map['awards']; d = trace(selected['global'][k]); ev = d['events']
searches = [e for e in ev if e['kind'] == 'search_result']
reports = [e for e in ev if e['kind'] == 'researcher_report']
final = next(e['details'] for e in reversed(ev) if e['kind'] == 'final_answer')
cited = set(final['cited_document_ids'])
first_retrieved = next(n for n,e in enumerate(searches,1) if cited.intersection(e['details']['document_ids']))
report_at = [sum(e['kind']=='search_result' for e in ev[:ev.index(r)+1]) for r in reports]
export = ROOT/'submissions/mast-2026/agentic-global-r1/submission-files'/f'{k.split("-")[0]}.jsonl'
row = next(json.loads(line) for line in export.read_text().splitlines() if str(json.loads(line)['query_id']) in [k,k.split('-')[1]])
assert row['result'][-1]['output'].rsplit('Exact Answer:',1)[-1].strip() == final['exact_answer'].strip()
assert [r['details']['partial'] for r in reports] == [True,True,False]
assert report_at == [11,15,20] and first_retrieved == 17
summary['awards_walkthrough'] = {
 'searches':len(searches), 'reads':sum(e['kind']=='document_read' for e in ev),
 'reports':len(reports), 'report_after_search':report_at,
 'report_partial':[r['details']['partial'] for r in reports],
 'first_final_citation_retrieved_at_search':first_retrieved,
 'seconds':max(e['elapsed_seconds'] for e in ev), 'export_matches_trace':True,
 'scope':'Selected recorded trajectory; figure uses author-written paraphrases. Academy check is post-run, not agent browsing or organizer judgment.'}
# Selected cross-language versions of the same running example; emit no IDs/text.
awards_cases = {}
awards_qid = walk_map['awards'].split('-', 1)[1]
for language in ['en', 'sw', 'cy', 'hi']:
 key = language + '-' + awards_qid
 events = trace(selected['global'][key])['events']
 successful = [e for e in events if e['kind'] in ['search_result', 'search_cache_hit']]
 answer = next(e['details'] for e in reversed(events) if e['kind'] == 'final_answer')
 reads = [e for e in events if e['kind'] == 'document_read' and e['details']['document_id'] in cited]
 export = ROOT/'submissions/mast-2026/agentic-global-r1/submission-files'/f'{language}.jsonl'
 row = next(json.loads(line) for line in export.read_text().splitlines() if str(json.loads(line)['query_id']) in [key, awards_qid])
 assert row['result'][-1]['output'].rsplit('Exact Answer:', 1)[-1].strip() == answer['exact_answer'].strip()
 awards_cases[language] = {
  'searches': len(successful),
  'first_reference_found': next(n for n,e in enumerate(successful,1) if cited.intersection(e['details'].get('document_ids',[]))),
  'reference_read': any(e['details']['result'].get('status') != 'failed' for e in reads),
  'reference_first_read_after_search': sum(e['kind'] in ['search_result', 'search_cache_hit'] for e in events[:events.index(reads[0])+1]),
  'reference_read_focus_visual_effects': 'visual effects' in reads[0]['details'].get('focused_question', '').lower(),
  'reference_cited': bool(cited.intersection(answer['cited_document_ids'])),
  'export_matches': True,
 }
 if language == 'hi':
  statements = [finding['statement'] for finding in reads[0]['details']['result'].get('findings', [])]
  assert len(statements) == 2 and not any('cinematography' in text.lower() for text in statements)
  assert 'Angus Wall' in statements[0] and 'Rob Legato' in statements[1]
  assert 'complete five-film lineup' in answer['explanation']
ceilings = collections.Counter(trace(path)['metadata']['config']['research']['max_searches'] for by_case in selected.values() for path in by_case.values())
comparison = {
 'scope': 'Four selected language versions of the awards example, from the Multilingual submission. English final citations define the comparison source; no gold answer judgments.',
 'configured_global_search_ceilings': dict(ceilings),
 'cases': awards_cases,
}
(ROOT/'paper/evidence/awards-language-comparison.json').write_text(json.dumps(comparison,indent=2)+'\n')
# The Indic note uses its own selected exports, not the Multilingual examples.
indic_awards = {}
for language in ['bn', 'gu', 'hi', 'kn', 'ml', 'or', 'pa', 'ta', 'te']:
 key = language + '-' + awards_qid
 path = selected['indic'][key]
 events = trace(path)['events']
 successful = [e for e in events if e['kind'] in ['search_result', 'search_cache_hit']]
 answer = next(e['details'] for e in reversed(events) if e['kind'] == 'final_answer')
 reads = [e for e in events if e['kind'] == 'document_read' and e['details']['document_id'] in cited]
 export = ROOT/'submissions/mast-2026/agentic-indic-r2/submission-files'/f'{language}.jsonl'
 row = next(json.loads(line) for line in export.read_text().splitlines() if str(json.loads(line)['query_id']) in [key, awards_qid])
 assert row['result'][-1]['output'].rsplit('Exact Answer:', 1)[-1].strip() == answer['exact_answer'].strip()
 indic_awards[language] = {
  'searches': len(successful),
  'first_reference_found': next(n for n,e in enumerate(successful,1) if cited.intersection(e['details'].get('document_ids', []))),
  'reference_read_after_searches': [sum(e['kind'] in ['search_result', 'search_cache_hit'] for e in events[:events.index(r)+1]) for r in reads],
  'reference_cited': bool(cited.intersection(answer['cited_document_ids'])),
  'output_names_cinematography_2012': 'cinematography' in answer['exact_answer'].lower() and '2012' in answer['exact_answer'],
  'reused_multilingual_trajectory': path == selected['global'].get(key),
  'export_matches': True,
 }
 if language in ['bn', 'hi']:
  assert len(reads) >= 2
  first = ' '.join(f['statement'] for f in reads[0]['details']['result']['findings'])
  second = ' '.join(f['statement'] for f in reads[1]['details']['result']['findings'])
  assert 'cinematography' in reads[0]['details']['focused_question'].lower()
 if language == 'bn':
  assert 'War Horse' not in first
  assert all(title in second for title in ['Hugo', 'The Artist', 'The Girl with the Dragon Tattoo', 'The Tree of Life', 'War Horse'])
  assert 'Alexander Payne' in first and 'Woody Allen' in first
  indic_awards[language]['focused_reread_returned_matching_film_lineup'] = True
 if language == 'hi':
  assert 'Art Direction' in first
  assert 'does not show the category' in first
  indic_awards[language]['first_read_mixed_categories_without_heading'] = True
(ROOT/'paper/evidence/indic-awards-comparison.json').write_text(json.dumps({
 'scope': 'Selected awards question in all nine Indic exports. The ceremony page used in the existing published example defines the reference. Outputs are trace observations, not case-level organizer judgments.',
 'cases': indic_awards,
},indent=2)+'\n')
summary['scope']='Selected exports, not all attempts. Reused cross-track rows counted twice. Case aliases are deidentified; English citations are comparison anchors, not relevance judgments.'
(ROOT/'paper/evidence/trace-audit-2026-10-10.json').write_text(json.dumps(summary,indent=2)+'\n')
print('Audited',sum(len(v) for v in st.values()),'selected rows; saved sanitized summary.')
