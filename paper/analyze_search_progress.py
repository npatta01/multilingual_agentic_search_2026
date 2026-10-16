"""Selected-run search yield and language behavior; emit sanitized aggregates only.

Optional offline detector: lingua-language-detector==2.2.0 (Apache-2.0),
installed in ignored tmp/paper-analysis-deps; no text leaves the host.
Citation appearance measures source discovery, never answer correctness.
"""
import collections
import hashlib
import json
import statistics
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tmp/paper-analysis-deps'))
from importlib.metadata import version
from lingua import Language, LanguageDetectorBuilder
assert version("lingua-language-detector")=="2.2.0", "Audit requires the pinned offline detector version"
LANGS=[Language.ARABIC,Language.BENGALI,Language.WELSH,Language.GERMAN,
 Language.ENGLISH,Language.SPANISH,Language.FINNISH,Language.FRENCH,
 Language.HINDI,Language.RUSSIAN,Language.SWAHILI,Language.TAMIL,Language.THAI,
 Language.URDU,Language.CHINESE,Language.GUJARATI,Language.PUNJABI,Language.TELUGU]
detector=LanguageDetectorBuilder.from_languages(*LANGS).build()
private=ROOT/'artifacts/private/paper-audit'
cachepath=private/'query-language-labels-v1.json'
cache=json.loads(cachepath.read_text()) if cachepath.exists() else {}
def classify(text):
 key=hashlib.sha256(text.encode()).hexdigest()
 if key not in cache:
  vals=detector.compute_language_confidence_values(text)
  if not vals:cache[key]={'label':'ambiguous','top':'none','confidence':0}
  else:
   top=vals[0];margin=top.value-vals[1].value if len(vals)>1 else top.value
   label=('english' if top.language==Language.ENGLISH else 'other') if top.value>=.8 and margin>=.2 else 'ambiguous'
   cache[key]={'label':label,'top':top.language.name.lower(),'confidence':round(top.value,5)}
 return cache[key]['label']
all_paths=json.loads((private/'selected_paths.json').read_text())
input_hashes=sorted(hashlib.sha256(Path(p).read_bytes()).hexdigest() for paths in all_paths.values() for p in paths.values())
result={'input_identity':{'selected_trace_rows':len(input_hashes),'sha256_of_sorted_trace_sha256s':hashlib.sha256(''.join(input_hashes).encode()).hexdigest()},'scope':'Selected submitted trajectories, successful search_result and search_cache_hit calls. Final citations are discovery anchors, not correctness or relevance labels. English-run citations in matched analysis are not gold judgments.',
 'language_method':{'package':'lingua-language-detector','version':'2.2.0','confidence_min':.8,'margin_min':.2,'candidates':[x.name.lower() for x in LANGS],'scope':'Automatic whole-query labels; names, fragments, mixed text, and unsupported languages can be ambiguous.'},'tracks':{}}
for track,paths in all_paths.items():
 records={}
 for key,path in paths.items():
  events=json.loads(Path(path).read_text())['events']
  searches=[e for e in events if e['kind'] in ('search_result','search_cache_hit')]
  final=next(e['details'] for e in reversed(events) if e['kind']=='final_answer')
  first={}
  for index,event in enumerate(searches,1):
   for doc in event['details'].get('document_ids',[]):first.setdefault(doc,index)
  cited=set(final['cited_document_ids']);assert not cited-set(first)
  initial=next(e for e in events if e['kind'] in ('search_result','search_cache_hit','search_failure'))
  records[key]={'initial':initial,'searches':searches,'first':first,'cited':cited,'read':{e['details']['document_id'] for e in events if e['kind']=='document_read' and e['details']['result'].get('status')!='failed'}}
 nsearch=sum(len(r['searches']) for r in records.values())
 out={'runs':len(records),'successful_search_calls':nsearch,'thresholds':{},'followup_language':{},'own_citation_discovery':{},'by_language':{}}
 for threshold in [14,40]:
  ct=collections.Counter();extra=0;late_docs=0
  for r in records.values():
   if len(r['searches'])<=threshold:continue
   ct['continued']+=1;extra+=len(r['searches'])-threshold
   if not r['cited']:ct['no_final_citations']+=1
   elif any(r['first'][d]>threshold for d in r['cited']):
    ct['new_final_cited_source']+=1;late_docs+=sum(r['first'][d]>threshold for d in r['cited'])
   else:ct['all_final_cited_sources_already_found']+=1
  out['thresholds'][str(threshold)]={k:ct[k] for k in ['continued','new_final_cited_source','all_final_cited_sources_already_found','no_final_citations']}
  out['thresholds'][str(threshold)].update(extra_search_calls=extra,new_final_cited_documents=late_docs)
 for key,r in records.items():
  lang=key.split('-')[0];v=out['by_language'].setdefault(lang,{'runs':0,'followups':dict.fromkeys(['english','other','ambiguous'],0),'own_final_citation':dict.fromkeys(['initial_failure','no_citations','any_in_first_result','none_in_first_found_later'],0)})
  v['runs']+=1
  v.setdefault('exact_original_followups',0)
  for e in r['searches']:
   if e is not r['initial']:
    v['followups'][classify(e['details']['query'])]+=1
    v['exact_original_followups']+=e['details']['query']==r['initial']['details']['query']
  if r['initial']['kind']=='search_failure':category='initial_failure'
  elif not r['cited']:category='no_citations'
  elif any(r['first'][d]==1 for d in r['cited']):category='any_in_first_result'
  else:category='none_in_first_found_later'
  v['own_final_citation'][category]+=1
 for field,target in [('followups','followup_language'),('own_final_citation','own_citation_discovery')]:
  out[target]=dict(sum((collections.Counter(v[field]) for v in out['by_language'].values()),collections.Counter()))
 out['followup_language_nonenglish_inputs']=dict(sum((collections.Counter(v['followups']) for k,v in out['by_language'].items() if k!='en'),collections.Counter()))
 out['exact_original_followups']=sum(v['exact_original_followups'] for v in out['by_language'].values())
 if track=='global':
  matched=collections.Counter();bylang={}
  for key,r in records.items():
   lang,qid=key.split('-',1)
   if lang=='en':continue
   anchor=records['en-'+qid]['cited']
   if not anchor:matched['english_run_has_no_citations']+=1;continue
   if r['initial']['kind']=='search_failure':matched['initial_failure_excluded']+=1;continue
   firstdocs=set(r['initial']['details'].get('document_ids',[]))
   if anchor & firstdocs:cat='anchor_in_first_result'
   elif anchor & set(r['first']):cat='anchor_only_in_followups'
   else:cat='anchor_never_found'
   matched[cat]+=1;bylang.setdefault(lang,collections.Counter())[cat]+=1
   if cat=='anchor_only_in_followups':
    matched['followup_anchor_read']+=bool(anchor & r['read'])
    ranks=[r['first'][d] for d in anchor if d in r['first']]
    matched['followup_anchor_first_found_after_14']+=min(ranks)>14
    matched['followup_anchor_first_found_after_40']+=min(ranks)>40
    matched['followup_anchor_discovery_query_'+classify(r['searches'][min(ranks)-1]['details']['query'])]+=1
  out['matched_english_sources']={'counts':dict(matched),'by_language':{k:dict(v) for k,v in bylang.items()}}
  english=collections.Counter()
  for key,r in records.items():
   if key.startswith('en-') and r['cited']:
    english['runs_with_citations']+=1
    if r['initial']['kind']=='search_failure':english['initial_failure_excluded']+=1;continue
    english['returned_initial_result_sets']+=1
    initial_hit=bool(r['cited'] & set(r['initial']['details'].get('document_ids',[])))
    english['own_anchor_in_first_result']+=initial_hit
    english['own_anchor_only_in_followups']+=not initial_hit
  out['matched_english_sources']['english_reference']=dict(english)
 result['tracks'][track]=out
 print(track,'thresholds',out['thresholds'],'followups',out['followup_language'],'own citation discovery',out['own_citation_discovery'],flush=True)
 if track=='global':print('matched',out['matched_english_sources']['counts'],out['matched_english_sources']['english_reference'],flush=True)
 cachepath.write_text(json.dumps(cache,sort_keys=True)+'\n')
(ROOT/'paper/evidence/search-progress.json').write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
