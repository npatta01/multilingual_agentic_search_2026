"""When were final cited sources first retrieved? No intermediate-answer scoring."""
import collections
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
paths=json.loads((ROOT/'artifacts/private/paper-audit/selected_paths.json').read_text())['global']
effort=json.loads((ROOT/'paper/evidence/matched-language-effort.json').read_text())
threshold=int(effort['pooled_searches']['median'])
counts=collections.Counter()
for path in paths.values():
    events=json.loads(Path(path).read_text())['events']
    searches=[e for e in events if e['kind'] in ('search_result','search_cache_hit')]
    if len(searches)<=threshold:
        continue
    counts['above_median']+=1
    final=next(e['details'] for e in reversed(events) if e['kind']=='final_answer')
    cited=set(final['cited_document_ids'])
    first={}
    for index,event in enumerate(searches,1):
        for doc in event['details'].get('document_ids',[]):
            first.setdefault(doc,index)
    assert not cited-set(first), 'Final citation not located in successful search results'
    if not cited:
        counts['no_citations']+=1
    elif any(first[doc]>threshold for doc in cited):
        counts['late_cited_source']+=1
    else:
        counts['all_cited_sources_early']+=1
result={'scope':'750 selected Multilingual runs; only runs above pooled median included. Final citation appearance is not relevance, answer correctness, or a counterfactual early-stop evaluation.', 'threshold_searches':threshold,'counts':dict(counts)}
(ROOT/'paper/evidence/late-cited-evidence.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
