"""Verify author-selected language maxima; publish counts, not raw queries/answers."""
import collections
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
paths = json.loads((ROOT / 'artifacts/private/paper-audit/selected_paths.json').read_text())['global']
result = {'scope': 'Selected Multilingual language maxima; unresolved means the exported answer does not identify the requested entity, not an organizer correctness label.', 'cases': {}}
for label, language, expected, prefix in [
    ('A', 'en', 100, 'Unable to determine the article title'),
    ('B', 'bn', 98, 'No verified name could be identified'),
]:
    candidates = []
    for case_id, path in paths.items():
        if not case_id.startswith(language + '-'):
            continue
        trace = json.loads(Path(path).read_text())
        counts = collections.Counter(e['kind'] for e in trace['events'])
        candidates.append((counts['search_result'] + counts['search_cache_hit'], case_id, trace, counts))
    maximum = max(x[0] for x in candidates)
    chosen = [x for x in candidates if x[0] == maximum]
    assert maximum == expected and len(chosen) == 1
    _, case_id, trace, counts = chosen[0]
    final = next(e['details'] for e in reversed(trace['events']) if e['kind'] == 'final_answer')
    export = ROOT / 'submissions/mast-2026/agentic-global-r1/submission-files' / f'{language}.jsonl'
    row = next(json.loads(line) for line in export.read_text().splitlines()
               if str(json.loads(line)['query_id']) in [case_id, case_id.split('-')[1]])
    answer = row['result'][-1]['output'].rsplit('Exact Answer:', 1)[-1].strip()
    assert answer == final['exact_answer'].strip() and answer.startswith(prefix)
    result['cases'][label] = {
        'language': language, 'search_calls': maximum,
        'backend_searches': counts['search_result'], 'cache_hits': counts['search_cache_hit'],
        'reads': counts['document_read'], 'reports': counts['researcher_report'],
        'search_failures': counts['search_failure'], 'outcome': 'unresolved',
        'export_matches_trace': True,
    }
(ROOT / 'paper/evidence/effort-outliers.json').write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(result, indent=2))
