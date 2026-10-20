"""Check the combined review draft against the preserved aggregate evidence.

No queries, documents, raw traces, provider calls, or external writes are used.
Run after compiling combined.tex. The original two-note verifier is separate.
"""
from pathlib import Path
import json
import re
import subprocess

PAPER = Path(__file__).resolve().parent
ROOT = PAPER.parent
load = lambda path: json.loads(path.read_text())
source = (PAPER / 'combined.tex').read_text()
abstract = (PAPER / 'combined-abstract.tex').read_text()
pdf = PAPER / 'combined.pdf'
text = subprocess.check_output(['pdftotext', str(pdf), '-'], text=True)
flat = re.sub(r'\s+', ' ', text)
info = subprocess.check_output(['pdfinfo', str(pdf)], text=True)
pages = int(re.search(r'Pages:\s+(\d+)', info)[1])
assert 6 <= pages <= 10, pages
log = (PAPER / 'combined.log').read_text()
assert not any(s in log for s in ['undefined', 'Fatal error', 'Rerun to get'])
assert r'\documentclass[]{ceurart}' in source
title = source.split('title{', 1)[1].split('}', 1)[0]
assert not any(s in title for s in ['MAST', 'Team NP', 'Multilingual Track', 'Indic Track'])
assert source.index('Nidhin Pattaniyil') < source.index('Rakesh Malviya')
assert 'Independent researchers' in source
assert len(re.findall(r'Figure\s+\d+:', text)) == 9
for section in ['Systems and experimental setup', 'Results across all submitted runs',
                'One question, different search and reading paths']:
    assert section in flat

# Reconcile all five rows, including slots, against official records.
scores = load(PAPER / 'evidence/official-leaderboard-2026-10-10.json')
result_table = source.split(r'\label{tab:results}', 1)[1].split(r'\end{table}', 1)[0]
previous = ''
seen = []
for line in result_table.splitlines():
    if 'Multilingual: 750 questions' in line:
        previous = 'Multilingual Track'
    elif 'Indic: 450 questions' in line:
        previous = 'Indic Track'
    match = re.match(r'(One-shot .*?|Research agents) & (\d) & ([\d.]+) & ([\d.]+) & ([\d.]+)', line)
    if not match:
        continue
    label, slot, em, recall, searches = match.groups()
    row = next(r for r in scores['tracks'][previous]['values'][1:]
               if len(r) > 2 and r[1] == 'NP' and r[2] == slot)
    assert (em, recall, searches) == tuple(row[8:11]), (previous, slot)
    expected_rows = 750 if previous == 'Multilingual Track' else 450
    assert int(row[11]) == expected_rows
    if slot == '1':
        assert 'base' in label
    elif previous == 'Indic Track' and slot == '2':
        assert 'Indic embedding' in label
    else:
        assert label == 'Research agents'
    seen.append((previous, slot))
assert len(seen) == len(set(seen)) == 5
print('All five official submissions, slots, scores, and coverage verified.')

comparison = load(ROOT / 'reports/experiments/mast-indic-embedding-luna-v1/retrieval-comparison.json')
for metric in ['evidence', 'gold']:
    value = comparison['metrics'][metric]['recall_at_100']
    for key in ['qwen', 'indic', 'delta']:
        assert f'{100 * value[key]:.2f}' in source
    for bound in value['clustered_95pct_interval']:
        assert f'{100 * bound:+.2f}' in source
assert 'The model name for Indic submission 2 differs between records' in source
assert r'\texttt{qwen-indic-v1}' in source and r'\texttt{Qwen3-Embedding-8B}' in source
assert 'We have not resolved this discrepancy' in source
print('Paired embedding values and model-label qualification verified.')

progress = load(PAPER / 'evidence/search-progress.json')
for key, label in [('global', 'Multilingual'), ('indic', 'Indic')]:
    own = progress['tracks'][key]['own_citation_discovery']
    early, later = own['any_in_first_result'], own['none_in_first_found_later']
    assert f'{label} & {early + later} & {early} & {later}' in source
    effort = load(PAPER / 'evidence' / ('matched-language-effort.json' if key == 'global' else 'indic-language-effort.json'))
    assert effort['pooled_searches']['median'] == 14
    for cutoff, values in progress['tracks'][key]['thresholds'].items():
        assert sum(values[x] for x in ['new_final_cited_source', 'all_final_cited_sources_already_found', 'no_final_citations']) == values['continued']
print('Source-discovery denominators and later-search categories reconciled.')

# Search-effort evidence covers 50 runs per language; only Multilingual is plotted.
assert 'Search effort by language' in flat
for filename, figure, expected_languages, shown in [
    ('matched-language-effort.json', 'language-effort.pdf', 15, True),
    ('indic-language-effort.json', 'language-effort-indic.pdf', 9, False),
]:
    effort = load(PAPER / 'evidence' / filename)
    assert len(effort['languages']) == expected_languages
    assert (f'{{{figure}}}' in source) == shown
    for language in effort['languages'].values():
        metric = language['metrics']['searches']
        counts = sorted(int(k) for k, n in metric['frequencies'].items() for _ in range(n))
        assert len(counts) == 50
        assert counts[44] == metric['p90'] and counts[-1] == metric['max']
print('Language-effort evidence verified for 15/9 languages; only Multilingual plot retained.')


multilingual = load(PAPER / 'evidence/awards-language-comparison.json')['cases']
indic = load(PAPER / 'evidence/indic-awards-comparison.json')['cases']
for alias, name in [('en', 'English'), ('sw', 'Swahili'), ('cy', 'Welsh'), ('hi', 'Hindi')]:
    c = multilingual[alias]
    assert f'{name} & {c["first_reference_found"]} & {c["searches"]}' in source
    assert c['export_matches'] and c['reference_read']
for alias, name in [('bn', 'Bengali'), ('hi', 'Hindi'), ('kn', 'Kannada')]:
    c = indic[alias]
    assert f'{name} & {c["first_reference_found"]} & {c["searches"]}' in source
    assert c['export_matches'] and not c['reused_multilingual_trajectory']
assert indic['bn']['focused_reread_returned_matching_film_lineup']
languages = load(PAPER / 'evidence/combined-bengali-query-languages.json')
assert languages['search_count'] == indic['bn']['searches'] == 15
assert languages['search_language_ranges'] == [
    {'first': 1, 'last': 1, 'language': 'Bengali'},
    {'first': 2, 'last': 15, 'language': 'English'},
]
figure_text = subprocess.check_output(['pdftotext', str(PAPER / 'figures/combined-indic-recorded-case.pdf'), '-'], text=True)
assert 'SEARCH LANGUAGE' in figure_text and 'Bengali' in figure_text and 'English' in figure_text

assert indic['hi']['first_read_mixed_categories_without_heading']
assert 'different executions' in source and 'Unable to determine' in source
assert 'configuration error' in source and 'Runs beyond 20 were unplanned' in source
assert 'scores do not show how much additional' in abstract
assert 'OpenAI Codex' in source
assert 'Gemini and Claude Opus reviewed earlier drafts' not in source
assert r'\input{working-note-body}' not in source
print(f'Selected cases, nine figures, caveats, author metadata, and {pages}-page PDF verified.')
