"""Check published numbers against the saved leaderboard and frozen manifests.

Reads no query text, source documents, provider responses, or answer content.
"""
from pathlib import Path
from collections import Counter
import json
import re
import subprocess
ROOT = Path(__file__).resolve().parent.parent
PAPER = ROOT / 'paper'
load = lambda path: json.loads(path.read_text())
scores = load(PAPER / 'evidence/official-leaderboard-2026-10-10.json')
metrics = load(ROOT / 'reports/experiments/mast-agentic-deep-research-full-v1/metrics.json')
body = (PAPER / 'working-note-body.tex').read_text()
for name, tab, key, expected_slot in [('multilingual','Multilingual Track','global','2'),('indic','Indic Track','indic','3')]:
    rows = scores['tracks'][tab]['values'][1:21]
    assert len(rows) == 20
    team = [r for r in rows if r[1] == 'NP']
    agent = next(r for r in team if r[2] == expected_slot)
    baseline = next(r for r in team if r[2] == '1')
    table = (PAPER / f'results-{name}.tex').read_text()
    for row in team:
        for value in row[8:11]:
            assert value in table, (name, row[2], value)
    wrapper = (PAPER / f'{name}.tex').read_text()
    for macro, value in [('TrackEM',agent[8]),('TrackRecall',agent[9]),('TrackRank',agent[0]),('TrackGain',f'{float(agent[8])-float(baseline[8]):.2f}')]:
        assert f'\\newcommand{{\\{macro}}}{{{value}}}' in wrapper
    assert round(metrics[key]['searches']['mean'],2) == float(agent[10])
    assert metrics[key]['selected_rows'] == int(agent[11])
    info = subprocess.check_output(['pdfinfo',str(PAPER / f'{name}.pdf')], text=True)
    pages = int(re.search(r'Pages:\s+(\d+)',info)[1]); assert 6 <= pages <= 10
    log = (PAPER / f'{name}.log').read_text()
    assert 'undefined' not in log and 'Fatal error' not in log
    print(f'{name}: scores, deltas, mean searches, coverage and {pages}-page PDF verified')
global_rows = load(ROOT / 'submissions/mast-2026/agentic-global-r1/manifest.json')['selected']
indic_rows = load(ROOT / 'submissions/mast-2026/agentic-indic-r2/manifest.json')['cases']
counts = [Counter(r['case_id'].split('-')[0] for r in global_rows if r['support_status']=='supported'),Counter(k.split('-')[0] for k,v in indic_rows.items() if v['support_status']=='supported')]
assert sum(counts[0].values()) == 675 and sum(counts[1].values()) == 407
assert len({r['case_id'] for r in global_rows} & set(indic_rows)) == 150
assert metrics['deduplicated_selected']['unique_trajectories'] == 1104
assert metrics['deduplicated_selected']['duplicate_track_selections'] == 96
assert 'extra research is what moves' not in body
assert 'bounds the union' not in body
print('Internal status counts and recorded cross-track reuse verified; no correctness inferred from status.')
# Detailed trace inspection and paired Indic retrieval comparison.
audit = load(PAPER / 'evidence/trace-audit-2026-10-10.json')
for name in ['global','indic']:
    v=audit['selected_first_search'][name]
    assert v['rows']==v['matches_original']
    assert v['overrode_agent_request'] <= v['rows']
cases=audit['illustrative_cases']
for lang in ['english','welsh','swahili']:
    v=cases['address_'+lang]
    line=f'{lang.capitalize()} & {v["searches"]} & {v["reads"]} & {v["reports"]}'
    assert line in body
    assert v['export_matches_trace']
assert cases['address_welsh']['english_citation_ever_retrieved'] and not cases['address_welsh']['english_citation_ever_read']
assert not cases['address_swahili']['english_citation_ever_retrieved']
comp=load(ROOT/'reports/experiments/mast-indic-embedding-luna-v1/retrieval-comparison.json')
indic_text=(PAPER/'indic-embedding-evaluation.tex').read_text()
for metric in ['evidence','gold']:
    v=comp['metrics'][metric]['recall_at_100']
    assert f'{100*v["qwen"]:.2f}' in indic_text
    assert f'{100*v["indic"]:.2f}' in indic_text
    assert f'{100*v["delta"]:.2f}' in indic_text
    for end in v['clustered_95pct_interval']:
        assert f'{100*end:+.2f}' in indic_text
assert body.count('\\begin{figure}')==8
for name in ['indic', 'multilingual']:
    text=subprocess.check_output(['pdftotext',str(PAPER/f'{name}.pdf'),'-'],text=True)
    assert len(re.findall(r'Figure\s+\d+:',text))==8
indic_pdf=subprocess.check_output(['pdftotext',str(PAPER/'indic.pdf'),'-'],text=True)
assert 'Welsh' not in indic_pdf and 'Swahili' not in indic_pdf
assert 'An American businessman' not in indic_pdf
assert indic_pdf.index('Embedding comparison')<indic_pdf.index('Additional Indic trace analyses')
assert 'Bengali trajectory from the Indic submission' in re.sub(r'\s+', ' ', indic_pdf)
indic_awards=load(PAPER/'evidence/indic-awards-comparison.json')['cases']
assert len(indic_awards)==9
for language,found,total in [('bn',10,15),('hi',21,51),('kn',33,66)]:
    v=indic_awards[language]
    assert (v['first_reference_found'],v['searches'])==(found,total)
    assert v['output_names_cinematography_2012'] and v['export_matches']
    assert not v['reused_multilingual_trajectory']
    assert v['reference_read_after_searches']
assert indic_awards['bn']['focused_reread_returned_matching_film_lineup']
assert indic_awards['hi']['first_read_mixed_categories_without_heading']
print('First-query audit, paired Indic retrieval, track-specific examples and eight figures per PDF verified.')

walk = audit['awards_walkthrough']
assert (walk['searches'],walk['reads'],walk['reports']) == (20,22,3)
assert walk['report_after_search'] == [11,15,20]
assert walk['report_partial'] == [True,True,False]
assert walk['first_final_citation_retrieved_at_search'] == 17
assert walk['export_matches_trace']
print('Recorded 20-search walkthrough: report boundaries, turning point, counts and export verified.')

effort=load(PAPER/'evidence/matched-language-effort.json')
assert effort['n_questions']==50
import statistics
for language in effort['languages'].values():
    for metric in language['metrics'].values():
        xs=[int(x) for x,n in metric['frequencies'].items() for _ in range(n)]
        assert len(xs)==50 and statistics.median(xs)==metric['median']
assert r'\TrackEffortFigure' in body
assert effort['languages']['cy']['metrics']['searches']['more_than_english']==25
assert effort['languages']['sw']['metrics']['searches']['more_than_english']==26
assert len(effort['languages'])==15
assert effort['first_search_failure_categories']=={'ADMISSION_FULL':3}
indic_effort=load(PAPER/'evidence/indic-language-effort.json')
assert len(indic_effort['languages'])==9 and indic_effort['first_search_failure_categories']=={'ADMISSION_FULL':19}
for track_data in [effort,indic_effort]:
    pooled=[]
    for language in track_data['languages'].values():
        for key,metric in language['metrics'].items():
            xs=sorted(int(x) for x,n in metric['frequencies'].items() for _ in range(n))
            assert len(xs)==50 and statistics.median(xs)==metric['median']
            assert xs[44]==metric['p90'] and max(xs)==metric['max']
            if key=='searches':pooled.extend(xs)
    aggregate=track_data['pooled_searches']
    assert statistics.median(pooled)==aggregate['median']
    assert sorted(pooled)[int(.9*len(pooled))-1]==aggregate['p90']
    assert max(pooled)==aggregate['max']
    assert sum(x>=50 for x in pooled)==aggregate['at_least_50']
assert 'ADMISSION' not in body and 'Shared questions and repeated attempts' not in body
assert 'Historical compaction diagnostic' not in body
print('All-language distributions, pooled tails and first-request capacity failures verified.')

for track_data,expected_mean in [(effort,20.70),(indic_effort,19.86)]:
    total=sum(int(x)*n for v in track_data['languages'].values() for x,n in v['metrics']['searches']['frequencies'].items())
    assert round(total/track_data['pooled_searches']['n'],2)==expected_mean
print('Chart means reconcile with official search-turn totals, including cached responses.')

failure_summary=load(PAPER/'evidence/first-search-failures.json')
assert failure_summary=={'affected_submission_rows':22,'distinct_runs':19,'reused_rows':3}
assert 'capacity errors' not in body
print('First-search failure counts distinguish submitted rows from distinct runs.')

# Author-highlighted maxima are trace-checked unresolved outputs, not score labels.
outliers=load(PAPER/'evidence/effort-outliers.json')['cases']
for label,lang,searches,reads in [('A','en',100,6),('B','bn',98,29)]:
    case=outliers[label]
    assert case['language']==lang and case['search_calls']==searches
    assert case['reads']==reads and case['reports']==10
    assert case['backend_searches']+case['cache_hits']==searches
    assert case['cache_hits']==1 and case['search_failures']==0
    assert case['outcome']=='unresolved' and case['export_matches_trace']
    assert effort['languages'][lang]['metrics']['searches']['max']==searches
multi_text=(PAPER/'multilingual.tex').read_text()
assert 'English, 100 searches' in multi_text and 'Bengali, 98 searches' in multi_text
print('Highlighted English/Bengali maxima, read counts and unresolved exports verified.')

late=load(PAPER/'evidence/late-cited-evidence.json')
assert late['threshold_searches']==effort['pooled_searches']['median']==14
assert late['counts']=={'above_median':366,'all_cited_sources_early':214,'late_cited_source':73,'no_citations':79}
assert sum(late['counts'][key] for key in ['all_cited_sources_early','late_cited_source','no_citations'])==366
assert sum(n for v in effort['languages'].values() for x,n in v['metrics']['searches']['frequencies'].items() if int(x)>14)==366
assert round(100*73/366)==20
# Exact category counts are displayed in the chart, rather than repeated in prose.
yield_chart=subprocess.check_output(['pdftotext',str(PAPER/'figures/late-evidence.pdf'),'-'],text=True)
for value in ['73','214','79','13','58','43','7,755','2,207']:
    assert value in yield_chart
assert 'one in five' in body and 'one in nine' in body
assert 'stopped at search 14' in body
assert 'OpenCode' not in body
assert all(tool in body for tool in ['OpenAI Codex', 'Gemini', 'Claude Opus'])
assert body.index('\\paragraph{Search limit.}')<body.index('\\section{A running example')
assert '1,050 pooled' not in body
print('Post-median cited-evidence counts, search-limit placement and AI disclosure verified.')

for track,mean,maximum in [('multilingual','20.70',100),('indic','19.86',87)]:
    wrapper=(PAPER/f'{track}.tex').read_text()
    assert f'\\newcommand{{\\TrackMeanSearch}}{{{mean}}}' in wrapper
    assert f'\\newcommand{{\\TrackMaxSearch}}{{{maximum}}}' in wrapper
    title=re.search(r'\\title\{([^}]+)\}',wrapper)[1]
    assert all(word not in title for word in ['Team NP','MAST','Multilingual Track','Indic Track'])
for removed in ['No task-specific training was used','The run took about','Matching a source location does not prove','This first search belongs','\\paragraph{Reproducibility.}']:
    assert removed not in body
print('Descriptive titles, search macros and requested removals verified.')

# New Section 4: budgets, matched recovery, and uncertainty-aware language labels.
progress=load(PAPER/'evidence/search-progress.json')
assert progress['input_identity']['selected_trace_rows']==1200
for track,eff in [('global',effort),('indic',indic_effort)]:
    p=progress['tracks'][track]
    assert p['runs']==eff['pooled_searches']['n']
    frequencies=Counter()
    for v in eff['languages'].values():
        frequencies.update({int(x):n for x,n in v['metrics']['searches']['frequencies'].items()})
    assert p['successful_search_calls']==sum(x*n for x,n in frequencies.items())
    for key,t in p['thresholds'].items():
        threshold=int(key)
        assert t['continued']==sum(n for x,n in frequencies.items() if x>threshold)
        assert t['extra_search_calls']==sum((x-threshold)*n for x,n in frequencies.items() if x>threshold)
        assert t['continued']==sum(t[k] for k in ['new_final_cited_source','all_final_cited_sources_already_found','no_final_citations'])
        assert t['new_final_cited_source']<=t['new_final_cited_documents']
    assert sum(p['own_citation_discovery'].values())==p['runs']
    assert sum(p['followup_language'].values())==p['successful_search_calls']-p['runs']+p['own_citation_discovery']['initial_failure']
    for lang,v in p['by_language'].items():
        assert sum(v['own_final_citation'].values())==v['runs']==50
        assert v['exact_original_followups']<=sum(v['followups'].values())
        assert all(n>=0 for n in v['followups'].values())
match=progress['tracks']['global']['matched_english_sources']
c=match['counts']
assert (c['anchor_in_first_result'],c['anchor_only_in_followups'],c['anchor_never_found'])==(168,476,12)
assert c['english_run_has_no_citations']+c['initial_failure_excluded']+168+476+12==700
assert c['followup_anchor_discovery_query_english']+c['followup_anchor_discovery_query_other']+c['followup_anchor_discovery_query_ambiguous']==476
assert c['followup_anchor_read']==467
assert c['followup_anchor_first_found_after_40']<=c['followup_anchor_first_found_after_14']==40
for key in ['anchor_in_first_result','anchor_only_in_followups','anchor_never_found']:
    assert sum(v.get(key,0) for v in match['by_language'].values())==c[key]
assert progress['language_method']['version']=='2.2.0'
assert progress['tracks']['global']['thresholds']['40']['new_final_cited_source']==13
assert progress['tracks']['indic']['thresholds']['40']['new_final_cited_source']==9
assert 'per-language breakdown' not in body
assert 'not a controlled comparison of agentic' not in body
assert 'Researchers commonly switched to English' in body
print('Threshold-14/40 search volumes, source recovery, and query-language aggregates verified.')

baseline=load(ROOT/'reports/experiments/mast-luna-reader-baseline-v1/metrics.json')
assert baseline['case_count']==1050 and baseline['invariants']['all_cases_have_50_passages']
assert baseline['reader_outcome_counts']['invalid_output_raw_fallback']==181
assert progress['tracks']['global']['successful_search_calls']==15522

manifest=(ROOT/'reports/experiments/mast-luna-reader-baseline-v1/manifest.yaml').read_text()
raw_inputs=int(re.search(r'raw_answer_input_cases: (\d+)',manifest)[1])
assert raw_inputs==295 and raw_inputs-baseline['reader_outcome_counts']['invalid_output_raw_fallback']==114
assert len(progress['language_method']['candidates'])==18
assert match['english_reference']['own_anchor_in_first_result']==27
assert match['english_reference']['returned_initial_result_sets']==47

for track,late_count,denominator in [('global',463,662),('indic',328,383)]:
    own=progress['tracks'][track]['own_citation_discovery']
    assert own['none_in_first_found_later']==late_count
    assert own['none_in_first_found_later']+own['any_in_first_result']==denominator

# Source-derived constraints added during the full prose/claim audit.
assert c['anchor_only_in_followups']-c['followup_anchor_first_found_after_14']==436
assert c['anchor_only_in_followups']-c['followup_anchor_first_found_after_40']==471
assert round(100*9447/13865,1)==68.1 and round(100*4159/13865,1)==30.0
assert round(100*371/476,1)==77.9
assert abs(progress['tracks']['global']['thresholds']['14']['extra_search_calls']/15522-.5)<.001
runner=(ROOT/'src/mast_retrieval/deep_research/runner.py').read_text()
assert 'research_brief=brief' in runner and 'findings=findings' in runner
assert 'packet.model_dump_json()' in runner
assert "brief and researcher findings" in re.sub(r"\s+", " ", body) and 'answer from brief only' not in (PAPER/'draw_figures.py').read_text()
assert round(metrics['global']['model_calls']['mean'],2)==93.48
assert round(metrics['indic']['model_calls']['mean'],2)==91.19
print('Early recovery, rounded summaries, model-call means and finalizer inputs verified.')

awards=load(PAPER/'evidence/awards-language-comparison.json')
assert awards['configured_global_search_ceilings']=={'120':1200}
for language,first,total in [('en',17,20),('sw',5,14),('cy',54,55),('hi',27,79)]:
    case=awards['cases'][language]
    assert (case['first_reference_found'],case['searches'])==(first,total)
    assert case['reference_read'] and case['export_matches']
    assert case['reference_cited']==(language!='hi')
assert awards['cases']['hi']['reference_first_read_after_search']==51
assert awards['cases']['hi']['reference_read_focus_visual_effects']
assert awards['cases']['cy']['reference_first_read_after_search']==54
assert 'configuration error' in body
assert body.index('\\appendix')<body.index('\\label{fig:late-evidence}')
assert body.index('\\appendix')<body.index('\\label{fig:language-effort}')
assert body.index('\\label{tab:awards-languages}')<body.index('\\appendix')
print('Running-example language comparison, submitted ceiling and appendix placement verified.')

model_audit=load(PAPER/'evidence/model-call-audit-2026-10-14.json')
assert model_audit['questions']==metrics['global']['selected_rows']==750
assert model_audit['model_end_events']==model_audit['unique_completed_run_ids_summed_per_trace']==metrics['global']['model_calls']['total']==70107
assert model_audit['model_end_events']/model_audit['questions']==93.476
assert round(model_audit['completed_calls_per_question'],2)==model_audit['rounded_mean']==93.48
assert 'Execution and audit details' not in body and 'Pinned identities' not in body
print('Completed-call total and removed appendix/table verified.')
