"""Draw Indic-only figures from sanitized selected-submission evidence."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

D = Path(__file__).resolve().parent
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'pdf.fonttype': 42})
INK, BLUE, TEAL, GOLD = '#253746', '#245b83', '#247e78', '#a66520'
progress = json.loads((D/'evidence/search-progress.json').read_text())['tracks']['indic']
cases = json.loads((D/'evidence/indic-awards-comparison.json').read_text())['cases']
assert cases['bn']['first_reference_found'] == 10
assert cases['bn']['reference_read_after_searches'] == [10, 11, 12, 13, 15]
assert cases['bn']['focused_reread_returned_matching_film_lineup']

def save(fig, name):
    fig.savefig(D/'figures'/f'{name}.pdf', bbox_inches='tight', pad_inches=.04)
    fig.savefig(D/'figures'/f'{name}.png', dpi=180, bbox_inches='tight', pad_inches=.04)
    plt.close(fig)

fig, ax = plt.subplots(figsize=(7.2, 2.6))
fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
ax.set(xlim=(0, 100), ylim=(0, 100)); ax.axis('off')
ax.add_patch(Rectangle((0, 80), 100, 20, facecolor='#eef4f8', edgecolor='none'))
ax.text(2, 93, 'BENGALI QUESTION  ·  Indic submission', color=BLUE, weight='bold', fontsize=10)
ax.text(2, 85, 'Find the Oscar category and year from five films and director clues.', color=INK, fontsize=9)
for x, title in [(2, 'SEARCHES DONE'), (15, 'ACTION'), (61, 'READ / REPORT')]:
    ax.text(x, 76.5, title, color='#566673', fontsize=7, weight='bold')
rows = [
    ('1–9', 'Search for a matching category', 'First report: no verified lineup.', GOLD),
    ('10', 'Find and read the ceremony page', 'Read returns Best Director entries.', GOLD),
    ('11', 'Reread the exact cinematography row', 'Read returns the required five films.', BLUE),
    ('12–15', 'Recheck category, winner, and year', 'Further reads before final output.', BLUE),
]
for y, (search, action, outcome, color) in zip([69, 53, 37, 21], rows):
    ax.text(2, y, search, color=color, weight='bold', va='center', fontsize=9)
    ax.text(15, y, action, color=INK, va='center', fontsize=8.7)
    ax.text(61, y, outcome, color=INK, va='center', fontsize=8.5)
    ax.plot([2, 98], [y-8, y-8], color='#dce2e6', linewidth=.6)
ax.add_patch(Rectangle((0, 0), 100, 12, facecolor='#edf5f0', edgecolor='none'))
ax.text(2, 6, 'FINAL OUTPUT   Best Cinematography, 2012', color=TEAL, weight='bold', va='center')
save(fig, 'indic-recorded-case')

effort = json.loads((D/'evidence/indic-language-effort.json').read_text())
rows = list(effort['languages'].items())
fig, ax = plt.subplots(figsize=(7.2, 2.65))
fig.subplots_adjust(left=.13, right=.94, top=.9, bottom=.2)
for y, (lang, info) in enumerate(rows):
    counts = progress['by_language'][lang]['own_final_citation']
    initial, later = counts['any_in_first_result'], counts['none_in_first_found_later']
    ax.barh(y, initial, color=BLUE, height=.65)
    ax.barh(y, later, left=initial, color=TEAL, height=.65)
    ax.text(initial+later+.5, y, str(initial+later), va='center', color=INK, fontsize=8)
ax.set_yticks(range(len(rows)), [v['name'] for _,v in rows])
ax.invert_yaxis(); ax.set_xlim(0, 51)
ax.set_xlabel('Runs with a returned first result and final citations', fontsize=8)
ax.tick_params(length=0, labelsize=8)
ax.spines[['top', 'right', 'left']].set_visible(False)
ax.legend(['Found in first search', 'First found in follow-ups'], loc='lower left',
          bbox_to_anchor=(0, 1.01), ncol=2, frameon=False, fontsize=8)
save(fig, 'indic-source-discovery')

fig, ax = plt.subplots(figsize=(7.2, 1.65))
fig.subplots_adjust(left=.15, right=.99, top=.94, bottom=.34)
colors = [TEAL, '#bbc6cf', '#dcc6a8']
keys = ['new_final_cited_source', 'all_final_cited_sources_already_found', 'no_final_citations']
for y, threshold in enumerate(['14', '40']):
    counts = progress['thresholds'][threshold]; n = counts['continued']; left = 0
    for key, color in zip(keys, colors):
        width = 100*counts[key]/n
        ax.barh(y, width, left=left, height=.65, color=color, edgecolor='white')
        ax.text(left+width/2, y, f'{counts[key]} ({width:.0f}%)', ha='center', va='center',
                color='white' if color==TEAL else INK, fontsize=8)
        left += width
ax.set_yticks([0, 1], ['After 14\n219 runs', 'After 40\n67 runs'])
ax.invert_yaxis(); ax.set_xlim(0, 100); ax.set_xticks([])
ax.tick_params(length=0, labelsize=8); ax.spines[:].set_visible(False)
handles = [Rectangle((0, 0), 1, 1, color=c) for c in colors]
ax.legend(handles, ['New source later cited', 'All cited sources already found', 'No citations'],
          loc='upper center', bbox_to_anchor=(.5, -.06), ncol=3, frameon=False, fontsize=8)
save(fig, 'indic-late-evidence')
