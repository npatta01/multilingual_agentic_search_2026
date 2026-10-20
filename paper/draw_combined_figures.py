"""Draw the combined draft's spaced Bengali walkthrough; preserve old assets."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

D = Path(__file__).resolve().parent
case = json.loads((D / 'evidence/indic-awards-comparison.json').read_text())['cases']['bn']
assert case['first_reference_found'] == 10
assert case['reference_read_after_searches'] == [10, 11, 12, 13, 15]
assert case['focused_reread_returned_matching_film_lineup']
languages = json.loads((D / 'evidence/combined-bengali-query-languages.json').read_text())
assert languages['search_count'] == case['searches']
assert languages['search_language_ranges'] == [
    {'first': 1, 'last': 1, 'language': 'Bengali'},
    {'first': 2, 'last': 15, 'language': 'English'},
]
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'pdf.fonttype': 42})
ink, blue, teal, gold = '#253746', '#245b83', '#247e78', '#a66520'
fig, ax = plt.subplots(figsize=(7.2, 2.8))
fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
ax.set(xlim=(0, 100), ylim=(0, 108))
ax.axis('off')
ax.add_patch(Rectangle((0, 80), 100, 28, facecolor='#eef4f8', edgecolor='none'))
ax.text(2, 101, 'INPUT QUESTION: BENGALI  ·  Indic submission', color=blue, weight='bold', fontsize=10)
ax.text(2, 94, 'Find the Oscar category and year from five films and director clues.', color=ink, fontsize=9)
ax.text(2, 85.5, 'SEARCH LANGUAGE   1: Bengali   ·   2–15: English', color=teal, fontsize=9, weight='bold')
for x, title in [(2, 'SEARCHES'), (17, 'ACTION'), (61, 'READ / REPORT')]:
    ax.text(x, 76.5, title, color='#566673', fontsize=7, weight='bold')
rows = [
    ('1–9', 'Search for a matching category', 'First report: no verified lineup.', gold),
    ('10', 'Find and read the ceremony page', 'Read returns Best Director entries.', gold),
    ('11', 'Reread the exact cinematography row', 'Read returns the required five films.', blue),
    ('12–15', 'Recheck category, winner, and year', 'Further reads before final output.', blue),
]
for y, (searches, action, outcome, color) in zip([69, 53, 37, 21], rows):
    ax.text(2, y, searches, color=color, weight='bold', va='center', fontsize=9)
    ax.text(17, y, action, color=ink, va='center', fontsize=8.7)
    ax.text(61, y, outcome, color=ink, va='center', fontsize=8.5)
    ax.plot([2, 98], [y-8, y-8], color='#dce2e6', linewidth=.6)
ax.add_patch(Rectangle((0, 0), 100, 12, facecolor='#edf5f0', edgecolor='none'))
ax.text(2, 6, 'FINAL OUTPUT   Best Cinematography, 2012', color=teal, weight='bold', va='center')
fig.savefig(D / 'figures/combined-indic-recorded-case.pdf', bbox_inches='tight', pad_inches=.04)
plt.close(fig)
