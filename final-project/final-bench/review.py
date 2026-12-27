import csv
from pathlib import Path
from collections import Counter
accepted = set()
for line in Path('manual-accepted.txt').read_text(encoding='utf-8-sig').splitlines():
    if not line.strip():
        continue
    model, ids = line.split(':',1)
    accepted.update((model, item) for item in ids.split())
with open('details.csv', encoding='utf-8-sig', newline='') as f:
    details = list(csv.DictReader(f))
assert accepted <= {(r['model'],r['id']) for r in details if r['status']=='review'}
for row in details:
    row['review_result'] = 'accepted_equivalent' if (row['model'],row['id']) in accepted else row['status']
with open('details-reviewed.csv', 'w', encoding='utf-8-sig', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(details[0]))
    w.writeheader()
    w.writerows(details)
with open('summary.csv', encoding='utf-8-sig', newline='') as f:
    summary = list(csv.DictReader(f))
for row in summary:
    subset = [r for r in details if r['model']==row['model'] and (row['kind']==r['kind'] or row['kind']=='ALL8' or (row['kind']=='ALL7' and r['kind']!='object'))]
    assert len(subset)==int(row['n'])
    extra = sum(r['review_result']=='accepted_equivalent' for r in subset)
    row['review_accepted'] = extra
    row['reviewed_accuracy_pct'] = round((int(row['correct'])+extra)*100/int(row['n']),2)
with open('summary-reviewed.csv', 'w', encoding='utf-8-sig', newline='') as f:
    w = csv.DictWriter(f,fieldnames=list(summary[0]))
    w.writeheader()
    w.writerows(summary)
