from pathlib import Path
import json,math
root=Path(__file__).resolve().parents[1]
data=json.loads((root/'results/evaluation.json').read_text())
rows=data['rows']
assert rows and all(math.isfinite(r[k]) for r in rows for k in ('before','after'))
assert len({r['question'] for r in rows})==len(rows)
before=sum(r['before'] for r in rows)/len(rows)
after=sum(r['after'] for r in rows)/len(rows)
assert abs(before-data['before'])<1e-12 and abs(after-data['after'])<1e-12
print(f"Evaluation questions: {len(rows)}")
print(f"Mean normalized Wasserstein distance: {before:.6f} -> {after:.6f}")
print(f"Improved: {sum(r['before']>r['after'] for r in rows)}; worsened: {sum(r['before']<r['after'] for r in rows)}")
for r in rows:print(f"{r['question']}: {r['before']:.4f} -> {r['after']:.4f}")
