"""Out-of-domain check of typed decisions: a sample of the test splits of dair-ai/decide-anything-mix15 written in the reader's
prompt format (options as letters, one letter as answer). 300 rows per source (seed 20261211), first question of each row, at most
50 options (banking77 and clinc150 left out); a soft gold takes its most likely option. Score it with eval_scada_jev.py."""
import json, random
from datasets import get_dataset_config_names, load_dataset
L = [c for c in 'ABCDEFGHIJKLMNOPQRSTUVWXY'] + [c for c in 'abcdefghijklmnopqrstuvwxyz']
SYS = ("You answer a typed question about a text. Each option carries a letter. "
       "Answer with ONE letter: the letter of the right option.")
def state_text(s):
    try: d = json.loads(s)
    except Exception: return str(s)[:3000]
    return '\n'.join(f'{k}: {v}' for k, v in d.items())[:3000] if isinstance(d, dict) else str(d)[:3000]
rows, rng = [], random.Random(20261211)
for c in get_dataset_config_names('dair-ai/decide-anything-mix15'):
    d = load_dataset('dair-ai/decide-anything-mix15', c, split='test'); idx = list(range(len(d))); rng.shuffle(idx); n = 0
    for i in idx:
        if n == 300: break
        r = d[i]; qs = json.loads(r['questions']); gold = json.loads(r['gold']); name = next(iter(qs)); q = qs[name]; g = gold.get(name)
        if q['type'] == 'noul':
            opts = ['yes', 'no']; v = (max(g, key=lambda k: g[k]) in ('1', 'true', 'True')) if isinstance(g, dict) else bool(g); truth = 'yes' if v else 'no'
        elif q['type'] == 'score':
            opts = list(q['criteria']); k = max(g, key=lambda x: g[x]) if isinstance(g, dict) else g; truth = opts[int(k)]
        else:
            crit = q['criteria']; opts = [f'{k}: {v}'[:120] if v else k for k, v in crit.items()]; keys = list(crit)
            k = max(g, key=lambda x: g[x]) if isinstance(g, dict) else g; truth = opts[keys.index(k)]
        if len(opts) > 50 or len(set(opts)) != len(opts): continue
        o = dict(zip(L, opts))
        user = f"Text:\n{state_text(r['state'])}\n\nQuestion: {q.get('instructions', name)}\n\nOptions:\n" + '\n'.join(f'- {k} : {v}' for k, v in o.items()) + '\n\nAnswer:'
        rows.append({'id': f'{c}-{i}', 'techno': c, 'messages': [{'role': 'system', 'content': SYS}, {'role': 'user', 'content': user}], 'options': o, 'tags': [{'vrai': truth}]}); n += 1
    print(c, n)
with open('mix15_test.jsonl', 'w') as f:
    for r in rows: f.write(json.dumps(r, ensure_ascii=False) + '\n')
print('total', len(rows))
