"""The two eval files of the submission, from the prompts of build_fresh_plants.py for the plants no training split holds.

eval_fresh_all.jsonl keeps every family. eval_fresh_unseen_patterns.jsonl, the headline, keeps the families whose pattern, lower
case with digits replaced by '#', appears in no training prompt. The test runs on the patterns BEFORE anonymize_sites.py, so a
plant-specific pseudonym cannot make a training pattern look new; the rows written are the anonymized ones. No prompt is
identical to a training prompt (asserted). Each tag keeps only its truth (vrai, null outside the catalogue).
    python build_fresh_eval.py <train before site anonymization> <train after> <out folder> <name>=<prompts before>,<prompts after> ..."""
import json, re, sys
def motif(e):
    for l in e['messages'][1]['content'].split('\n'):
        if l.startswith('Motif du tag :'): return l.split(':', 1)[1].strip()
nm = lambda s: re.sub(r'\d+', '#', s.lower())
train_src, train_anon, out = sys.argv[1:4]
seen = {nm(motif(json.loads(l))) for l in open(train_src)}
train_prompts = {json.loads(l)['messages'][1]['content'] for l in open(train_anon)}
all_rows, unseen = [], []
for arg in sys.argv[4:]:
    name, files = arg.split('=', 1); src, anon = files.split(',')
    before = {json.loads(l)['id']: json.loads(l) for l in open(src)}
    for l in open(anon):
        e = json.loads(l)
        assert e['options'] == before[e['id']]['options'] and e['messages'][1]['content'] not in train_prompts
        new = nm(motif(before[e['id']])) not in seen
        e = dict(e); e['id'] = f"{name}-{e['id'].split('-', 1)[1]}"; e['tags'] = [{'vrai': t['vrai']} for t in e['tags']]
        all_rows.append(e)
        if new: unseen.append(e)
for fname, rows in (('eval_fresh_all.jsonl', all_rows), ('eval_fresh_unseen_patterns.jsonl', unseen)):
    with open(f'{out}/{fname}', 'w') as f:
        for e in rows: f.write(json.dumps(e, ensure_ascii=False) + '\n')
    print(fname, len(rows), 'families,', sum(len(e['tags']) for e in rows), 'tags')
