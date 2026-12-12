"""Turns the free-text prompts of build_v2c.py into the letter format the model is trained and evaluated on.

Same families, candidates and splits; each candidate gets a one-token letter drawn at random among A-Y and a-z, AUCUNE always
gets Z, and the target is the letter. At inference the logits at the answer position, restricted to the option letters, give
the choice, a probability per option and a confidence in one forward pass. Writes the training splits (column messages) and
the eval files (with options) under SCADA_OUT, from SCADA_V2C and SCADA_EVAL."""
import json, random, re, string

import os
V2C = os.environ['SCADA_V2C']; OUT = os.environ['SCADA_OUT']
EV = os.environ['SCADA_EVAL']; os.makedirs(OUT, exist_ok=True)
CODES = [c for c in string.ascii_uppercase + string.ascii_lowercase if c != 'Z']   # 51 letters; Z = AUCUNE
SYS = ("Tu classes des tags SCADA de centrales solaires et éoliennes dans le catalogue des mesures. Chaque candidat porte une lettre. "
       "Réponds par UNE seule lettre : celle du bon candidat, ou Z si aucun candidat n'est le bon.")
RX = re.compile(r'^- (.*?\|\|\S+)(  \(porté par .*)?$')
rng = random.Random(20261202)

def convertir(messages):
    """Free-text messages (system, user, [assistant]) -> (letter-format messages, options {letter: couple})."""
    u = messages[1]['content']; avant, apres = u.split('Candidats :\n', 1); liste, fin = apres.split('\n\nRéponse :', 1)
    lignes = liste.split('\n'); codes = rng.sample(CODES, len(lignes)); options, nouv = {}, []
    for c, l in zip(codes, lignes):
        m = RX.match(l); options[c] = m.group(1); nouv.append(f'- {c} : {m.group(1)}{m.group(2) or ""}')
    options['Z'] = 'AUCUNE'; nouv.append('- Z : AUCUNE (aucun candidat ne convient)')
    user = avant + 'Candidats :\n' + '\n'.join(nouv) + '\n\nRéponse (une lettre) :' + fin
    msgs = [{'role': 'system', 'content': SYS}, {'role': 'user', 'content': user}]
    if len(messages) > 2:
        cible = messages[2]['content']
        code = 'Z' if cible == 'AUCUNE' else next(c for c, v in options.items() if v == cible)
        msgs.append({'role': 'assistant', 'content': code})
    return msgs, options

for jeu in ('train', 'dev', 'val_soeurs', 'test_frais_SCELLE'):
    n = 0
    with open(f'{OUT}/{jeu}.jsonl', 'w') as f:
        for l in open(f'{V2C}/{jeu}.jsonl'):
            e = json.loads(l); msgs, opts = convertir(e['messages'])
            f.write(json.dumps({'id': e['id'], 'messages': msgs}, ensure_ascii=False) + '\n'); n += 1
    print(jeu, n, flush=True)
for nom in ('eval_dev', 'eval_val', 'eval_test'):
    if not os.path.exists(f'{EV}/{nom}.jsonl'): continue
    n = 0
    with open(f'{OUT}/{nom}.jsonl', 'w') as f:
        for l in open(f'{EV}/{nom}.jsonl'):
            e = json.loads(l); msgs, opts = convertir(e['messages'])
            e['messages'] = msgs; e['options'] = opts
            e['cible'] = 'Z' if e['cible'] == 'AUCUNE' else next(c for c, v in opts.items() if v == e['cible'])
            f.write(json.dumps(e, ensure_ascii=False) + '\n'); n += 1
    print(nom, n, flush=True)
