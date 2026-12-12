"""Prompts for plants that no training split holds, built exactly like the training prompts of build_v2c.py and build_v2d.py.

Truth: SCADA_VERITE under the labelling convention (vrai = null outside the catalogue); catalogue and neighbour store: the output
folder of build_v2c.py (SCADA_V2C); plants: SCADA_FERMES, a comma-separated list. Families by normalize_tag_v5, 50 candidates
(neighbours from the store, then the catalogue ranked by n-grams on the translated tag fused with the embedding ranking), kept to
the equipment types of the plant's asset inventory; plant codes pseudonymised with the secret salt; letters A-Y a-z, Z = AUCUNE.
    step 1: python build_fresh_plants.py familles  -> familles_a_embedder.jsonl (then embed_families.py on this folder)
    step 1b: python build_fresh_plants.py anonyme  -> the same with pseudonymised plant and pattern, to embed on a remote GPU
    step 2: python build_fresh_plants.py invites   -> familles.jsonl (eval format) and familles_meta.json"""
import os, sys, json, random, re, string, hashlib
import numpy as np, polars as pl
from sklearn.feature_extraction.text import TfidfVectorizer
JEV = os.environ['SCADA_JEV_ROOT']; sys.path.insert(0, JEV); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.chdir(JEV)
from banc_mesure.population import charger_gold, canon, normalize_tag_v5
from contexte_parc import sans_code_ferme, Voisins
from traduction import traduire

ETAPE = sys.argv[1]; ICI = os.environ['SCADA_ICI']; V2C = os.environ['SCADA_V2C']; K = 50
FERMES_B1 = os.environ['SCADA_FERMES'].split(',')
if os.environ.get('SCADA_FERMES_TRAIN'):   # fail loud: an eval plant must be outside the training split
    _overlap = set(FERMES_B1) & set(json.load(open(os.environ['SCADA_FERMES_TRAIN']))['fermes_train'])
    assert not _overlap, f'eval plants in the training split: {sorted(_overlap)}'
run = (pl.scan_parquet(os.environ['SCADA_VERITE']).filter(pl.col('farm').is_in(FERMES_B1))
       .select(pl.col('farm').alias('ferme'), pl.col('original_tag_name').alias('tag'), 'couple_v6', 'drapeau').unique(subset=['ferme', 'tag']).collect())
vrai = {(f, t): (None if d == 'hors_normatif' else canon(c)) for f, t, c, d in run.select('ferme', 'tag', 'couple_v6', 'drapeau').iter_rows()}
gold = run
fam = {}
for f, t in run.select('ferme', 'tag').iter_rows():
    te = 'SOLAR' if f.startswith('SOF') else 'WIND'
    fam.setdefault((f, te, normalize_tag_v5(t)), []).append(t)
print(len(run), 'tags,', len(fam), 'families,', gold.height, 'labelled tags', flush=True)

SEL = int(os.environ['SCADA_PSEUDO_SALT'])
pseudo = lambda f: f"{f.split('_')[0]}_X{int(hashlib.sha256((f + str(SEL)).encode()).hexdigest(), 16) % 100000:05d}"
fermes = sorted(set(pl.read_parquet(os.environ['SCADA_ALL_PLANTS'], columns=['farm'])['farm'].unique().to_list()) | {f for f, _, _ in fam})   # every plant code to pseudonymise
ALIAS = {}
for g in sorted(fermes, key=lambda g: (-len(g), g)): ALIAS.setdefault(g.lower(), pseudo(g))
for g in sorted(fermes, key=lambda g: (-len(g), g)):
    c = g.split('_', 1)[-1]
    if len(c) >= 4: ALIAS.setdefault(c.lower(), pseudo(g).split('_', 1)[-1])
RX = re.compile('(?<![A-Za-z])(' + '|'.join(re.escape(a) for a in sorted(ALIAS, key=len, reverse=True)) + ')(?![A-Za-z])', re.I)
def anonymiser(t, f):
    code = f.split('_', 1)[-1]; p = pseudo(f)
    t = re.sub(re.escape(f), p, t, flags=re.I)
    if len(code) >= 4: t = re.sub(re.escape(code), p.split('_', 1)[-1], t, flags=re.I)
    return RX.sub(lambda m: ALIAS[m.group(1).lower()], t)
if ETAPE == 'familles':
    json.dump(json.load(open(f'{V2C}/catalogue.json')), open(f'{ICI}/catalogue.json', 'w'))
    with open(f'{ICI}/familles_a_embedder.jsonl', 'w') as o:
        for (f, te, m), ts in sorted(fam.items()):
            o.write(json.dumps({'ferme': f, 'motif': m, 'techno': te, 'texte': anonymiser(sans_code_ferme(m, f) + ' | ' + ' ; '.join(sorted(ts)[:3]), f)}, ensure_ascii=False) + '\n')
    sys.exit(0)
if ETAPE == 'anonyme':   # for a remote GPU: plant and pattern pseudonymised, the mapping stays local
    corr = {}
    with open(f'{ICI}/familles_a_embedder_anonyme.jsonl', 'w') as o:
        for d in map(json.loads, open(f'{ICI}/familles_a_embedder.jsonl')):
            pf, pm = pseudo(d['ferme']), anonymiser(d['motif'], d['ferme'])
            corr[f'{pf}\t{pm}'] = [d['ferme'], d['motif']]
            o.write(json.dumps({'ferme': pf, 'motif': pm, 'techno': d['techno'], 'texte': d['texte']}, ensure_ascii=False) + '\n')
    json.dump(corr, open(f'{ICI}/correspondance_envoi.json', 'w'), ensure_ascii=False)
    sys.exit(0)

# --- step 2: prompts
cat = json.load(open(f'{V2C}/catalogue.json'))
sc = lambda s: re.sub(r'([a-z])([A-Z])', r'\1 \2', s).replace('_', ' ').replace('.', ' ').replace('||', ' ')
vec = {te: TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5), sublinear_tf=True).fit([sc(c) for c in cat[te]]) for te in cat}
Xc = {te: vec[te].transform([sc(c) for c in cat[te]]) for te in cat}
V = Voisins(f'{V2C}/magasin_train_v2.parquet')
TYPES = {}
for r in json.load(open(os.environ['SCADA_INVENTAIRE_FICHIER'])): TYPES.setdefault(r['farm_code'], set()).add(r['entity_type'])
EMB = {(d['ferme'], d['motif']): d['emb'] for d in map(json.loads, open(f'{ICI}/emb_classements.jsonl'))}
if os.path.exists(f'{ICI}/correspondance_envoi.json'):   # rankings computed on the pseudonymised version
    CORR = json.load(open(f'{ICI}/correspondance_envoi.json'))
    EMB = {tuple(CORR[f'{f}\t{m}']): v for (f, m), v in EMB.items() if f'{f}\t{m}' in CORR} or EMB
def fusion(a, b):
    ra = {c: i for i, c in enumerate(a)}; rb = {c: i for i, c in enumerate(b)}
    return sorted(set(a) | set(b), key=lambda c: (-(1 / (60 + ra.get(c, 999)) + 1 / (60 + rb.get(c, 999))), c))
def candidats(m, f, te):
    types = TYPES.get(f); garde = (lambda c: c.split('||')[-1] in types) if types else (lambda c: True)
    vois, nv = [], {}
    for v in V.chercher_diversifie(m, f, k=K, bassin=600):
        c = canon(v['couple'])
        if not garde(c): continue
        nv[c] = nv.get(c, 0) + 1
        if c not in vois: vois.append(c)
    s = (Xc[te] @ vec[te].transform([' '.join(traduire(sans_code_ferme(m, f)))]).T).toarray().ravel()
    classe = fusion([cat[te][i] for i in np.argsort(-s)[:300]], EMB.get((f, m), []))
    return (vois + [c for c in classe if garde(c) and c not in vois])[:K], nv

CODES = [c for c in string.ascii_uppercase + string.ascii_lowercase if c != 'Z']
SYS = ("Tu classes des tags SCADA de centrales solaires et éoliennes dans le catalogue des mesures. Chaque candidat porte une lettre. "
       "Réponds par UNE seule lettre : celle du bon candidat, ou Z si aucun candidat n'est le bon.")
CG = {c for te in cat for c in cat[te]}
rng = random.Random(20261204); meta = {}
with open(f'{ICI}/familles.jsonl', 'w') as o:
    for i, ((f, te, m), ts) in enumerate(sorted(fam.items())):
        cands, nv = candidats(m, f, te)
        ordre = cands[:]; rng.shuffle(ordre); codes = rng.sample(CODES, len(ordre))
        options = dict(zip(codes, ordre)); options['Z'] = 'AUCUNE'
        liste = '\n'.join(f"- {c} : {x}" + (f"  (porté par {nv[x]} voisin(s) du parc)" if x in nv else '') for c, x in zip(codes, ordre))
        liste += '\n- Z : AUCUNE (aucun candidat ne convient)'
        ex = '\n'.join(f'- {anonymiser(t, f)}' for t in sorted(ts)[:3])
        user = (f"Technologie : {'solaire' if te == 'SOLAR' else 'éolien'}\nMotif du tag : {anonymiser(m, f)}\nExemples :\n{ex}\n\n"
                f"Candidats :\n{liste}\n\nRéponse (une lettre) :")
        idf = f'b1v6-{i:05d}'; meta[idf] = {'ferme': f, 'tags': ts}
        o.write(json.dumps({'id': idf, 'techno': te, 'messages': [{'role': 'system', 'content': SYS}, {'role': 'user', 'content': user}],
                            'options': options, 'cible': None,
                            'tags': [{'vrai': vrai.get((f, t)), 'au_catalogue': vrai.get((f, t)) in CG, 'tabicl': None, 'tabicl_accepte': None} for t in ts]},
                           ensure_ascii=False) + '\n')
json.dump(meta, open(f'{ICI}/familles_meta.json', 'w'), ensure_ascii=False)
print('prompts written:', len(meta))
