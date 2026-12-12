"""Families, units, splits, candidates and prompts (free-text answer; build_v2d.py turns them into letters).

Reads the plant operator's internal code and tables, under SCADA_JEV_ROOT (never published). CPU only.
- Truth: SCADA_VERITE, one row per tag (farm, techno, original_tag_name, couple_v6, drapeau), already under the labelling
  convention (competition_convention.py); a tag flagged outside the catalogue has the answer AUCUNE (Z). SCADA_NORMATIF: the
  catalogue per technology. Pattern = normalize_tag_v5; truth = canon(measure||entity).
- Units: plants with near-identical naming (Jaccard >= 0.99 on patterns without the plant code) share a unit.
- Held out from training: the development plants (SCADA_DEV_PLANTS), two internal benches (SCADA_BANC13, SCADA_FERMES_AOUT),
  optional extra plants (SCADA_EXCLURE), a held-out test drawn by unit (SCADA_HELDOUT_TEST), and a sister-plant validation set.
- Training: one family per (unit, pattern without plant code, label), a second copy for wind patterns taken on another plant,
  and every family where the earlier tabular reader accepted a wrong label (hard examples, labelled with the truth).
- Prompt: technology, pattern, up to three example tags (plant codes pseudonymised with the secret SCADA_PSEUDO_SALT), K
  candidates (neighbours from training plants, then the catalogue ranked by character n-grams on the translated tag, fused with
  the embedding ranking of embed_families.py); the truth is removed from the candidates with p = 0.15 in training.
Two steps: SCADA_ETAPE=familles writes the families to embed and stops; the second run writes the prompts and their metadata."""
import os, sys, json, random, re, hashlib, math
JEV = os.environ['SCADA_JEV_ROOT']; os.chdir(JEV); sys.path.insert(0, JEV)   # the operator's internal code and tables
os.environ.setdefault('OMP_NUM_THREADS', '8')
import numpy as np, polars as pl
from sklearn.feature_extraction.text import TfidfVectorizer
from banc_mesure.population import charger_gold, canon, normalize_tag_v5
from contexte_parc import sans_code_ferme, Voisins

OUT = os.environ['SCADA_OUT']
os.makedirs(OUT, exist_ok=True)
GRAINE, P_RETRAIT, CIBLE_TRAIN = 20261202, 0.15, 60000
K = int(os.environ.get('SCADA_K', '40'))   # candidates per family (50 at most: 51 letters with Z)
k_ = lambda s: None if s is None else ''.join(ch for ch in s.lower() if ch.isalnum())
rng = random.Random(GRAINE)
gold = charger_gold(); COUPLES_GOLD = {canon(f'{m}||{e}') for e, ms in gold.items() for m in ms}
# A tag outside the catalogue (drapeau hors_normatif) has the answer AUCUNE: the reader must abstain; it feeds no neighbour store.
VERITE, NORMATIF = os.environ['SCADA_VERITE'], os.environ.get('SCADA_NORMATIF')
if NORMATIF:
    NORM = {te: [canon(c) for c in cs] for te, cs in json.load(open(NORMATIF)).items()}
    COUPLES_GOLD = {c for cs in NORM.values() for c in cs}

# --- population
live = (pl.read_parquet(VERITE).filter(pl.col('techno').is_in(['SOLAR', 'WIND']) & pl.col('original_tag_name').is_not_null() & pl.col('couple_v6').is_not_null()
                                      & (pl.col('original_tag_name').str.strip_chars().str.to_lowercase() != 'null'))
        .with_columns(pl.when(pl.col('drapeau') == 'hors_normatif').then(pl.lit('AUCUNE')).otherwise(pl.col('couple_v6')).alias('_couple')))
motifs = live.select('original_tag_name').unique().with_columns(pl.col('original_tag_name').map_elements(normalize_tag_v5, return_dtype=pl.String).alias('motif'))
pop = (live.join(motifs, on='original_tag_name')
       .with_columns(pl.col('_couple').map_elements(lambda c: c if c == 'AUCUNE' else canon(c), return_dtype=pl.String).alias('vrai'))
       .select(ferme='farm', techno='techno', tag='original_tag_name', motif='motif', vrai='vrai')
       .sort('ferme', 'tag', 'vrai').unique(subset=['ferme', 'tag'], keep='first', maintain_order=True)
       .with_columns(pl.col('vrai').is_in(list(COUPLES_GOLD)).alias('vrai_dans_gold')))
print('population :', pop.height, 'tags,', pop['ferme'].n_unique(), 'fermes', flush=True)

# --- units
U = dict(pl.read_parquet('data/unites_parc_union.parquet').iter_rows())
sig = {f: {sans_code_ferme(m, f) for m in g['motif'].to_list()} for (f,), g in pop.select('ferme', 'motif').unique().group_by('ferme')}
prochaine = max(U.values()) + 1; nouvelles = 0
for f in sorted(sig):
    if f in U: continue
    best, bu = 0.0, None
    for g_, u in U.items():
        if g_ in sig:
            s1, s2 = sig[f], sig[g_]; j = len(s1 & s2) / len(s1 | s2)
            if j > best: best, bu = j, u
    if best >= 0.99: U[f] = bu
    else: U[f] = prochaine; prochaine += 1
    nouvelles += 1
pop = pop.with_columns(pl.col('ferme').replace_strict(U, default=None).alias('unite'))
taille = dict(pop.select('ferme', 'unite').unique().group_by('unite').len().iter_rows())
print('plants added to the unit table:', nouvelles, '| units:', len(taille), flush=True)

# --- held-out plants
dev = set(json.load(open(os.environ['SCADA_DEV_PLANTS']))['fermes_dev'])
banc13 = set(pl.read_parquet(os.environ['SCADA_BANC13'])['ferme'].unique().to_list())   # internal bench of 13 plants
aout = set(json.load(open(os.environ['SCADA_FERMES_AOUT'])))   # internal bench of 6 plants: a private list
deja = dev | banc13 | aout
if os.environ.get('SCADA_EXCLURE'):   # more plants kept out of training and of the neighbour store (a private JSON list)
    deja |= set(json.load(open(os.environ['SCADA_EXCLURE'])))
u_deja = {U[f] for f in deja if f in U}
geante = max(taille, key=taille.get)
techno_u = dict(pop.select('unite', 'techno').sort('unite', 'techno').unique(subset=['unite'], keep='first', maintain_order=True).iter_rows())
scelle = json.load(open(os.environ['SCADA_HELDOUT_TEST']))
fermes_test = scelle['fermes_test']; test_u = set(scelle['unites_test'])
json.dump(scelle, open(f'{OUT}/test_frais_SCELLE.json', 'w'), ensure_ascii=False, indent=1)
# sister-plant validation: plants taken out of large units (>= 5 plants), their sisters left in training
r2 = random.Random(20261203); fermes_u = {}
for f in sig: fermes_u.setdefault(U[f], []).append(f)
grandes = sorted(u for u, fs in fermes_u.items() if len(fs) >= 5 and u not in u_deja and u not in test_u)
val = r2.sample(sorted(fermes_u[geante]), 15)
for u in r2.sample([u for u in grandes if u != geante], len(grandes) - 1):
    if len(val) >= 30: break
    val.append(r2.choice(sorted(fermes_u[u])))
fermes_val = sorted(val)
json.dump(dict(graine=20261203, regle='15 plants of the largest unit + 1 plant per other large unit (>= 5 plants), up to 30', fermes_val_soeurs=fermes_val),
          open(f'{OUT}/val_soeurs.json', 'w'), ensure_ascii=False, indent=1)
fermes_train = sorted(f for f in sig if f not in deja and U[f] not in test_u and f not in fermes_val)
json.dump(dict(fermes_train=fermes_train), open(f'{OUT}/fermes_train.json', 'w'), ensure_ascii=False, indent=1)
print('held-out test:', len(fermes_test), 'plants | sister validation:', len(fermes_val), 'plants of', len({U[f] for f in fermes_val}), 'units | train:', len(fermes_train), 'plants', flush=True)

# --- families
def familles(df):
    return (df.group_by('ferme', 'techno', 'unite', 'motif').agg(
        pl.col('vrai').mode().sort().first().alias('vrai'), pl.col('vrai_dans_gold').mean().alias('au_cat'),
        pl.col('tag').sort().head(3).alias('exemples'), pl.len().alias('tags')).sort('ferme', 'motif'))
F_tr = familles(pop.filter(pl.col('ferme').is_in(fermes_train)))
tab = pl.read_parquet('data/tabicl_x_jev_tags.parquet', columns=['farm', 'tag', 'acc_tab', 'juste_tab']).rename({'farm': 'ferme'})
dur = (pop.join(tab, on=['ferme', 'tag'], how='inner').filter(pl.col('acc_tab') & ~pl.col('juste_tab'))
       .select('ferme', 'motif').unique().with_columns(pl.lit(True).alias('erreur_tabicl')))
F_tr = F_tr.join(dur, on=['ferme', 'motif'], how='left').with_columns(pl.col('erreur_tabicl').fill_null(False)).sort('ferme', 'motif')
# one example per (unit, pattern without plant code, label); a family where the tabular reader erred comes first
F_tr = F_tr.with_columns(pl.struct('motif', 'ferme').map_elements(lambda s: sans_code_ferme(s['motif'], s['ferme']), return_dtype=pl.String).alias('forme'),
                         pl.Series('_hasard', [rng.random() for _ in range(F_tr.height)]))
F_tr = (F_tr.sort(['erreur_tabicl', '_hasard'], descending=[True, False])
        .with_columns(pl.int_range(pl.len()).over(['unite', 'forme', 'vrai']).alias('rang'))
        .filter((pl.col('rang') == 0) | ((pl.col('rang') == 1) & (pl.col('techno') == 'WIND')))   # second wind copy, from another plant
        .drop('_hasard').sort('ferme', 'motif'))
print('second wind copies:', F_tr.filter(pl.col('rang') == 1).height, flush=True)
print('training families:', F_tr.height, '| tabular-reader errors among them:', int(F_tr['erreur_tabicl'].sum()),
      '| share of the largest unit:', round(F_tr.filter(pl.col('unite') == geante).height / F_tr.height, 3), flush=True)
F_dev = familles(pop.filter(pl.col('ferme').is_in(list(dev))))
F_test = familles(pop.filter(pl.col('ferme').is_in(fermes_test)))
F_val = familles(pop.filter(pl.col('ferme').is_in(fermes_val)))
if os.environ.get('SCADA_ETAPE') == 'familles':   # step 1: the families to rank by embedding (embed_families.py), then stop
    _ent = {te: set(pop.filter((pl.col('techno') == te) & (pl.col('vrai') != 'AUCUNE'))['vrai'].str.split('||').list.last().unique().to_list()) for te in ('SOLAR', 'WIND')}
    json.dump(NORM if NORMATIF else {te: [canon(f'{m}||{e}') for e, ms in gold.items() if e in _ent[te] for m in ms] for te in _ent}, open(f'{OUT}/catalogue.json', 'w'))
    with open(f'{OUT}/familles_a_embedder.jsonl', 'w') as _f:
        for _F in (F_tr, F_dev, F_test, F_val):
            for _r in _F.iter_rows(named=True):
                _f.write(json.dumps({'ferme': _r['ferme'], 'motif': _r['motif'], 'techno': _r['techno'], 'texte': sans_code_ferme(_r['motif'], _r['ferme']) + ' | ' + ' ; '.join(_r['exemples'])}, ensure_ascii=False) + '\n')
    print('families to embed written', flush=True); sys.exit(0)

# --- neighbour store (training plants only)
st = (pop.filter(pl.col('ferme').is_in(fermes_train) & (pl.col('vrai') != 'AUCUNE')).group_by('ferme', 'techno', 'motif')
      .agg(pl.col('vrai').mode().sort().first().alias('couple'), pl.len().alias('tags'), (pl.col('vrai') == pl.col('vrai').mode().sort().first()).mean().alias('purete')))
st = st.with_columns(pl.struct('motif', 'ferme').map_elements(lambda s: sans_code_ferme(s['motif'], s['ferme']), return_dtype=pl.String).alias('_nu'))
st = (st.join(st.group_by('_nu', 'couple').agg(pl.col('ferme').n_unique().alias('fermes')), on=['_nu', 'couple']).drop('_nu')
      .select('motif', 'ferme', 'techno', 'couple', 'fermes', 'tags', 'purete').sort('ferme', 'motif', 'couple'))
st.write_parquet(f'{OUT}/magasin_train_v2.parquet'); V = Voisins(f'{OUT}/magasin_train_v2.parquet')
print('neighbour store:', st.height, 'rows,', st['ferme'].n_unique(), 'plants', flush=True)

# --- candidates, pseudonyms, prompt
ent_t = {te: set(pop.filter((pl.col('techno') == te) & (pl.col('vrai') != 'AUCUNE'))['vrai'].str.split('||').list.last().unique().to_list()) for te in ('SOLAR', 'WIND')}
cat = NORM if NORMATIF else {te: [canon(f'{m}||{e}') for e, ms in gold.items() if e in ent_t[te] for m in ms] for te in ('SOLAR', 'WIND')}
sc = lambda s: re.sub(r'([a-z])([A-Z])', r'\1 \2', s).replace('_', ' ').replace('.', ' ').replace('||', ' ')
vec = {te: TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5), sublinear_tf=True).fit([sc(c) for c in cat[te]]) for te in cat}
Xc = {te: vec[te].transform([sc(c) for c in cat[te]]) for te in cat}
GR_PSEUDO = int(os.environ['SCADA_PSEUDO_SALT'])          # SECRET salt of the pseudonyms: never in the repository
pseudonyme = lambda f: f"{f.split('_')[0]}_X{int(hashlib.sha256((f + str(GR_PSEUDO)).encode()).hexdigest(), 16) % 100000:05d}"
def anonymiser_ferme(txt, f):
    code = f.split('_', 1)[-1]; p = pseudonyme(f)
    txt = re.sub(re.escape(f), p, txt, flags=re.I)
    return re.sub(re.escape(code), p.split('_', 1)[-1], txt, flags=re.I) if len(code) >= 4 else txt
# A tag of one plant can carry the code of ANOTHER plant: every known code (full code, then its suffix of four characters or
# more, between non-letters) is replaced too, longest first.
_ALIAS = {}
for _g in sorted(pop['ferme'].unique().to_list(), key=lambda g: (-len(g), g)):
    _ALIAS.setdefault(_g.lower(), pseudonyme(_g))
for _g in sorted(pop['ferme'].unique().to_list(), key=lambda g: (-len(g), g)):
    _c = _g.split('_', 1)[-1]
    if len(_c) >= 4: _ALIAS.setdefault(_c.lower(), pseudonyme(_g).split('_', 1)[-1])
_RX_CODES = re.compile('(?<![A-Za-z])(' + '|'.join(re.escape(a) for a in sorted(_ALIAS, key=len, reverse=True)) + ')(?![A-Za-z])', re.I)
def anonymiser(txt, f):
    return _RX_CODES.sub(lambda m: _ALIAS[m.group(1).lower()], anonymiser_ferme(txt, f))
# Candidate options: the equipment types of the plant's asset inventory (SCADA_INVENTAIRE), the tag translated by the vocabulary
# notes before the n-gram ranking (SCADA_VOCAB), and a reciprocal-rank fusion with the embedding ranking (SCADA_EMB).
TYPES = {}
if os.environ.get('SCADA_INVENTAIRE'):
    for _r in json.load(open(os.environ['SCADA_INVENTAIRE'])): TYPES.setdefault(_r['farm_code'], set()).add(_r['entity_type'])
TRADUIRE = bool(os.environ.get('SCADA_VOCAB'))
if TRADUIRE:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from traduction import traduire
EMB = {}
if os.environ.get('SCADA_EMB'):
    for _l in open(os.environ['SCADA_EMB']):
        _d = json.loads(_l); EMB[(_d['ferme'], _d['motif'])] = _d['emb']
def fusion_rangs(a, b):
    ra = {c: i for i, c in enumerate(a)}; rb = {c: i for i, c in enumerate(b)}
    return sorted(set(a) | set(b), key=lambda c: (-(1 / (60 + ra.get(c, 999)) + 1 / (60 + rb.get(c, 999))), c))
def candidats(motif, ferme, te):
    types = TYPES.get(ferme)
    garde = (lambda c: c.split('||')[-1] in types) if types else (lambda c: True)
    vois, nv = [], {}
    for v in V.chercher_diversifie(motif, ferme, k=K, bassin=600):
        c = canon(v['couple'])
        if not garde(c): continue
        nv[c] = nv.get(c, 0) + 1
        if c not in vois: vois.append(c)
    q = sans_code_ferme(motif, ferme)
    s = (Xc[te] @ vec[te].transform([' '.join(traduire(q)) if TRADUIRE else sc(q)]).T).toarray().ravel()
    classe = [cat[te][i] for i in np.argsort(-s)[:300]]
    if (ferme, motif) in EMB: classe = fusion_rangs(classe, EMB[(ferme, motif)])
    catk = [c for c in classe if garde(c)][:K]
    return (vois + [c for c in catk if c not in vois])[:K], nv
SYS = ("Tu classes des tags SCADA de centrales solaires et éoliennes dans le catalogue des mesures. Réponds par UN couple "
       "mesure||entité recopié exactement depuis la liste des candidats, ou par AUCUNE si aucun candidat n'est le bon.")
def construire(F, nom, retrait):
    lignes, meta = [], []
    for i, r in enumerate(F.iter_rows(named=True)):
        cands, nv = candidats(r['motif'], r['ferme'], r['techno'])
        ok = any(k_(c) == k_(r['vrai']) for c in cands)
        if retrait and ok and rng.random() < P_RETRAIT:
            cands = [c for c in cands if k_(c) != k_(r['vrai'])]; ok = False
        ordre = cands[:]; rng.shuffle(ordre)
        liste = '\n'.join(f"- {c}" + (f"  (porté par {nv[c]} voisin(s) du parc)" if c in nv else '') for c in ordre)
        ex = '\n'.join(f"- {anonymiser(e, r['ferme'])}" for e in r['exemples'])
        user = (f"Technologie : {'solaire' if r['techno'] == 'SOLAR' else 'éolien'}\nMotif du tag : {anonymiser(r['motif'], r['ferme'])}\n"
                f"Exemples :\n{ex}\n\nCandidats :\n{liste}\n\nRéponse :")
        cible = next(c for c in cands if k_(c) == k_(r['vrai'])) if ok else 'AUCUNE'
        idf = f'{nom}-{i:06d}'
        lignes.append({'id': idf, 'messages': [{'role': 'system', 'content': SYS}, {'role': 'user', 'content': user}, {'role': 'assistant', 'content': cible}]})
        meta.append(dict(id=idf, ferme=r['ferme'], unite=r['unite'], techno=r['techno'], motif=r['motif'], vrai=r['vrai'], au_cat=r['au_cat'], tags=r['tags'],
                         cible=cible, vrai_dans_candidats=ok, erreur_tabicl=r.get('erreur_tabicl', False)))
        if (i + 1) % 5000 == 0: print(f'  {nom} {i + 1}/{F.height}', flush=True)
    with open(f'{OUT}/{nom}.jsonl', 'w') as f:
        for l in lignes: f.write(json.dumps(l, ensure_ascii=False) + '\n')
    m = pl.DataFrame(meta); m.write_parquet(f'{OUT}/meta_{nom}.parquet')
    print(nom, len(lignes), 'examples | answer AUCUNE:', round((m['cible'] == 'AUCUNE').mean(), 3), '| truth among candidates:', round(m['vrai_dans_candidats'].mean(), 3), flush=True)

construire(F_dev, 'dev', False); construire(F_val, 'val_soeurs', False); construire(F_test, 'test_frais_SCELLE', False); construire(F_tr, 'train', True)
