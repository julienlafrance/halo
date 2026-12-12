"""Eval rows from the free-text prompts of build_v2c.py: one row per family with id, techno, messages (system and user, the
same prompt as in training), target (couple or AUCUNE) and tags, one entry per tag of the family {vrai, au_catalogue, tabicl,
tabicl_accepte}. vrai is null for a tag outside the catalogue (the reader should abstain); tabicl and tabicl_accepte are the
earlier tabular reader's decisions, null when the plant has none. Reads the operator's internal code and tables (SCADA_JEV_ROOT)."""
import os, sys, json
JEV = os.environ['SCADA_JEV_ROOT']; os.chdir(JEV); sys.path.insert(0, JEV)   # the operator's internal code and tables
import polars as pl
from banc_mesure.population import normalize_tag_v5, canon, charger_gold

V2C = os.environ['SCADA_V2C']; OUT = os.environ['SCADA_OUT']
os.makedirs(OUT, exist_ok=True)
gold = charger_gold(); CG = {canon(f'{m}||{e}') for e, ms in gold.items() for m in ms}
tab = (pl.read_parquet('data/tabicl_x_jev_tags.parquet', columns=['farm', 'tag', 'acc_tab', 'couple_propose']).rename({'farm': 'ferme'})
       .with_columns(pl.col('couple_propose').map_elements(canon, return_dtype=pl.String).alias('tabicl')).drop('couple_propose'))
# Truth under the labelling convention (SCADA_VERITE); a tag outside the catalogue gets vrai = null, au_catalogue = false.
VERITE, NORMATIF = os.environ['SCADA_VERITE'], os.environ.get('SCADA_NORMATIF')
if NORMATIF: CG = {canon(c) for cs in json.load(open(NORMATIF)).values() for c in cs}
live = (pl.read_parquet(VERITE).filter(pl.col('techno').is_in(['SOLAR', 'WIND']) & pl.col('original_tag_name').is_not_null() & pl.col('couple_v6').is_not_null())
        .with_columns(pl.when(pl.col('drapeau') == 'hors_normatif').then(None).otherwise(pl.col('couple_v6')).alias('_couple')))

for jeu, nom in (('dev', 'eval_dev'), ('val_soeurs', 'eval_val'), ('test_frais_SCELLE', 'eval_test')):
    meta = pl.read_parquet(f'{V2C}/meta_{jeu}.parquet').select('id', 'ferme', 'motif', 'techno', 'cible')
    fermes = meta['ferme'].unique().to_list()
    pop = (live.filter(pl.col('farm').is_in(fermes))
           .with_columns(pl.col('original_tag_name').map_elements(normalize_tag_v5, return_dtype=pl.String).alias('motif'),
                         pl.col('_couple').map_elements(canon, return_dtype=pl.String).alias('vrai'))
           .select(ferme='farm', tag='original_tag_name', motif='motif', vrai='vrai').unique(subset=['ferme', 'tag'])
           .join(tab, on=['ferme', 'tag'], how='left')
           .with_columns(pl.col('vrai').is_in(list(CG)).alias('au_catalogue')))
    tags = (pop.join(meta.select('id', 'ferme', 'motif'), on=['ferme', 'motif'], how='inner')
            .group_by('id').agg(pl.struct(pl.col('vrai'), pl.col('au_catalogue'), pl.col('tabicl'), pl.col('acc_tab').alias('tabicl_accepte')).alias('tags')))
    msgs = {json.loads(l)['id']: json.loads(l)['messages'] for l in open(f'{V2C}/{jeu}.jsonl')}
    rows = meta.join(tags, on='id', how='left')
    n_tags = 0
    with open(f'{OUT}/{nom}.jsonl', 'w') as f:
        for r in rows.iter_rows(named=True):
            t = r['tags'] or []; n_tags += len(t)
            f.write(json.dumps({'id': r['id'].replace('test_frais_SCELLE', 'test'), 'techno': r['techno'], 'messages': msgs[r['id']][:2],
                                'cible': r['cible'], 'tags': t}, ensure_ascii=False) + '\n')
    print(nom, rows.height, 'families,', n_tags, 'tags | with a tabular-reader decision:', pop['acc_tab'].is_not_null().sum(), flush=True)
