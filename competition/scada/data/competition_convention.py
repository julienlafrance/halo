"""Applies the labelling convention of this submission to the operator's referential, independently of its pending decisions.

The label set is the normative catalogue (SCADA_NORMATIF, couples per technology). A tag whose label is outside it (drapeau
hors_normatif) takes a catalogue couple when its label is a name variant of that couple:
  - prefixes: "Control.", "Alarms." and "Internal" removed at the head of the measure, the result (same entity) in the catalogue;
  - suffixes and renamings, listed in SCADA_SUFFIX_VARIANTS (a private table: couple, equivalent couple, type), except the
    averages "...Avg", which may be measures of their own and stay outside the catalogue.
Every other label outside the catalogue keeps the expected answer "none" (Z). Converted tags get drapeau 'corrige'.
    SCADA_TRUTH=<truth.parquet> SCADA_NORMATIF=<normative.json> SCADA_SUFFIX_VARIANTS=<variants.parquet> \\
    SCADA_OUT=<folder> python competition_convention.py"""
import json, os, re
import polars as pl
k = lambda s: ''.join(c for c in (s or '').lower() if c.isalnum())
N = json.load(open(os.environ['SCADA_NORMATIF'])); NORM = {te: {k(c): c for c in cs} for te, cs in N.items()}
PREF = re.compile(r'^(Control\.|Alarms\.|Internal)')
def prefixe(c, te):
    m, e = c.split('||', 1); m0 = m
    while PREF.match(m): m = PREF.sub('', m, count=1)
    return NORM.get(te, {}).get(k(f'{m}||{e}')) if m != m0 else None
S = pl.read_parquet(os.environ['SCADA_SUFFIX_VARIANTS']).filter(pl.col('type') != 'suffixe Avg')
SUF = {(te, k(c)): eq for te, c, eq in S.select('techno', 'couple_v6', 'equivalent_normatif').iter_rows()}
v = pl.read_parquet(os.environ['SCADA_TRUTH'])
def eq(c, te, d):
    if d != 'hors_normatif' or c is None or '||' not in c: return None
    return prefixe(c, te) or SUF.get((te, k(c)))
v = v.with_columns(pl.struct('couple_v6', 'techno', 'drapeau').map_elements(lambda r: eq(r['couple_v6'], r['techno'], r['drapeau']), return_dtype=pl.String).alias('_eq'))
print('tags outside the catalogue:', v.filter(pl.col('drapeau') == 'hors_normatif').height, '| name variants -> catalogue couple:', v.filter(pl.col('_eq').is_not_null()).height)
v = v.with_columns(pl.when(pl.col('_eq').is_not_null()).then(pl.col('_eq')).otherwise(pl.col('couple_v6')).alias('couple_v6'),
                   pl.when(pl.col('_eq').is_not_null()).then(pl.lit('corrige')).otherwise(pl.col('drapeau')).alias('drapeau'),
                   pl.when(pl.col('_eq').is_not_null()).then(pl.lit('concours_variante')).otherwise(pl.col('regle_doctrine')).alias('regle_doctrine'),
                   (pl.col('version') + '+concours').alias('version')).drop('_eq')
v.write_parquet(f"{os.environ['SCADA_OUT']}/verite_concours.parquet")
print(v.group_by('drapeau').len())
