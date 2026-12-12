"""Second anonymisation pass over generated SCADA prompts: tag text that identifies a plant becomes a meaningless word.

The first pass (build_v2c.py) replaces plant codes. Site names, operator names and other plant-specific words stay in the
raw tag names (a site name in front of "PCC.Substation10..."). This pass rewrites the "Motif du tag" line and the example tags of every
prompt; the candidates, the answer and every other field are untouched.

A word piece (tag split on separators, then on CamelCase, letters and digits) names a site when it is alphabetic, has 3
letters or more, appears in the tag names of at most MAX_PLANTS plants of the whole population (case and a plural -s
ignored), covers at least MIN_SHARE of the tags of one of them (a site prefix, not a measurement word), and is neither a
catalogue word, nor a common word (Zipf frequency >= COMMON_ZIPF in English, French, Spanish, Italian, Dutch, German or
Portuguese), nor a concatenation of such words or of words seen in more than MAX_PLANTS plants ("cboxoutputcurrent"), nor
a technical abbreviation of KEEP. A word always written in capitals (a town name) is a name: the common-word exemption does not apply to
it, unless it is several known words glued together ("IRRADIANCEPV"). Words of the private list of the owner's names (SCADA_BLOCKLIST, a JSON list read at run time) and plant codes (any plant, not inside a lowercase
word) are always replaced, and so is a word found in the tags of ONE plant only (a fingerprint of that plant) unless it
reads as a common word or as a concatenation of known words, and any word of the plants' own names in the asset register (SCADA_ENTITES, read at run
time, never stored here) that is not a common word. The replacement is a consonant-only string of the same case pattern, derived from a keyed hash
of (plant, piece) with the secret salt, and checked to be no word of the population, of the catalogue, nor of any of the
seven languages.

    SCADA_PSEUDO_SALT=... SCADA_VERITE=<truth.parquet> SCADA_NORMATIF=<normative.json> SCADA_ENTITES=<entities.parquet> SCADA_BLOCKLIST=<names.json> \\
    python anonymize_sites.py <in.jsonl> <plant map: meta parquet (id, ferme) or familles_meta.json> <out.jsonl>
"""
import hashlib
import hmac
import json
import os
import re
import sys
from collections import defaultdict
from functools import lru_cache

import polars as pl
from wordfreq import zipf_frequency

MAX_PLANTS = 10
MIN_SHARE = 0.2
MIN_PLANT_TAGS = 30
COMMON_ZIPF = 3.5
LANGS = ('en', 'fr', 'es', 'it', 'nl', 'de', 'pt')
KEEP = {'apl', 'arr', 'cboxoutputcurrent', 'cur', 'dca', 'dinv', 'drv', 'ftp', 'itc', 'mea', 'mppt', 'ncu', 'opc', 'pcc', 'ptr',
        'pwr', 'sbs', 'strg', 'trk', 'urn', 'wpp', 'zinv'}
BLOCKLIST = set(json.load(open(os.environ['SCADA_BLOCKLIST'])))   # operator and group names: private, never stored here
CONSONANTS = 'bcdfghjklmnpqrstvwxz'
SHORT_WORDS = {'pv', 'ac', 'dc', 'mv', 'lv', 'hv', 'kw', 'id', 'in', 'on', 'up', 'ok', 'nb', 'no', 'of'}
PIECES = re.compile(r'[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+')

SALT = os.environ['SCADA_PSEUDO_SALT'].encode()
key = lambda s: re.sub(r's$', '', s.lower()) if len(s) > 3 else s.lower()
pseudonym = lambda f: f"{f.split('_')[0]}_X{int(hashlib.sha256((f + os.environ['SCADA_PSEUDO_SALT']).encode()).hexdigest(), 16) % 100000:05d}"

population = pl.read_parquet(os.environ['SCADA_VERITE'], columns=['farm', 'original_tag_name']).unique()
catalogue = json.load(open(os.environ['SCADA_NORMATIF']))
CATALOGUE_WORDS = {p.lower() for cs in catalogue.values() for c in cs for p in PIECES.findall(c.replace('||', ' ')) if p.isalpha()}
tags_of = defaultdict(int)
count = defaultdict(lambda: defaultdict(int))
lowercase_seen = set()
for farm, tag in population.iter_rows():
    tags_of[farm] += 1
    for p in set(PIECES.findall(tag)):
        if p.isalpha() and len(p) >= 3:
            count[key(p)][farm] += 1
            if not p.isupper(): lowercase_seen.add(key(p))
ALL_WORDS = set(count) | CATALOGUE_WORDS
_plant_names = pl.read_parquet(os.environ['SCADA_ENTITES'], columns=['type', 'name']).filter(pl.col('type').is_in(['SOLARFARM', 'WINDFARM']))
PLANT_NAME_WORDS = {w.lower() for n in _plant_names['name'].drop_nulls().to_list() for w in re.findall(r'[A-Za-z]{4,}', n)}
SHARED_WORDS = CATALOGUE_WORDS | {k for k, plants in count.items() if len(plants) > MAX_PLANTS}
CODES = {f.split('_', 1)[1].lower(): pseudonym(f).split('_', 1)[1] for f in population['farm'].unique().to_list() if len(f.split('_', 1)[1]) >= 4}
CODE_RX = re.compile('(?<![a-z])(?i:' + '|'.join(re.escape(c) for c in sorted(CODES, key=len, reverse=True)) + ')(?![a-z])')


@lru_cache(maxsize=None)
def zipf(w):
    return max(zipf_frequency(w, lang) for lang in LANGS)


def is_concatenation(w):
    ok = [True] + [False] * len(w)
    for i in range(2, len(w) + 1):
        ok[i] = any(ok[j] and (w[j:i] in SHARED_WORDS or (i - j >= 4 and zipf(w[j:i]) >= COMMON_ZIPF)) for j in range(max(0, i - 30), i - 2))
        ok[i] = ok[i] or (i >= 2 and ok[i - 2] and w[i - 2:i] in SHORT_WORDS)
    return ok[len(w)]


@lru_cache(maxsize=None)
def identifies_plant(piece):
    k = key(piece)
    if k in BLOCKLIST: return True
    if (k in PLANT_NAME_WORDS or piece.lower() in PLANT_NAME_WORDS) and k not in KEEP and k not in CATALOGUE_WORDS and zipf(k) < COMMON_ZIPF: return True
    plants = count.get(k, {})
    if not piece.isalpha() or len(piece) < 3 or not 1 <= len(plants) <= MAX_PLANTS or k in KEEP or k in CATALOGUE_WORDS: return False
    share = max((n / tags_of[f] for f, n in plants.items() if tags_of[f] >= MIN_PLANT_TAGS), default=0.0)
    compound = zipf(k) < COMMON_ZIPF and is_concatenation(k)   # several known words glued, e.g. IRRADIANCEPV
    if (share >= MIN_SHARE or len(plants) == 1) and len(k) >= 4 and k not in lowercase_seen and not compound: return True
    readable = zipf(k) >= COMMON_ZIPF or is_concatenation(k)
    if len(plants) == 1 and len(k) >= 4 and not readable: return True
    return share >= MIN_SHARE and not readable


def meaningless(farm, k, length):
    for n in range(1000):
        h = hmac.new(SALT, f'{farm}|{k}|{n}'.encode(), hashlib.sha256).digest()
        w = ''.join(CONSONANTS[b % len(CONSONANTS)] for b in h[:max(4, min(length, 8))])
        if w not in ALL_WORDS and zipf(w) == 0: return w
    raise RuntimeError(f'no meaningless word found for {k!r}')


def same_case(w, model):
    return w.upper() if model.isupper() else (w.capitalize() if model[:1].isupper() else w)


def anonymize(text, farm, cache):
    text = CODE_RX.sub(lambda m: CODES[m.group(0).lower()], text)
    def repl(m):
        p = m.group(0)
        if not identifies_plant(p): return p
        c = (farm, key(p))
        if c not in cache: cache[c] = meaningless(farm, key(p), len(p))
        return same_case(cache[c], p)
    return PIECES.sub(repl, text)


def rewrite_prompt(content, farm, cache):
    out, in_examples = [], False
    for line in content.split('\n'):
        if line.startswith('Motif du tag :'):
            head, value = line.split(':', 1); line = head + ':' + anonymize(value, farm, cache)
        elif line.startswith('Exemples :'):
            in_examples = True
        elif in_examples and line.startswith('- '):
            line = '- ' + anonymize(line[2:], farm, cache)
        elif in_examples and not line.strip():
            in_examples = False
        out.append(line)
    return '\n'.join(out)


if __name__ == '__main__':
    src, plant_map, dst = sys.argv[1:4]
    if plant_map.endswith('.parquet'):
        farm_of = dict(pl.read_parquet(plant_map, columns=['id', 'ferme']).iter_rows())
    else:
        farm_of = {i: v['ferme'] for i, v in json.load(open(plant_map)).items()}
    cache, changed, rows = {}, 0, 0
    with open(dst, 'w') as o:
        for line in open(src):
            e = json.loads(line); rows += 1
            for m in e['messages']:
                if m['role'] == 'user':
                    new = rewrite_prompt(m['content'], farm_of[e['id']], cache); changed += new != m['content']; m['content'] = new
            o.write(json.dumps(e, ensure_ascii=False) + '\n')
    print(f'{src}: {rows} prompts, {changed} rewritten, {len(cache)} (plant, word) pairs replaced')
