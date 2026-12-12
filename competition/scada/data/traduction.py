"""Word -> English words table, taken from the notes of the operator's vocabulary dictionaries (file SCADA_VOCAB): Spanish,
French, Portuguese, German, Italian and Dutch words, abbreviations, vendor codes and IEC 61850 nodes, whose note gives the English
meaning ("Giro | yaw / rotation"). Used to translate the words of a tag before the n-gram search in the catalogue.
    from traduction import traduire; traduire('A0[NUM].Giro.Posicion') -> the tag's words and their English translations"""
import json, re, unicodedata, collections

import os
V7 = os.environ.get('SCADA_VOCAB', '')
CATS = {'spanish', 'french', 'portuguese', 'german', 'italian', 'dutch', 'abbreviation', 'vendor_code', 'iec_61850', 'iec61850_canonical'}
VIDES = set('''a an the of and or for in on to at by with from as is are be also same spelling form variant variants used common commonly
generic primary container canonical class data type value values signal indicator boolean state status suffix prefix word noun verb plural
lowercase uppercase short char chars letter letters abbreviation abbrev typical typically often usually sometimes english french spanish
german portuguese italian dutch pt es fr de it nl ln sma abb schneider siemens huawei sungrow ingeteam fronius kaco gamesa vestas nordex
enercon general unit units iec code vendor tag tags scada measure measurement shared names name unaccented accented accent accents cross
language languages without with diacritic diacritics abreviation abbreviated anglophone universal context paired standard international words
term terms meaning means alternative synonym equivalent informal formal technical industry field logical node kurzel contraction truncated
truncation version spelled written field document documents documentation convention conventions naming loanword borrowed appears tres frequente dans pour avec sans'''.split())
sans_accent = lambda s: ''.join(c for c in unicodedata.normalize('NFKD', s) if not unicodedata.combining(c))


def mots(s):
    s = re.sub(r'\[NUM\]|X\d{5}', ' ', s)
    s = re.sub(r'([a-z])([A-Z])', r'\1 \2', re.sub(r'([A-Z]+)([A-Z][a-z])', r'\1 \2', s))
    return [w for w in re.split(r'[^a-z0-9]+', sans_accent(s).lower()) if len(w) >= 2 and not w.isdigit()]


def sens(cat, note):
    note = re.sub(r'\([^)]*\)', ' ', note or '')
    if cat == 'vendor_code' and '—' in note: note = note.split('—', 1)[1]
    elif cat in ('iec_61850', 'iec61850_canonical'): note = re.split(r'\bLN\b|—', note)[0]
    else: note = re.split(r'—|;|:', note)[0]
    return [w for w in re.split(r'[^a-z]+', sans_accent(note).lower()) if len(w) >= 3 and w not in VIDES]


def construire():
    d = json.load(open(V7)); t = collections.defaultdict(collections.Counter)
    for sec in ('measure_types', 'entity_types', 'fine_measures'):
        for v in d[sec].values():
            for w in v.get('vocabulary', []):
                if w.get('category') not in CATS: continue
                cle = sans_accent((w.get('word') or '').strip()).lower()
                if len(cle) < 2 or ' ' in cle: continue
                for e in sens(w['category'], w.get('note')):
                    if e != cle: t[cle][e] += 1
    return {k: [w for w, _ in c.most_common(4)] for k, c in t.items()}


TABLE = construire() if V7 else {}


def traduire(tag):
    out = []
    for w in mots(tag):
        out.append(w); out += TABLE.get(w, [])
    return out


if __name__ == '__main__':
    print(len(TABLE), 'words translated')
    for x in ('A0[NUM].Giro.Posicion', 'A0[NUM].Red.Tension', 'A0[NUM].Hidr.Temp', 'A0[NUM].Gen.CorrInvRedP1', 'A0[NUM].Prod.PotenciaProducible',
              'A0[NUM].Gro.Ctr.TempAmbKM52E', 'Temperature atmospherique_Instantane', 'GESF.PCS4[NUM]_INV.MMXU_IB', 'GESF.PCS4[NUM]_TS.G2CB_Loc'):
        print(x, '->', traduire(x))
