"""GPU step: ranks the catalogue for each family by multilingual embedding similarity (Qwen/Qwen3-Embedding-4B), from the
familles_a_embedder.jsonl and catalogue.json written by build_v2c.py (SCADA_ETAPE=familles). Writes the first 150 couples of each
(plant, pattern); build_v2c.py fuses them with its n-gram ranking (SCADA_EMB). Texts sent to a remote GPU are pseudonymised.
    python embed_families.py FOLDER [--modele Qwen/Qwen3-Embedding-4B]"""
import argparse, json, re
import torch, torch.nn.functional as F
from transformers import AutoTokenizer, AutoModel

a = argparse.ArgumentParser(); a.add_argument('dossier'); a.add_argument('--modele', default='Qwen/Qwen3-Embedding-4B')
a.add_argument('--lot', type=int, default=64); o = a.parse_args()
TACHE = ('Given a raw SCADA tag name from a solar or wind power plant, possibly abbreviated or in another language, '
         'retrieve the standard measure and equipment type it records')
tok = AutoTokenizer.from_pretrained(o.modele, padding_side='left')
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
m = AutoModel.from_pretrained(o.modele, dtype=torch.bfloat16 if DEV == 'cuda' else torch.float32).to(DEV).eval()


@torch.no_grad()
def emb(textes):
    out = []
    for i in range(0, len(textes), o.lot):
        x = tok(textes[i:i + o.lot], padding=True, truncation=True, max_length=256, return_tensors='pt').to(DEV)
        out.append(F.normalize(m(**x).last_hidden_state[:, -1].float(), dim=-1))
    return torch.cat(out)


doc = lambda c: re.sub(r'([a-z])([A-Z])', r'\1 \2', c.split('||')[0]) + ' (' + c.split('||')[1].replace('_', ' ').lower() + ')'
cat = json.load(open(f'{o.dossier}/catalogue.json'))
Ec = {te: emb([doc(c) for c in cat[te]]) for te in cat}
fam = [json.loads(l) for l in open(f'{o.dossier}/familles_a_embedder.jsonl')]
vus = set(); fam = [f for f in fam if (f['ferme'], f['motif']) not in vus and not vus.add((f['ferme'], f['motif']))]
with open(f'{o.dossier}/emb_classements.jsonl', 'w') as fo:
    for d in range(0, len(fam), 2048):
        lot = fam[d:d + 2048]
        Q = emb([f"Instruct: {TACHE}\nQuery:{f['texte']}" for f in lot])
        for f, q in zip(lot, Q):
            s = Ec[f['techno']] @ q
            fo.write(json.dumps({'ferme': f['ferme'], 'motif': f['motif'], 'emb': [cat[f['techno']][i] for i in torch.argsort(-s).tolist()[:150]]}, ensure_ascii=False) + '\n')
        print(d + len(lot), '/', len(fam), flush=True)
