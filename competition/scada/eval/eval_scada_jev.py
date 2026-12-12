"""Scores a model on SCADA tag families in the JEV letter format: the one eval command of the submission.

One forward pass per family: the logits at the answer position, restricted to the option letters (the candidates and Z,
"none of them"), give the choice, a probability per option and a confidence (the largest probability). The choice holds
for every tag of the family. Couples are compared without case or punctuation. Runs on the public Halo image with
torch, transformers and peft; needs no token. The forward pass is deterministic, so --seed changes nothing.

Headline metric, `accuracy`: the share of all tags read correctly, where a tag whose truth is in the normative catalogue
is correct when the model picks that couple, and a tag whose truth is outside it (truth null) is correct when the model
answers Z. Also reported per technology: accuracy on catalogue tags only, and coverage and error at fixed confidence
thresholds (answer kept when it is not Z and its confidence reaches the threshold; an answer on a tag outside the
catalogue is an error).

    python competition/scada/eval/eval_scada_jev.py --data hf://datasets/<repo>/eval.jsonl --model <model> --seed 1 \\
        --out /tmp/scada_eval.json

--model is a full model (Qwen/Qwen3.5-4B, the base model) or a PEFT adapter, whose base model is read from its config.
"""
import argparse
import json
import random
import time

import torch
from huggingface_hub import hf_hub_download
from peft import PeftConfig, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

THRESHOLDS = (0.5, 0.9, 0.99)


def resolve_data(path):
    if not path.startswith('hf://datasets/'):
        return path
    owner, name, filename = path[len('hf://datasets/'):].split('/', 2)
    return hf_hub_download(repo_id=f'{owner}/{name}', filename=filename, repo_type='dataset')


def resolve_model(model):
    """(base, adapter) for --model: an adapter loads on the base model its config names; a full model loads alone."""
    try:
        return PeftConfig.from_pretrained(model).base_model_name_or_path, model
    except ValueError:
        return model, None


def norm(s):
    return ''.join(c for c in (s or '').lower() if c.isalnum())


def read(families, base, adapter, batch):
    tok = AutoTokenizer.from_pretrained(base)
    tok.padding_side = 'left'
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16).cuda()
    if adapter:
        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    letter_id = {}
    answers = {}
    for start in range(0, len(families), batch):
        rows = families[start:start + batch]
        prompts = [tok.apply_chat_template(r['messages'][:2], tokenize=False, add_generation_prompt=True, enable_thinking=False) for r in rows]
        x = tok(prompts, return_tensors='pt', padding=True, add_special_tokens=False).to('cuda')
        with torch.no_grad():
            logits = model(**x, logits_to_keep=1).logits[:, -1, :].float()
        for j, r in enumerate(rows):
            letters = list(r['options'])
            for c in letters:
                letter_id.setdefault(c, tok(c, add_special_tokens=False)['input_ids'][0])
            p = torch.softmax(logits[j, [letter_id[c] for c in letters]], 0).tolist()
            proba = dict(zip(letters, p))
            best = max(proba, key=proba.get)
            choice = None if r['options'][best] == 'AUCUNE' else r['options'][best]
            answers[r['id']] = {'choice': choice, 'confidence': proba[best],
                                'probabilities': {r['options'][c]: round(q, 6) for c, q in proba.items()}}
    return answers


def score(families, answers):
    n = right = cat_tags = cat_right = 0
    kept = {t: [0, 0] for t in THRESHOLDS}
    for r in families:
        a = answers[r['id']]
        for tag in r['tags']:
            truth = tag['vrai']
            n += 1
            ok = (a['choice'] is None) if truth is None else (a['choice'] is not None and norm(a['choice']) == norm(truth))
            right += ok
            if truth is not None:
                cat_tags += 1
                cat_right += ok
            for t in THRESHOLDS:
                if a['choice'] is not None and a['confidence'] >= t:
                    kept[t][0] += 1
                    kept[t][1] += not ok
    ratio = lambda a, b: round(a / b, 5) if b else None
    out = {'tags': n, 'accuracy': ratio(right, n), 'catalogue_tags': cat_tags, 'catalogue_accuracy': ratio(cat_right, cat_tags)}
    for t, (k, wrong) in kept.items():
        out[f'coverage_at_{t}'] = ratio(k - wrong, n)
        out[f'error_at_{t}'] = ratio(wrong, k)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', required=True)
    p.add_argument('--model', default=None, help='base model or PEFT adapter (Hub id or path); overrides --base and --adapter')
    p.add_argument('--base', default='Qwen/Qwen3.5-4B')
    p.add_argument('--adapter', default=None)
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--batch', type=int, default=16)
    p.add_argument('--out', default='/tmp/scada_eval.json')
    p.add_argument('--answers', default=None, help='optional JSONL with the answer of every family')
    o = p.parse_args()
    random.seed(o.seed)
    torch.manual_seed(o.seed)
    if o.model:
        o.base, o.adapter = resolve_model(o.model)
    families = [json.loads(line) for line in open(resolve_data(o.data))]
    t0 = time.time()
    answers = read(families, o.base, o.adapter, o.batch)
    res = {'data': o.data, 'model': o.model, 'base': o.base, 'adapter': o.adapter, 'seed': o.seed, 'families': len(families),
           'seconds': round(time.time() - t0), 'total': score(families, answers)}
    for tech in sorted({r['techno'] for r in families}):
        res[tech] = score([r for r in families if r['techno'] == tech], answers)
    res['metric'] = res['total']['accuracy']
    json.dump(res, open(o.out, 'w'), indent=1)
    if o.answers:
        with open(o.answers, 'w') as f:
            for i, a in answers.items():
                f.write(json.dumps({'id': i, **a}, ensure_ascii=False) + '\n')
    print(json.dumps({'metric': res['metric'], **{k: v for k, v in res.items() if k in ('total', 'SOLAR', 'WIND', 'seconds')}}, indent=1))


if __name__ == '__main__':
    main()
