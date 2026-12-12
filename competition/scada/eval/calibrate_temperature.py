"""Temperature calibration of the reader's confidence, one temperature per technology. The temperature is fitted on the
development plants by maximum likelihood of the right option, then applied unchanged to an eval file. It changes no answer, only
the confidence: the script reports the expected calibration error (10 bins) and, at fixed thresholds, the share of tags answered
and the precision of those answers. Inputs are the files that eval_scada_jev.py writes with --answers.
    python calibrate_temperature.py <dev families.jsonl> <dev answers.jsonl> <eval families.jsonl> <eval answers.jsonl> <out.json>"""
import json
import math
import sys

GRID = [round(0.5 + 0.05 * i, 2) for i in range(51)]
THRESHOLDS = (0.9, 0.95, 0.99)
FLOOR = 1e-7   # stored probabilities are rounded to 1e-6


def load(families, answers):
    ans = {json.loads(line)['id']: json.loads(line) for line in open(answers)}
    rows = []
    for line in open(families):
        f = json.loads(line)
        a = ans[f['id']]
        for t in f['tags']:
            rows.append((f['techno'], a['probabilities'], 'AUCUNE' if t['vrai'] is None else t['vrai'], a['choice'] or 'AUCUNE'))
    return rows


def scaled(p, temperature):
    logits = {k: math.log(max(v, FLOOR)) / temperature for k, v in p.items()}
    top = max(logits.values())
    z = sum(math.exp(v - top) for v in logits.values())
    return {k: math.exp(v - top) / z for k, v in logits.items()}


def nll(rows, temperature):
    kept = [(p, c) for _, p, c, _ in rows if c in p]
    return -sum(math.log(max(scaled(p, temperature)[c], 1e-12)) for p, c in kept) / max(1, len(kept))


def measure(rows, temperature):
    bins = [[0, 0.0, 0] for _ in range(10)]
    kept = {t: [0, 0] for t in THRESHOLDS}
    for _, p, truth, choice in rows:
        conf = scaled(p, temperature)[choice]
        right = choice == truth
        b = bins[min(int(conf * 10), 9)]
        b[0] += 1; b[1] += conf; b[2] += right
        for t in THRESHOLDS:
            if choice != 'AUCUNE' and conf >= t:
                kept[t][0] += 1; kept[t][1] += right
    n = len(rows)
    out = {'tags': n, 'ece': round(sum(abs(s - r) for _, s, r in bins) / n, 4)}
    for t, (k, r) in kept.items():
        out[f'answered_at_{t}'] = round(k / n, 4)
        out[f'precision_at_{t}'] = round(r / max(k, 1), 4)
    return out


def main():
    dev_f, dev_a, eval_f, eval_a, out = sys.argv[1:6]
    dev, ev = load(dev_f, dev_a), load(eval_f, eval_a)
    res = {}
    for tech in sorted({r[0] for r in dev}):
        temperature = min(GRID, key=lambda t: nll([r for r in dev if r[0] == tech], t))
        rows = [r for r in ev if r[0] == tech]
        res[tech] = {'temperature_fitted_on_dev': temperature, 'eval_t1': measure(rows, 1.0), 'eval_calibrated': measure(rows, temperature)}
    json.dump({'dev': dev_f, 'eval': eval_f, 'by_technology': res}, open(out, 'w'), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
