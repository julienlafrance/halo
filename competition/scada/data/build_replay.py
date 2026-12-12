"""Self-replay rows of the training set: the base model answers general prompts, and its answers are mixed into the tag
families so that the adapter keeps the base model's general skills.

Prompts: first user turn of HuggingFaceH4/ultrachat_200k (split train_sft, MIT licence), shuffled with seed 20261210, at most
1,500 characters, duplicates removed. Answers: Qwen/Qwen3.5-4B with thinking off, greedy, at most 1,024 new tokens. A row is kept
when the answer ended before that limit and the whole row (chat template included) holds at most 1,400 tokens; rows are taken in
prompt_id order. The published set used the first 15,000 prompts: 7,700 usable answers, of which the first 6,000.
    python build_replay.py generate <out.jsonl> --start 0 --count 15000      (GPU)
    python build_replay.py mix <tag families train.jsonl> <answers.jsonl ...> --rows 6000 --out <train.jsonl>"""
import argparse
import json

SEED, MAX_CHARS, MAX_NEW, MAX_TOKENS, BATCH = 20261210, 1500, 1024, 1400, 96


def generate(out, start, count):
    import torch
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer
    ds = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft").shuffle(seed=SEED)
    seen, prompts = set(), []
    for r in ds:
        p = r["messages"][0]["content"].strip() if r["messages"] and r["messages"][0]["role"] == "user" else ""
        if not p or len(p) > MAX_CHARS or p in seen:
            continue
        seen.add(p)
        prompts.append((r["prompt_id"], p))
        if len(prompts) == start + count:
            break
    prompts = prompts[start:]
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-4B", padding_side="left")
    tok.pad_token = tok.pad_token or tok.eos_token
    model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3.5-4B", dtype=torch.bfloat16).cuda().eval()
    texts = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
             for _, p in prompts]
    order = sorted(range(len(prompts)), key=lambda i: len(texts[i]))
    stops = {tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id}
    with open(out, "w") as f:
        for k in range(0, len(order), BATCH):
            idx = order[k:k + BATCH]
            x = tok([texts[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            with torch.no_grad():
                y = model.generate(**x, max_new_tokens=MAX_NEW, do_sample=False, pad_token_id=tok.pad_token_id)
            for j, i in enumerate(idx):
                gen = y[j, x["input_ids"].shape[1]:].tolist()
                ended = any(t in stops for t in gen)
                if ended:
                    gen = gen[:min(gen.index(t) for t in stops if t in gen)]
                answer = tok.decode(gen, skip_special_tokens=True).strip()
                n = len(tok.apply_chat_template([{"role": "user", "content": prompts[i][1]}, {"role": "assistant", "content": answer}], tokenize=True))
                f.write(json.dumps({"prompt_id": prompts[i][0], "prompt": prompts[i][1], "response": answer, "n_tokens": n,
                                    "tronquee": not ended}, ensure_ascii=False) + "\n")


def mix(train, answers, rows, out):
    pool = [json.loads(line) for a in answers for line in open(a)]
    kept = sorted((r for r in pool if not r["tronquee"] and r["n_tokens"] <= MAX_TOKENS and r["response"]), key=lambda r: r["prompt_id"])
    if len(kept) < rows:
        raise SystemExit(f"only {len(kept)} usable answers for {rows} rows: generate more prompts")
    with open(out, "w") as f:
        for line in open(train):
            f.write(line.rstrip("\n") + "\n")
        for j, r in enumerate(kept[:rows]):
            f.write(json.dumps({"id": f"replay-{j:05d}", "messages": [{"role": "user", "content": r["prompt"]},
                                                                     {"role": "assistant", "content": r["response"]}]}, ensure_ascii=False) + "\n")
    print(f"{len(pool)} answers, {len(kept)} usable, {rows} mixed into {out}")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    s = a.add_subparsers(dest="step", required=True)
    g = s.add_parser("generate"); g.add_argument("out"); g.add_argument("--start", type=int, default=0); g.add_argument("--count", type=int, default=15000)
    m = s.add_parser("mix"); m.add_argument("train"); m.add_argument("answers", nargs="+"); m.add_argument("--rows", type=int, default=6000); m.add_argument("--out", required=True)
    o = a.parse_args()
    generate(o.out, o.start, o.count) if o.step == "generate" else mix(o.train, o.answers, o.rows, o.out)
