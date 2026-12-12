"""Retrieval evaluation of a SCADA tag embedding: for each family of an evaluation file, the query is built exactly as the
training anchors (instruction + "Query:" + tag pattern + " | " + examples) and the techno's whole catalogue of couples is
ranked by cosine similarity. Each TAG of the family counts once (a family weighs its number of tags): recall@1 and
recall@5 of the tag's true couple, micro over tags, solar and wind apart; also the mean over families (each family
weighs one, its recall being the share of its tags found). Tags whose truth is outside the catalogue
(`vrai` null) are excluded and counted.

Runs in the Halo image (sentence-transformers), no token needed for public models:
  python evaluate_embedding.py --model Qwen/Qwen3-Embedding-0.6B --catalogue catalogue.json \
      --eval eval_fresh_unseen_patterns.jsonl eval_fresh_all.jsonl --out results_base.json
Optional --groups FILE: a JSON object id -> group name (e.g. one group per plant), to add the mean over groups.
"""
import argparse
import json
import re
import time

import torch
from sentence_transformers import SentenceTransformer

TASK = ("Given a raw SCADA tag name from a solar or wind power plant, possibly abbreviated or in another language, "
        "retrieve the standard measure and equipment type it records")


def couple_text(couple: str) -> str:
    """"ActivePower||INVERTER" -> "Active Power (inverter)": the text the documents and the training positives use."""
    measure, equipment = couple.split("||")
    return re.sub(r"([a-z])([A-Z])", r"\1 \2", measure) + " (" + equipment.replace("_", " ").lower() + ")"


def query_text(user_message: str) -> str:
    pattern = re.search(r"^Motif du tag : (.*)$", user_message, flags=re.M).group(1)
    examples = re.findall(r"^- (.*)$", user_message.split("Exemples :\n", 1)[1].split("\n\nCandidats", 1)[0], flags=re.M)
    return f"Instruct: {TASK}\nQuery:{pattern} | " + " ; ".join(examples)


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("--model", required=True)
    a.add_argument("--catalogue", required=True, help="JSON object techno -> list of couples")
    a.add_argument("--eval", nargs="+", required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--groups", default=None)
    a.add_argument("--batch-size", type=int, default=64)
    a.add_argument("--max-length", type=int, default=256)
    o = a.parse_args()

    t0 = time.time()
    model = SentenceTransformer(o.model, model_kwargs={"dtype": torch.bfloat16} if torch.cuda.is_available() else {})
    model.max_seq_length = o.max_length
    catalogue = json.load(open(o.catalogue))
    index = {te: {c: i for i, c in enumerate(cs)} for te, cs in catalogue.items()}
    docs = {te: model.encode([couple_text(c) for c in cs], batch_size=o.batch_size, normalize_embeddings=True,
                             convert_to_tensor=True) for te, cs in catalogue.items()}
    groups = json.load(open(o.groups)) if o.groups else None
    report = {"model": o.model, "files": {}}
    for path in o.eval:
        fams = [json.loads(line) for line in open(path)]
        q = model.encode([query_text(f["messages"][1]["content"]) for f in fams], batch_size=o.batch_size,
                         normalize_embeddings=True, convert_to_tensor=True)
        per = {}
        for f, qv in zip(fams, q):
            te = f["techno"]
            order = torch.argsort(-(docs[te] @ qv)).tolist()
            rank = {i: r for r, i in enumerate(order)}
            for t in f["tags"]:
                d = per.setdefault(te, {"tags": 0, "r1": 0, "r5": 0, "excluded_null_truth": 0, "truth_not_in_catalogue": 0,
                                        "groups": {}, "families": {}})
                if t["vrai"] is None:
                    d["excluded_null_truth"] += 1; continue
                if t["vrai"] not in index[te]:
                    d["truth_not_in_catalogue"] += 1; continue
                r = rank[index[te][t["vrai"]]]
                d["tags"] += 1; d["r1"] += r < 1; d["r5"] += r < 5
                fm = d["families"].setdefault(f["id"], [0, 0, 0]); fm[0] += 1; fm[1] += r < 1; fm[2] += r < 5
                if groups:
                    g = d["groups"].setdefault(groups[f["id"]], [0, 0, 0]); g[0] += 1; g[1] += r < 1; g[2] += r < 5
        out = {}
        for te, d in sorted(per.items()):
            out[te] = {"tags": d["tags"], "recall@1": round(d["r1"] / d["tags"], 4), "recall@5": round(d["r5"] / d["tags"], 4),
                       "excluded_null_truth": d["excluded_null_truth"], "truth_not_in_catalogue": d["truth_not_in_catalogue"]}
            fs = list(d["families"].values())
            out[te] |= {"families": len(fs), "recall@1_mean_over_families": round(sum(x[1] / x[0] for x in fs) / len(fs), 4),
                        "recall@5_mean_over_families": round(sum(x[2] / x[0] for x in fs) / len(fs), 4)}
            if groups:
                gs = list(d["groups"].values())
                out[te] |= {"groups": len(gs), "recall@1_mean_over_groups": round(sum(g[1] / g[0] for g in gs) / len(gs), 4),
                            "recall@5_mean_over_groups": round(sum(g[2] / g[0] for g in gs) / len(gs), 4)}
        report["files"][path] = {"families": len(fams), "by_techno": out}
    report["seconds"] = round(time.time() - t0)
    json.dump(report, open(o.out, "w"), indent=1)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
