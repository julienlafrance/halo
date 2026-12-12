# SCADA tag reader (ft-hf)

A LoRA on `Qwen/Qwen3.5-4B`, trained with Halo, that reads the raw tag names of solar and wind plants into a fixed catalogue of
`measure||equipment` couples, and abstains when no candidate fits.

## Task

Tags of one plant that share a pattern (digits replaced by `[NUM]`) form a family, and the model reads one family at a time. The
prompt gives the technology, the pattern, up to three example tags and 50 candidate couples. The candidates come from training
plants that carry a similar pattern ("carried by N neighbours of the fleet"), and from the catalogue, ranked by character n-grams
on the translated tag and by a multilingual embedding (`Qwen/Qwen3-Embedding-4B`). Each candidate carries a one-token letter
(`A`–`Y`, `a`–`z`), and `Z` means none of them fits. The target is one letter.

At inference, the logits at the answer position, restricted to the option letters, give in one forward pass the choice, a
probability per option and a confidence (the largest probability). The choice holds for every tag of the family.

## Labels

The labels come from the plant operator's referential of 800 solar and wind plants. The label set is its normative catalogue.
The convention below was set for this submission and is applied to training and eval alike:

- a name variant of a catalogue couple takes that couple. This covers a prefix such as `Control.` or `Internal`, a number welded
  into the measure (`FlashLightStatus1`, `AcCurrentI1Pwb1`), and a renamed counter;
- any other label outside the catalogue expects `Z`.

## Anonymization

- `data/build_v2c.py` replaces every plant code, and its suffix of four characters or more, with a salted hash.
- `data/anonymize_sites.py` then rewrites the pattern and the example tags of every prompt. It replaces with consonant-only strings,
  derived from a keyed hash, the following words:
  - site and operator names;
  - words found in the tags of one plant only;
  - words that cover a large share of one plant's tags and appear in few plants;
  - any word of the plants' own names.

  It keeps catalogue words, common words and technical abbreviations. The salt, the operator's name list and the asset register
  stay private.

Before publication, a vectorized check confirms that no plant code, plant name or name from the private list remains in the
training file and in the four eval files: zero occurrences.

## Replay

A first adapter, trained on the tag families only, lost general skills (lm-evaluation-harness: MMLU 76.0 → 68.6, GSM8K 90.8 →
73.2, IFEval 80.2 → 64.9). The training set therefore adds 6,000 self-replay rows (`data/build_replay.py`): first user turns of
`HuggingFaceH4/ultrachat_200k` answered by the base model with thinking off, kept when the answer ends within 1,024 tokens and the
row within 1,400. `max_steps` goes from 2,000 to 2,300, so that the run sees about as many tag families. A second mix (12,000 rows,
2,600 steps) was trained too; a rule written before any measurement chose between them on the development plants and the three
general tasks only. With replay, MMLU is 75.2, GSM8K 91.2 and IFEval 78.7; ARC-Challenge rises from 51.5 to 53.5 and HellaSwag
(normalised) falls from 65.5 to 63.6. All scores: `results/general_skills.json`.

## Splits

- Plants are grouped into units of near-identical naming. Development, a sister-plant validation set and a held-out test are drawn
  by unit. No unit is in two splits.
- `build_v2c.py` writes the training split (`fermes_train.json`, 705 plants), and `build_fresh_plants.py` refuses any eval plant
  in it.
- The eval uses 45 plants outside that split. It gives two results:
  - all families of the 45 plants (`eval_fresh_all.jsonl`: 5,048 families, 62,235 tags);
  - the headline, the families whose pattern, digits replaced, never appears in training (`eval_fresh_unseen_patterns.jsonl`:
    1,797 families, 11,977 tags, from 23 of the 45 plants). This is checked on the patterns before site anonymization, so that a
    plant-specific pseudonym cannot make a seen pattern look new.
- Two secondary views use the same format: 16 plants whose sister plants are in training (`eval_sister_plants.jsonl`), and the 33
  development plants, which served the design choices of earlier versions (`eval_development_plants.jsonl`).

## Files

| File | Role |
|---|---|
| `data/build_v2c.py` | Families, units, splits, candidates and prompts |
| `data/embed_families.py` | Ranks the catalogue for each family with the embedding model |
| `data/build_eval.py`, `data/build_v2d.py` | Eval rows, and the letter format |
| `data/competition_convention.py` | Applies the labelling convention to the referential |
| `data/build_fresh_plants.py`, `data/build_fresh_eval.py` | Prompts for the eval plants, and the unseen-pattern split |
| `data/anonymize_sites.py` | Second anonymization pass |
| `data/build_replay.py` | The self-replay rows: the base model answers general prompts, mixed into the training set |
| `data/generate.sh` | The whole generation, in order |
| `eval/eval_scada_jev.py` | The eval command |
| `eval/build_decision_sample.py` | Out-of-domain check: a sample of dair-ai/decide-anything-mix15 in the reader's letter format |
| `eval/calibrate_temperature.py` | Temperature calibration of the confidence, one temperature per technology fitted on the development plants |
| `train/modal_train.py`, `eval/modal_eval.py` | How the runs were launched on Modal |
| `results/` | The JSON written by every measured eval run: base and adapter on each file, training seeds 1 and 3, the adapter retrained by `run.command`, and the `eval_command` run from the Hub (`hub_eval_command_*`) |
| `embedding/evaluate_embedding.py`, `embedding/results/` | The second path: retrieval eval of the embedding, and its results |

The generators read the operator's internal tables and modules, given by environment variables. They are published so that the
data can be inspected, not rerun. The published files were produced by these scripts, step by step; `generate.sh` lists the steps
and was not run end to end. The data themselves are on the Hub.

In `results/`, the `data` field gives the path of the eval file on the Modal Volume where it was measured. These files are
byte-identical to the Hub files of the same name; `eval_soeurs.jsonl` and `eval_dev_all.jsonl` are published as
`eval_sister_plants.jsonl` and `eval_development_plants.jsonl`.

## Train and evaluate

```bash
# one RTX 6000 PRO, Halo 1.3.0 image, about 80 minutes
python scripts/training/sft.py examples/sft/qwen3_5/qwen3.5-4b-scada-jev-lora.yaml --attn_implementation=sdpa
# --model takes the base model (Qwen/Qwen3.5-4B) or the adapter
python competition/scada/eval/eval_scada_jev.py --data hf://datasets/Zurban/scada-tag-reader-eval/eval_fresh_unseen_patterns.jsonl \
    --model Zurban/qwen3.5-4b-scada-tag-reader --seed 1 --out /tmp/scada_eval.json
```

The eval needs only torch, transformers and peft from the Halo image, no token and no install. On one RTX 6000 PRO, model loading
included, it takes about 3 minutes for the headline file and 6 minutes for all families.

## Second path: the embedding

`examples/embedding/qwen3/embedding-qwen3-0.6b-scada.yaml` trains `Qwen/Qwen3-Embedding-0.6B` with Halo on 36,471 triplets drawn
from the reader's anonymised training prompts (MNRL with one hard negative). The model ranks the whole catalogue (809 solar, 510
wind couples) for a family; it cannot abstain, so it is scored on the tags whose truth is in the catalogue.

```bash
# one RTX PRO 6000, Halo 1.3.0 image, 39 to 79 minutes (Halo ends the run at step 819, when no_duplicates runs out of batches)
python scripts/training/embedding.py examples/embedding/qwen3/embedding-qwen3-0.6b-scada.yaml --attn_implementation=sdpa
python competition/scada/embedding/evaluate_embedding.py --model <checkpoint> --catalogue catalogue.json \
    --eval eval_fresh_unseen_patterns.jsonl eval_fresh_all.jsonl --out results.json
```

The seed has no effect on this run: the `no_duplicates` sampler reseeds itself with 0 plus the epoch, and the model has no dropout.
Three runs on the same card gave byte-identical rankings. The same recipe on four different cards gave 0.725 to 0.753 recall@1 on
the unseen solar tags.
