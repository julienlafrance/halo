# Submission

## Track

- Track: ft-hf
- Model: Qwen/Qwen3.5-4B
- Best-use tracks: modal
- Team lead: @julienlafrance
- Branch of the public fork that holds the final code: submission

## What changed and why

A LoRA on Qwen3.5-4B, trained with Halo (`examples/sft/qwen3_5/qwen3.5-4b-scada-jev-lora.yaml`), reads the raw tag names of solar
and wind plants into a fixed catalogue of measure||equipment couples. Mapping these names by hand, or with a large LLM agent, is
slow and costly. Tags that share a pattern form a family. Each family becomes a closed choice among 50 candidates labelled with
one-token letters, plus Z for "none of them". One forward pass gives the choice, a probability per option and a confidence, with no
generation, so the model answers or abstains.

The label set is the normative catalogue. A name variant of a catalogue couple takes that couple, and any other label outside the
catalogue expects Z. Plant codes, site names and plant-specific words are replaced by meaningless strings. The training mix adds
6,000 self-replay rows, general prompts answered by the base model, which keep its general skills. Code and data generation:
`competition/scada/`.

A second model, Qwen3-Embedding-0.6B trained with Halo (`scripts/training/embedding.py`, in the Halo 1.3.0 image on one RTX PRO
6000), ranks the whole catalogue for a family. It is reported in the writeup and is not the scored entry.

## Result

The eval uses 45 plants outside the training split. It gives two results, which measure different things. Metric: per-tag
accuracy; a tag whose truth is outside the catalogue counts as right when the model answers Z.

**Headline: tag patterns never seen in training** (1,797 families, 11,977 tags, 23 of the 45 plants).

- Base model Qwen/Qwen3.5-4B: 0.17275. This submission: 0.71186.
- Solar tags (10,933): 0.10683 → 0.69002. Wind tags (1,044): 0.86303 → 0.94061.
- One answer per family caps any reader at 0.909 on this file, because some families mix tags with different truths.

**All families of the 45 plants** (5,048 families, 62,235 tags): 0.36979 → 0.92514. Solar: 0.32827 → 0.92013. Wind: 0.54931 →
0.9468.

**General skills** (lm-evaluation-harness, same items, base → this submission): MMLU 76.0 → 75.2, GSM8K 90.8 → 91.2, IFEval 80.2 →
78.7, none significant; ARC-Challenge 51.5 → 53.5 and HellaSwag (normalised) 65.5 → 63.6, both significant. On 3,900
out-of-domain typed decisions (13 sources of dair-ai/decide-anything-mix15, same letter format): 0.628 → 0.658. Without the replay rows, the adapter scored 0.737 on the headline and 0.939 on all families, but lost
general skills (MMLU 68.6, GSM8K 73.2, IFEval 64.9). The replay mix was chosen by a rule written before any measurement, on the
development plants and these three tasks only.

Conditions: one RTX 6000 PRO, bf16, a batch of 16 families, a single forward pass. The pass is deterministic, so the three seeds
give the same score.

Other views, same command: 16 plants whose sister plants are in training, 0.43349 → 0.98603; 33 development plants, used for
design choices, 0.40273 → 0.89486.

## How to reproduce

```bash
# training (run.command): one RTX 6000 PRO, Halo 1.3.0 image, about 80 minutes
python scripts/training/sft.py examples/sft/qwen3_5/qwen3.5-4b-scada-jev-lora.yaml --attn_implementation=sdpa
# eval (finetune.eval_command); --model Qwen/Qwen3.5-4B scores the base model
python competition/scada/eval/eval_scada_jev.py --data hf://datasets/Zurban/scada-tag-reader-eval/eval_fresh_unseen_patterns.jsonl --model Zurban/qwen3.5-4b-scada-tag-reader --seed 1 --out /tmp/scada_eval.json
# all families: the same command on eval_fresh_all.jsonl
```

## What it builds on

- Qwen/Qwen3.5-4B, the base model.
- Qwen/Qwen3-Embedding-4B, which ranks the candidate couples during data generation.
- Qwen/Qwen3-Embedding-0.6B, the base of the embedding of the second path.
- HuggingFaceH4/ultrachat_200k, the prompts of the replay rows.
- wordfreq, used by the anonymization.
- Jev, the typed System One decision model of TypeSafe AI: our closed-choice output with an abstain option follows its design.
- Unsloth's guide "Train your own decision model": related published work, not used here.

## Limits

- **Unseen solar naming stays hard.** Accuracy there is 0.690.
- **The headline is concentrated.** One solar plant holds 6,922 of its 11,977 tags, and one wind plant 640 of its 1,044 wind tags.
  Without the largest plant, the headline goes from 0.385 to 0.704.
- **One plant gets worse than the base model**, from 0.950 to 0.512 on 541 tags.
- **The 50 candidates cap the reader.**
- **Training is not bit-reproducible.** Retraining the submitted recipe with `run.command` from this branch gave 0.693 on the
  headline, against 0.712. Without replay, seeds 1, 2 and 3 gave 0.745, 0.737 and 0.705.
- **Scores move by about two points with the random order of the options.**
- **One operator's data.** The labels follow its referential and our convention.
- **The labelling convention was chosen after seeing that name variants caused most errors.** It is applied to training and eval
  alike.

## Acknowledgment

- Rules read and accepted by: @julienlafrance, 2026-12-01
