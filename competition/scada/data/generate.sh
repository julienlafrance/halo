#!/usr/bin/env bash
# Generates the published data: the training set, the development and sister-plant eval rows, and the two eval files on plants
# that no training split holds. Reads the operator's private tables, given by the environment (see below); the scripts are
# published so that the data can be inspected, not regenerated outside the operator.
#   bash generate.sh <out folder> <gpu>
# Private inputs: SCADA_JEV_ROOT (internal code and tables), SCADA_TRUTH (v6 truth per tag), SCADA_NORMATIF (catalogue),
# SCADA_SUFFIX_VARIANTS, SCADA_PSEUDO_SALT, SCADA_DEV_PLANTS, SCADA_HELDOUT_TEST, SCADA_BANC13, SCADA_FERMES_AOUT,
# SCADA_INVENTAIRE_FICHIER (asset inventory), SCADA_VOCAB (vocabulary notes), SCADA_ALL_PLANTS, SCADA_ENTITES (asset register),
# SCADA_BLOCKLIST (the operator's names), and comma-separated lists of plants outside the training split: SCADA_FRESH12, SCADA_FRESH11,
# SCADA_FRESH_TEST and SCADA_FRESH_AOUT (the 45 eval plants), SCADA_SISTERS (16 plants whose sister plants are in training) and
# SCADA_DEV_LIST (the 33 development plants).
set -eu
OUT=$1; GPU=${2:-0}; D=$(cd "$(dirname "$0")" && pwd)
mkdir -p $OUT/truth $OUT/v2c $OUT/eval_src $OUT/letters $OUT/published/sisters $OUT/published/dev
# 1. labelling convention
SCADA_OUT=$OUT/truth python $D/competition_convention.py
export SCADA_VERITE=$OUT/truth/verite_concours.parquet
# 2. families, then their embedding ranking (GPU), then prompts with 50 candidates
SCADA_OUT=$OUT/v2c SCADA_ETAPE=familles python $D/build_v2c.py
CUDA_VISIBLE_DEVICES=$GPU python $D/embed_families.py $OUT/v2c --lot 32
SCADA_OUT=$OUT/v2c SCADA_INVENTAIRE=$SCADA_INVENTAIRE_FICHIER SCADA_EMB=$OUT/v2c/emb_classements.jsonl SCADA_K=50 python $D/build_v2c.py
# 3. eval rows, then the letter format
SCADA_V2C=$OUT/v2c SCADA_OUT=$OUT/eval_src python $D/build_eval.py
SCADA_V2C=$OUT/v2c SCADA_EVAL=$OUT/eval_src SCADA_OUT=$OUT/letters python $D/build_v2d.py
# 4. prompts for plants outside the training split (same candidates and format); the training split is refused
export SCADA_FERMES_TRAIN=$OUT/v2c/fermes_train.json
declare -A LISTS=([fresh12]=$SCADA_FRESH12 [fresh11]=$SCADA_FRESH11 [test]=$SCADA_FRESH_TEST [aout]=$SCADA_FRESH_AOUT [soeurs]=$SCADA_SISTERS [dev]=$SCADA_DEV_LIST)
for s in fresh12 fresh11 test aout soeurs dev; do
  mkdir -p $OUT/$s
  SCADA_ICI=$OUT/$s SCADA_V2C=$OUT/v2c SCADA_FERMES=${LISTS[$s]} python $D/build_fresh_plants.py familles
  CUDA_VISIBLE_DEVICES=$GPU python $D/embed_families.py $OUT/$s --lot 32
  SCADA_ICI=$OUT/$s SCADA_V2C=$OUT/v2c SCADA_FERMES=${LISTS[$s]} python $D/build_fresh_plants.py invites
done
# 5. second anonymization pass, then the eval files: the 45 eval plants (headline and all families), and two secondary views
python $D/anonymize_sites.py $OUT/letters/train.jsonl $OUT/v2c/meta_train.parquet $OUT/published/train.jsonl
for s in fresh12 fresh11 test aout soeurs dev; do python $D/anonymize_sites.py $OUT/$s/familles.jsonl $OUT/$s/familles_meta.json $OUT/$s/familles_anon.jsonl; done
arg() { echo "$1=$OUT/$1/familles.jsonl,$OUT/$1/familles_anon.jsonl"; }
python $D/build_fresh_eval.py $OUT/letters/train.jsonl $OUT/published/train.jsonl $OUT/published $(arg fresh12) $(arg fresh11) $(arg test) $(arg aout)
python $D/build_fresh_eval.py $OUT/letters/train.jsonl $OUT/published/train.jsonl $OUT/published/sisters $(arg soeurs)
python $D/build_fresh_eval.py $OUT/letters/train.jsonl $OUT/published/train.jsonl $OUT/published/dev $(arg dev)
mv $OUT/published/sisters/eval_fresh_all.jsonl $OUT/published/eval_sister_plants.jsonl
mv $OUT/published/dev/eval_fresh_all.jsonl $OUT/published/eval_development_plants.jsonl
# 6. self-replay rows (GPU), mixed into the training set: the published set used the first 15,000 prompts and kept 6,000 answers
CUDA_VISIBLE_DEVICES=$GPU python $D/build_replay.py generate $OUT/replay_answers.jsonl --start 0 --count 15000
python $D/build_replay.py mix $OUT/published/train.jsonl $OUT/replay_answers.jsonl --rows 6000 --out $OUT/published/train_with_replay.jsonl
