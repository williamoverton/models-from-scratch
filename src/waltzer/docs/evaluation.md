# Evaluate a Waltzer checkpoint

[Waltzer guides](README.md) · [Assistant experiments](assistant-experiments.md)

Run from the workspace root with the [prepared packs and tokenizer](data.md). Stop the regular trainer before using the same GPU. Use development reports to choose a checkpoint. Reserve `--final` and all BLiMP pairs for confirmation after selection. These are local diagnostics, not leaderboard scores.

## Score a short trial

```sh
uv run --locked python -m pretraining.trial train --until-step 1000
snapshot=trained-models/waltzer/trials/pack32k/s42-b1-ctx8192/pretrain-latest.pt
uv run --locked python -m pretraining.trial score "$snapshot"
uv run --locked python -m pretraining.byte_quality "$snapshot"
lab=trained-models/waltzer-rd-20261218
mkdir -p "$lab"
```

Use the same shell for the examples below. `lab` holds the pinned diagnostic inputs, not the trial weights. Leave the trainer stopped while scoring `pretrain-latest.pt`. To resume, increase `--until-step` in multiples of 500. Keep seed, batch and schedule fixed. `--schedule-steps` sets the warmup and cosine schedule, not the stopping point.

Read the reports beside the checkpoint. `periodic-1000.json` includes passages, generations and `uniform_read_delta`: a positive value means removing learned depth preferences increased suffix loss. For matched prompt pairs, `correct_shift` credits a change in the right direction, while `both_correct` requires both preferred answers to be right. `bytes-1000.json` divides total bits by total UTF-8 continuation bytes. Keep reports with their checkpoint and compare matching examples, not just averages.

## Distinguish list completion from recall

```sh
uv run --locked python -m pretraining.categories "$snapshot"
uv run --locked python -m pretraining.induction "$snapshot"
```

- `categories` samples four continuations per heading. Compare the literal trailing space in `- ` with letting the first generated token include that space. Count fresh, on-topic items until the first error. `matches` ranks 48 unseen items against eight headings. That bank never constrains generation.
- `induction` repeats the start of one of two lists. Compare both requests per `group` with distinct or shared beginnings and with intervening prose. Credit only complete items through the newline before the first greedy error. Later predictions see the correct prefix.

To test whether category lessons transfer, run two **development-only** copies on [WordNet 3.0](https://wordnet.princeton.edu/):

```sh
curl -fL https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/wordnet.zip -o "$lab/wordnet.zip"
for condition in related shuffled; do
  uv run --locked python scripts/waltzer_assistant/list_transfer.py "$snapshot" "$condition" --steps 192
done
```

One copy sees seven related words per heading, the other the same lines redistributed. Check matching `line_sha256` and `targets` per update before comparing generations, rankings and passage loss. Neither copy is for confirmation.

## Measure how much context helps

The passage probes draw 800-token excerpts from model windows outside the fixed validation samples for both trial seeds. A long window supplies multiple possible excerpts. Match the pack and context before comparing individual passages. These probes measure the effect of a nearby prefix, not recall across the full 8K context.

```sh
uv run --locked python -m pretraining.distant_context "$snapshot"
```

Compare loss on the last 64 tokens of 192 passages. A same-source prefix swap leaves 32, 192 or 384 preceding tokens intact. At 384, check that the full passage also beats deleting the prefix: a splice alone can confuse the model. `kind` marks earlier occurrences of the target ID in the true prefix (1), distant swap (2), both (3) or neither (0).

For story endings use the original lowercase [LAMBADA archive](https://zenodo.org/records/2630551) (Paperno et al., CC BY 4.0):

```sh
mkdir -p "$lab/lambada"
curl -fL 'https://zenodo.org/records/2630551/files/lambada-dataset.tar.gz?download=1' |
  tar -xz -C "$lab/lambada" lambada_development_plain_text.txt lambada_test_plain_text.txt
uv run --locked python -m pretraining.narrative "$snapshot"
```

Compare the full story, the last 12 fields and shuffled earlier context. `bucket` separates absent, earlier-only and recent answers. `nll` sums loss over the last word. `hit` requires every greedy token through its known length, not the next word boundary. Only `--final` scores the test novels.

## Test concept knowledge and passage use

Fetch only COMPS and regular entity tracking from [BabyLM 2026](https://huggingface.co/datasets/BabyLM-community/BabyLM-2026-Strict-Evals). Compare conditional completion probabilities by property and box scenario. `--final` changes both groups.

```sh
hf download BabyLM-community/BabyLM-2026-Strict-Evals --repo-type dataset \
  --revision 8d52da9424a9ff30b9e8266c4f751aba9c504233 --local-dir "$lab/babylm" \
  --include 'evaluation_data/full_eval/comps/*.jsonl' \
  --include 'evaluation_data/full_eval/entity_tracking/regular.jsonl'
uv run --locked python -m pretraining.knowledge "$snapshot"
```

Use only [SciQ](https://huggingface.co/datasets/allenai/sciq) validation (AllenAI, CC BY-NC 3.0) during development:

```sh
hf download allenai/sciq data/validation-00000-of-00001.parquet --repo-type dataset \
  --revision 2c94ad3e1aafab77146f384e23536f97a4849815 --local-dir "$lab/sciq"
uv run --locked python -m pretraining.science "$snapshot"
```

In `science-validation-STEP.json`, compare `full`, `question` and `passage` within each answer-mention group. A positive summed log-probability margin beats all three alternatives. The paired check matches passages independently of predictions, with equal-token answers absent from both questions. Match original row IDs, not batch order. Require both questions to win in both passage orders (`forward`, `backward`) and compare with `pair-question` without passages. Only after selection, fetch `data/test-00000-of-00001.parquet` at the same revision and score with `--final`.

## Compare weight size and quality

```sh
uv run --locked python scripts/waltzer_weight_budget.py "$snapshot"
uv run --locked python scripts/waltzer_weight_budget.py "$snapshot" --score \
  --formats fp16 int8 int6 int4 table8-rest4 lookup4 lookup4-hot
```

The first command measures raw and gzipped weight buffers only. The second decodes each payload from the same FP16 starting values and scores 512 passages and 384 recall prompts on CUDA. Prefer lower `suffix_nll` and more `complete_items` before the first mistake. Compressed bytes exclude tokenizer, headers, optimizer and caches. They do not measure VRAM or inference speed.

Most groups share one FP16 peak per 64 weights (`int4-g32` uses 32). `table8-rest4` keeps the tied embedding at eight bits. `lookup4` uses 16 values per large matrix and leaves small tensors in FP16. `lookup4-hot` also keeps the 4,096 most frequent token vectors at eight bits. It reconstructs training draws and needs the original packs, checkpoint cursor and CUDA even for sizing.

## Confirm grammatical preferences after selection

Run [BLiMP](https://aclanthology.org/2020.tacl-1.25/) (Warstadt et al., CC BY 4.0) only on selected checkpoints. **There is no development mode.**

```sh
curl -fL https://raw.githubusercontent.com/alexwarstadt/blimp/3e56b06fcabca9b30822fc66435fca6b1aa40bb1/BLiMP.zip -o "$lab/BLiMP.zip"
uv run --locked python -m pretraining.grammar "$snapshot"
```

`grammar-final-STEP.npz` stores all 67,000 pairs in good/bad column order. Match by `paradigm` and `row`. The grammatical sentence must have lower summed loss, without length normalization, conditioned on one end-of-document token. Ties fail.
