# Waltzer

![Waltzer fairground badge](./waltzer-logo.svg)

Waltzer is a small looped language model. Pretrain it on ordinary text, then
fine-tune the base model on synthetic tool calls to propose a call and write
an answer from its simulated result. Neither the dashboard nor the model executes
a generated call. Use `waltzer` locally or [train on a Vast.ai GPU](#train-on-a-vastai-gpu)
with `waltzer-remote`. You can also [train one model across several GPUs](#train-one-model-across-several-gpus).
Run commands from the workspace root.

| Candidate | Parameters | How it predicts the next token |
| --- | ---: | --- |
| `read-base` | 53,678,525 | Scores the 32K vocabulary with the input embedding table. |
| `read-copy` | 53,744,638 | Adds a learned choice to copy a token from the preceding text. |

Both use [two passes through the same eight blocks](#block-schedule) and
1,024-token contexts. The [experiment log](../../EXPERIMENTS_LOG.md) records
the comparisons and retired variants. The frozen 800-token release below
predates these two candidates. Its exports are not interchangeable with them.

## Install the Turing attention extension

On Linux x86-64 with Python 3.14, `uv sync` installs the SM 7.5 wheel from
`.wheels/` without compiling CUDA. On a fresh checkout, copy the wheel built
from the [pinned fork](https://github.com/williamoverton/flash-attention-2080ti/tree/3b3e89957f702999a8d1759c36be9136066c1d59)
into place before syncing:

```sh
install -Dm644 /path/to/flash_attn-2.7.3-cp314-cp314-linux_x86_64.whl \
  .wheels/flash_attn-2.7.3-cp314-cp314-linux_x86_64.whl
uv sync
```

The wheel is local and not checked into Git. Build it only if you don’t
already have a copy. It targets Python 3.14 and PyTorch 2.15 (`cu132`).

## Prepare waltzer-v1.1-54M-base

The public release is [williamoverton/waltzer-v1-40M-base](https://huggingface.co/williamoverton/waltzer-v1-40M-base).
It uses the final `pretrain-latest.pt` from the main run (update 1,369,797),
exported as FP32 safetensors.

Use that release's bundled code for its ungated weights. The current
[model card](release/README.md), [layer diagram](release/architecture.svg)
and frozen config target the 32K vocabulary and tied weights. Both the badge and diagram ship
with the card so the images work without the project website.
From the workspace root, stage a local bundle without exporting
weights. This reads a complete, atomically saved checkpoint and can run
while training continues:

```sh
uv run --locked python src/waltzer/release/prepare.py \
  --checkpoint trained-models/tool-calling/runs/waltzer-v1.1-54m/pretrain-best.pt \
  --output trained-models/releases/waltzer-v1.1-54M-base-prep
```

Once you've selected the release checkpoint, rerun with that checkpoint,
`--include-weights`, and a new output directory. This exports FP32
`model.safetensors` and adds the chosen checkpoint's stats to the staged
card. The assembler copies the exact tokenizer and inference source; it
does not mutate the training run or upload anything. Publish the completed
output directory, not the source `release/` directory.

To make a local INT8 comparison bundle, add `--int8` alongside
`--include-weights` and use a separate output directory. It stores matrix and
convolution weights as signed INT8 with one scale per output row. The same
generation command loads either bundle. INT8 reduces weight storage but
dequantizes one layer at a time for CUDA inference; it does not use INT8
compute kernels.

To export for local CUDA FP16 inference, add `--fp16` alongside
`--include-weights` and use a separate output directory. `generate.py` loads
the FP16 weights directly and runs without autocast. FP32 and INT8 bundles
use FP16 autocast. Sampling uses FP32 for every format.

The generator and training previews process the prompt once. Each subsequent
token reuses attention and convolution history, separate for each loop pass.
The first token streams immediately after prompt processing. The first
incremental step warms up the CUDA stream, then a CUDA Graph replays the
forward pass and sampling together. The CPU reads up to eight IDs at a time
and discards anything after a stop token. A Triton kernel combines branch
RMSNorm, sigmoid gating and residual addition for single-token decoding.
Reported speed includes warm-up and capture.

### Try v1.1 with WebGPU during training

From the workspace root, pack an atomically saved checkpoint into one local
file for the WillThen `/projects/waltzer-v1.1` playground:

```sh
uv run --locked python src/waltzer/release/export_webgpu.py \
  trained-models/tool-calling/runs/waltzer-v1.1-54m/pretrain-best.pt \
  trained-models/releases/waltzer-v1.1-54M-base-preview.waltzer
uv run --locked python src/waltzer/release/quantize_webgpu.py \
  trained-models/releases/waltzer-v1.1-54M-base-preview.waltzer \
  trained-models/releases/waltzer-v1.1-54M-base-int8.waltzer
```

The 46M browser decoder cannot read this format. Before replacing the demo,
update the decoder for 32,768 logits, leading-space tokenization and tied
weights. The output projection reads the token embedding table plus `prediction.bias`.
The version 2 weight format also requires QK RMSNorm, interleaved RoPE and
cross-loop attention as described under [Block schedule](#block-schedule).
The browser downloads the step, tokenizer and weights, not the optimizer or
training data. Each group of 64 weights shares one FP32 absolute maximum.
The shader rescales the signed bytes on load and computes in FP32.
Quantization is lossy and does not change the checkpoint. Compare warm runs with the
same prompt and budget. The GPU samples up to eight tokens per readback.

### Portable ONNX export

For browser inference, `release/export_onnx.py` turns a local FP32 release
bundle into an ONNX graph and the matching tokenizer assets. Install `onnx`
and `onnxruntime` for export and numerical verification:

```sh
uv run --locked --with onnx --with onnxruntime python src/waltzer/release/export_onnx.py \
  trained-models/releases/waltzer-v1.1-54M-base \
  trained-models/releases/waltzer-v1.1-54M-base-browser --verify
```

The ONNX graph stores weights in FP16 and computes in FP32. It returns only
the last position's logits plus attention keys and values and short-convolution
state. The browser feeds the whole prompt once, then passes one token and the
previous state per step. This does not change the safetensors release or trainer.
The browser still enforces the 800-token context.
`--verify` checks ONNX prefill and incremental logits against full-prefix PyTorch.
When refreshing a demo, replace `model.onnx` and `model.json` together.

To plot validation from a completed evaluation, set `STEP` to that update:

```sh
python src/waltzer/release/plot_validation.py \
  trained-models/tool-calling/runs/waltzer-v1.1-54m \
  --through-step "$STEP" > validation-loss.svg
```

## Pretrain on text

Prepare a frozen local bundle once. The ZIM reader needs `libzim` only during
preparation; use local article Parquet (`id`, `title`, `text`) to skip that
dependency. The Q&A reader accepts gzip JSONL shards from the linked
[Stack Exchange dataset](https://huggingface.co/datasets/flax-sentence-embeddings/stackexchange_title_best_voted_answer_jsonl).
The downloaded snapshot is revision `88957a0e825f49aeb2a7bfd828cb46b79010b286`.

### Train the vocabulary and repack the corpus

The frozen inputs in `/mnt/StorageBox/datasets` are:
`pretrain-wiki-qa-8k-ctx1024` for Wikipedia and Q&A,
`pretrain-fineweb-8k-ctx1024` for [FineWeb `sample-10BT`](https://huggingface.co/datasets/HuggingFaceFW/fineweb/viewer/sample-10BT),
`pretrain-fineweb-edu-8k-ctx1024` for
[FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/tree/87f09149ef4734204d70ed1d046ddc9ca3f2b8f9),
`pretrain-arxiv-8k-ctx1024` for [arXiv Papers](https://huggingface.co/datasets/common-pile/arxiv_papers),
`pretrain-youtube-8k-ctx1024` for [YouTube Commons](https://huggingface.co/datasets/common-pile/youtube),
`pretrain-primeintellect-math-8k-ctx1024` for
[PrimeIntellect Verifiable Math Problems](https://huggingface.co/datasets/PrimeIntellect/verifiable-math-problems/tree/2ad7c92aaa5efa5a4a8c74e43d57b432529f339b),
and `pretrain-swallow-math-8k-ctx1024` for
[SwallowMath](https://huggingface.co/datasets/tokyotech-llm/swallow-math/tree/014870710de3c5c70e75a61f7c4946185799f958)
(Llama 3.3 Community License and Common Crawl terms). All seven inputs
use the same 8K tokenizer. FineWeb and
FineWeb-Edu are sampled separately and were not deduplicated against each
other. The PrimeIntellect bundle uses the full snapshot, including its Orca
Math examples.

Run these once from the workspace root if the 32K tokenizer and packs do
not already exist. The second command requires `g++` with C++20 support.

```sh
uv run --locked python -m pretraining.train_tokenizer
uv run --locked python -m pretraining.repack
```

The first command learns byte-pair merges from 8,000 four-row excerpts
(32,768,000 source IDs). It spreads them across each training split in the
same proportions as training updates. Only after saving the tokenizer does
it measure compression on validation text. Words can absorb one preceding
ASCII space. Each digit remains a separate chunk.

The second command converts **all** frozen training and validation streams,
not just the excerpts. It checks input hashes, removes row overlap and
preserves document boundaries. Each `-32k-ctx1024` directory appears only
after all its shards are written. Rerun to skip completed packs. The original
`-8k-ctx1024` packs are unchanged.

Alternatively, to rebuild only Wikipedia/Q&A from raw files into a new directory:

```sh
uv run --with libzim==4.1.0 waltzer prepare-pretrain \
  --wikipedia /mnt/StorageBox/project-nomad/storage/zim/wikipedia_en_all_maxi_2026-02.zim \
  --qa /mnt/StorageBox/datasets/stackexchange-title-best-voted-answer \
  --tokenizer trained-models/tokenizers/waltzer-v1.1-32k.json \
  --output-dir /mnt/StorageBox/datasets/pretrain-wiki-qa-32k-ctx1024
```

### Launch pretraining

```sh
uv run --locked waltzer pretrain
```

Run from the workspace root. `PretrainConfig` in
[`pretraining/config.py`](src/pretraining/config.py) selects the prepared bundles
(`data_dir`, `fineweb_dir`, `fineweb_edu_dir`, `arxiv_dir`, `youtube_dir`,
`primeintellect_math_dir`, and `swallow_math_dir`),
the run directory, and launch behavior.
`pretrain` takes no training arguments.
Set `PretrainConfig.model_name` to `read-base` (default) or `read-copy`.
Each starts from scratch in `trained-models/waltzer/runs/<model_name>` and
resumes there. The local preset uses two 1,024-token sequences per update.
Keep the batch size fixed: it determines which rows come next.

Pretraining enables expandable CUDA memory segments by default. Set
`PYTORCH_ALLOC_CONF` or `PYTORCH_CUDA_ALLOC_CONF` to override the allocator.

Pretraining captures the fixed-shape forward, loss, and scaled backward pass
once per worker. Optimizer updates, loss scale updates, and overflow retries
remain outside the CUDA Graph.

`PretrainSettings.model` selects the architecture for pretraining. Its
`ModelConfig.context_length` sets the model's input limit. The default bundle
stores 1,024 targets per row (1,025 IDs for shifted inputs and targets).
Both candidates use all 1,024 positions without repacking. Smaller
contexts use complete, non-overlapping windows, such as two at 512 or four at 256.
To train with a context longer than the stored windows, select or prepare a
wider bundle.

Preparation splits documents before packing. Omit `--windows-per-source`
to prepare all training windows, or set it to cap each source. Preparation
stores up to 1,024 validation windows per source. Each preparation uses a new directory; a
running job never picks up additional shards.
Preparation parses and tokenizes in worker processes, using all available
logical CPUs by default. Use `--workers N` to leave CPU capacity for other jobs.
It prints per-source window counts while it runs.

During pretraining, fetched Wikipedia training windows are filtered for
complete numeric citation markers such as `[72][73]`. This does not rewrite
the bundle or reset the checkpoint. A marker split across windows is not
removed; legitimate text like `[72]` is indistinguishable from a citation.
Q&A and held-out validation windows are unchanged. Shortened windows keep
their original tensor shape, but padding is excluded from the loss. The
learning-rate schedule uses the original window size. The token counter
and training throughput count only targets that actually contribute to loss.

Startup checks the manifest, tokenizer hash, and shard paths and sizes. It
does not scan shard contents by default. Set `PretrainConfig.verify_shards`
to `True` to read every shard and check its SHA-256 and token ID range. Otherwise,
same-size shard changes aren't detected at startup.

### Track training progress

Open **Training Progress** to see total tokens and training tokens/s over
active time. The tab appears after the first token report. **Rates** plots
learning rate and tokens/s by update. Press **R** to narrow the range.
Counts include repeated exposures, not just unique tokens. The clock
updates with each report and excludes time stopped. Older reports without
timestamps use estimated durations.

The 100M, 500M, 1B and 5B estimates use recent progress including validation
and checkpoint time. They are not stop conditions.

### Train on a Vast.ai GPU

Run the controller on a Linux workstation with the workspace synced, an
active systemd user manager, OpenSSH and the authenticated `vastai` CLI.
Register your normal SSH public key on Vast. Keep the workstation awake
and online: it owns billing, checkpoints and recovery. Closing a monitor
is safe. Closing the controller terminates the run.

The default data is the private, content-addressed 32K/1024 pack in
`waltzer-pretraining` (114.66 GB). A new controller needs a Cloudflare
[Object Read & Write key](https://developers.cloudflare.com/r2/api/tokens/)
restricted to that bucket. With the single-account `cf` CLI logged in, run
`uv run --locked waltzer-remote configure` once and enter the two S3 fields
at the hidden prompts. The key stays in `$XDG_CONFIG_HOME/waltzer/r2.json`
(default `~/.config/waltzer/r2.json`, mode 0600). Neither account key, the
Git checkout nor a private SSH key goes to the GPU. The host **can** read
the staged corpus and model. Use only data allowed on a third-party host.

Search first. `offers` cannot rent. Choose exactly one market on both
`offers` and `run`: `--bid` sets the interruptible GPU price per hour;
`--on-demand` pays the advertised rate and avoids being outbid. Neither
protects against a lost network connection. The hourly cap includes disk.
Check both transfer fees in USD per GB. These prices are examples.

```sh
uv run --locked waltzer-remote offers --gpu 'RTX 5090' --bid 0.40 --max-hourly 0.50
uv run --locked waltzer-remote offers --gpu 'RTX 5090' --on-demand --max-hourly 0.65 \
  --max-download 0.003 --max-upload 0.006
```

**Paid operation:** `run --yes` rents a verified UK/EU machine. It never
switches markets, including on replacement. Use a distinct name per run.
This example allows at most one replacement within the **same** three-hour lease:

```sh
uv run --locked waltzer-remote run base-01 --model read-base \
  --gpu 'RTX 5090' --bid 0.40 --max-hourly 0.50 \
  --minutes 180 --budget 4 --replacements 1 --yes
```

For on-demand instead, replace `--bid 0.40 --max-hourly 0.50` with
`--on-demand --max-hourly 0.65 --max-download 0.003 --max-upload 0.006`.
Changing market on a new lease with `--resume` does not change the training recipe.

The controller reserves the full hourly cap plus setup, data and checkpoint
transfers at the specified limits (`--max-download 0.002`, `--max-upload 0.01`
by default). `--budget` is a conservative planning limit in USD, **not a
provider billing guarantee**. It doesn't meter unrelated traffic, R2 storage
or fees while the workstation cannot reach Vast. Use Vast's billing controls
too. Reserve enough disk and transfer budget for the whole pack on each
rental. The default disk is 180 GB. A replacement uses the remaining time
on the original lease, not a new clock.

**Training starts during the download.** The controller checks the pack
manifests and object sizes before renting. The host installs the locked
runtime, restores any checkpoint, and verifies the tokenizers, manifests
and fixed validation set. It needs just one verified training shard from
each of the eight sources to begin. That's about 1.1 GB of data for the
current pack, plus any checkpoint. More files can arrive during startup.

Each host shuffles its own download order. The trainer keeps the same
source proportions and samples uniformly, with replacement, from that
source's available windows. More windows join the pool after their files
pass size and SHA-256 checks. Early arrivals get more chances to be sampled.
Two workers won't see identical text, even with the same model seed.
Local pretraining still uses repeatable, shuffled epochs over the full pack.

A temporary connection or server error opening an R2 download gets two
more attempts on the same host. A partial file, invalid credentials or a
checksum mismatch still stops the run. Uploads are never replayed.

The remote recipe uses four rows per update, fused AdamW and BF16 on a
single modern GPU. It warms up to `6e-4` over 4M positions and holds there.
This is an early-learning candidate, not a proven long-run optimum. It
reports every 100 updates, validates 60 rows per source after update 1
and every 5,000, and skips text previews. Training has no implicit update
limit. For a bounded experiment only, add `--until-step` with a positive
multiple of 100 or 1. The lease clock includes setup. The controller requests
Stop six minutes before the deadline (half the lease for leases shorter than
12 minutes) to allow an upload already in progress and the final save to finish.
Slow transfers can still hit the hard deadline.

From a second terminal:

```sh
uv run --locked waltzer-remote watch base-01
uv run --locked waltzer-remote stop base-01
```

`watch` reads the controller's live SQLite history and log under
`trained-models/waltzer/remote/base-01/`. **Q** detaches only. `stop` or
Ctrl+C in the controller requests a final checkpoint. Wait for confirmation
that the instance was destroyed. A separate user service watches the
controller PID and deadline. After a crash, if a lease receipt remains,
use `uv run --locked waltzer-remote cleanup base-01 --yes` on the original
workstation. It checks the exact rental label and refuses an active local run.
If the workstation goes offline, verify the contract in Vast directly.

Local GPU saves run every 2,500 updates and on improvements. After update 1
and every 12,500 updates (about 51M positions), the worker pins the saved files
and uploads them in the background. Training and the dashboard keep moving.
If an upload takes longer than the entire interval, the next publication
waits for it. Stop also waits for outstanding work and publishes the final save.

Only a complete latest checkpoint, any changed best weights and a matching
SQLite snapshot move `runs/base-01/current.json`. Look for **R2 committed**
in the log. Later steps on the dashboard are provisional. An abrupt loss rolls back
to that committed step, including charts, optimizer, model RNGs, learning
rate and position in the source schedule. A replacement draws fresh rows:
there's no record of which individual windows have already been seen.
`--replacements` defaults to zero. Replacements require another eligible
machine, enough reserved funds and confirmed removal of the previous one.
Training or storage errors do not authorize another rental.

To continue later, repeat the original `run` command with `--resume` and
a **new** lease allowance. The model, pack, source mix and training settings
must match. The controller claims the run name before renting, so if no offer
was available after that point, use `--resume` even at update zero.
To restore files without renting, use:

```sh
uv run --locked waltzer-remote fetch base-01 --history-only
uv run --locked waltzer-remote fetch base-01
```

The second command also downloads the hashed latest and best checkpoints
and prints their local paths. It never loads remote model files into Python.

### Train one model across several GPUs

`fleet` trains **one candidate** across GPU machines, not Base and Copy
together. Each rented GPU gets its own trainer, four-row batches and AdamW
optimizer. Trainers on one machine read the same growing pool of verified
shards but draw their own samples. There’s no per-update network traffic
between GPUs. Use the same workstation and bucket setup as for `run`.

Start with a read-only search. Both commands below require verified UK/EU
hosts with CUDA 13.2 or newer, native BF16 and at least 16 GB per card.
`fleet-offers` ranks whole machines by advertised TFLOPS per dollar including
disk, with a slight UK preference. It doesn’t measure throughput or price
in transfer fees.

```sh
uv run --locked waltzer-remote fleet-offers --on-demand --max-hourly 0.45 \
  --min-gpus 1 --max-gpus 2 --max-download 0.003 --max-upload 0.006
```

**Paid example:** rent two distinct machines. This uses every GPU on both
contracts, between two and four replicas in total. `--max-hourly` and
`--disk-gb` apply **per machine**. `--budget` and `--minutes` cover the
**whole fleet**, including startup, transfers and any replacements. As for
`run`, the budget is a conservative reservation, not a provider billing limit.

```sh
uv run --locked waltzer-remote fleet fleet-base --model read-base \
  --hosts 2 --min-gpus 1 --max-gpus 2 --on-demand --max-hourly 0.45 \
  --max-download 0.003 --max-upload 0.006 --sync-steps 500 \
  --minutes 30 --budget 2 --until-step 1500 --yes
```

- For one multi-GPU machine use `--hosts 1 --min-gpus 2`. Use `--gpu` to
  restrict the GPU model, or leave it unset to allow different types.
- To pin machines, pass one `--offer ID` per host from the search. If
  any is unavailable or outside the limits, the controller refuses to
  substitute another. Pinned IDs exclude automatic replacements.
- For interruptible machines replace `--on-demand` in both commands with
  e.g. `--bid 0.30`. In fleet mode this is a ceiling for the **whole host**
  excluding disk. The controller bids $0.001/hour above the higher of the
  advertised minimum and current GPU price. The search includes this increment
  and skips offers that would exceed the bid or hourly cap.
- `--until-step` is an optional research limit **per replica** and must
  end on a merge boundary. The example processes 1,500 × 4 × 1,024 positions
  per GPU. Without a step limit the fleet runs until Stop or a lease or
  spending limit intervenes.

Every `--sync-steps` local updates (default 500), trainers on the same
machine exchange changes in weights through shared disk. With multiple
machines, each GPU also uploads its change to R2 once (about 107 MB).
Each other machine downloads it once, regardless of GPU count. One trainer
per machine averages the changes in rank order. The workstation checks that
the resulting averages match, without relaying the weights. Each GPU then
applies the same [DiLoCo](https://arxiv.org/html/2311.08105) momentum update.
The slowest machine sets the pace. More machines also mean more transfers
per round, so compare wall time and bandwidth costs before scaling up.

Use `waltzer-remote watch fleet-base` and `waltzer-remote stop fleet-base`
from another terminal. The dashboard counts scored tokens across all
replicas. Updates and learning-rate warmup advance at the **per-GPU** rate.
Fleet tokens/s includes synchronization, validation and waits between
reports. Validation uses the first replica's fixed held-out samples, once
at the first merge, then every 5,000 local updates rounded up to a complete
round, and when stopping. Compare time and cost to reach the same validation
loss, not just total tokens/s.

Stop finishes the current round. The first merge, each 12,500 updates
rounded up to a round and the final merge publish the shared history,
each GPU's own latest checkpoint and any new best weights. The
`pretrain-latest.pt` file is replica zero; `replica-1.pt` and higher
hold the other optimizers. Each also contains the shared model and
outer momentum. Use `pretrain-best.pt` for export.

After an interruption, all replicas resume at the same complete R2
generation. `--replacements N` allows up to N new contracts for lost
machines, each with the same number of GPUs as the machine it replaces.
Healthy machines keep their downloads. The default is no replacements.
To restart later, add `--resume` and give a new lease allowance. Keep the
model, pack, **total GPU count** and merge interval unchanged. Use the same
`fetch` and `cleanup` commands as for a single trainer.

### Compare architectures

The [experiment log](../../EXPERIMENTS_LOG.md) describes the hypotheses,
controls and results. These commands use the same GPU as pretraining, so stop
the regular trainer first. Only research trials require an explicit stopping
point. Pick a multiple of 500; use a larger target to resume the same trial.

```sh
PYTORCH_ALLOC_CONF=expandable_segments:True uv run --locked python -m pretraining.trial train read-copy --until-step 12000
snapshot=trained-models/waltzer-rd-20261218/read-copy-s42-b2-ctx1024/pretrain-latest.pt
uv run --locked python -m pretraining.trial score "$snapshot"
uv run --locked python -m pretraining.byte_quality "$snapshot"
```

`read-base` and `read-copy` use independent directories. `--schedule-steps`
sets a separate 2% warmup and cosine schedule, not a stopping point. Use
the same schedule, batch and seed on resume. `score` records per-example
measurements, generations and the change in suffix loss when all depth
preferences are set to zero. The later examples also use preserved
800-token research snapshots. Reserve `--final` for an unused split
after choosing the candidates.

For an independent check of concept knowledge and box tracking, download
only the public COMPS and regular entity-tracking records from the
[BabyLM 2026 evaluation data](https://huggingface.co/datasets/BabyLM-community/BabyLM-2026-Strict-Evals).
The diagnostic scores the conditional probability of each completion.
Its grouped subsets are not official leaderboard scores. Use `--final`
only after choosing checkpoints; this switches to different properties
and box scenarios.

```sh
hf download BabyLM-community/BabyLM-2026-Strict-Evals --repo-type dataset \
  --revision 8d52da9424a9ff30b9e8266c4f751aba9c504233 \
  --local-dir trained-models/waltzer-rd-20261218/babylm \
  --include 'evaluation_data/full_eval/comps/*.jsonl' \
  --include 'evaluation_data/full_eval/entity_tracking/regular.jsonl'
uv run --locked python -m pretraining.knowledge "$snapshot"
```

#### Can Waltzer use a science passage to answer the right question?

Use the 32K tokenizer and [AllenAI's SciQ](https://huggingface.co/datasets/allenai/sciq)
(CC BY-NC 3.0). This is a local reading diagnostic, not a leaderboard score.
Download only validation for development:

```sh
lab=trained-models/waltzer-rd-20261218
hf download allenai/sciq data/validation-00000-of-00001.parquet --repo-type dataset \
  --revision 2c94ad3e1aafab77146f384e23536f97a4849815 --local-dir "$lab/sciq"
uv run --locked python -m pretraining.science "$lab/read-base-s42-b3/snapshot-76000.pt"
```

The model scores four completions by summed log probability. `full`,
`question` and `passage` compare both inputs against either alone. A positive
margin means the correct completion beat every alternative. `group`
records whether the answer was the only option mentioned in the passage,
one of several, or absent. Rows need a passage and four distinct answers.

The second check puts **two** passages together, with a different answer
in each. Both answers have the same token count. Ask each question separately,
then reverse the passages. Group by the two row IDs in `science-validation-STEP.json`.
Count a pair only when both questions have positive margins in both orders
(`forward`, `backward`). Compare to the same two choices with no passages
(`pair-question`). Reserve the `test` file and `--final` for frozen candidates.

#### Can it continue a list or recall one it saw earlier?

These are different tasks. Use a frozen 32K trial and leave `--final` for
the two chosen checkpoints.

```sh
snapshot=trained-models/waltzer-rd-20261218/read-base-s42-b3/snapshot-76000.pt
uv run --locked python -m pretraining.categories "$snapshot"
uv run --locked python -m pretraining.induction "$snapshot"
```

`categories` samples four times per heading, first encoding the entire
prompt and then allowing the last space to be part of the first new word.
Both versions show exactly the same text, ending in `- `.
`categories-periodic-STEP.json` stores every continuation. Count complete,
fresh, on-topic items up to the first error, not just lines starting with a
hyphen. Separately, `matches` counts how many of 48 unseen example items
are more likely under the right prompt than under any of the seven others.
Those items are never shown to the sampler.

`induction` presents two arbitrary lists and then repeats the beginning of
one. It tests distinct beginnings, ambiguous beginnings and a paragraph
between the lists and the recall prompt. `induction-periodic-STEP.json`
counts items through their newline, stopping at the first wrong greedy
token. Predictions after an error have been given the right prefix and
do not count. Compare the two requests within each `group`.

For a controlled learning experiment, compare two temporary copies of
that base on [Princeton WordNet 3.0](https://wordnet.princeton.edu/).
One sees seven members of a category, the other sees the same lines
redistributed across headings. Neither sees the development items.

```sh
lab=trained-models/waltzer-rd-20261218
curl -fL https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/wordnet.zip -o "$lab/wordnet.zip"
for condition in related shuffled; do
  uv run --locked python scripts/waltzer_assistant/list_transfer.py "$snapshot" "$condition" --steps 192
done
```

The script uses plain text, not chat framing. Check `line_sha256` and
`targets` match across the two reports before comparing their generations,
item rankings and ordinary passage loss. These copies are discarded.

#### How much context helps?

For a separate long-range check, run:

```sh
uv run --locked python -m pretraining.distant_context trained-models/waltzer-rd-20261218/read-base-s42-b3/snapshot-12000.pt
```

It scores the last 64 tokens of 192 continuous 640-token passages. Replace
the prefix with text from the same source, leaving 32, 192 or 384 preceding
tokens intact. Also remove the prefix entirely at the 384-token distance.
A higher loss on unrelated text alone could mean the splice was confusing.
Check whether the full text also beats the shorter version. `kind` in the
saved arrays marks whether the next ID appeared earlier with the true
prefix (1), with the most distant swap (2), both (3) or neither (0).
`--final` uses a separate set of passages.

For human-selected story endings, use [Paperno et al.'s LAMBADA
dataset](https://aclanthology.org/P16-1144/) ([archive](https://zenodo.org/records/2630551),
CC BY 4.0). Use the original lowercase development and test files, not
the detokenized version. The scorer verifies the files before use.

```sh
lab=trained-models/waltzer-rd-20261218
mkdir -p "$lab/lambada"
curl -fL 'https://zenodo.org/records/2630551/files/lambada-dataset.tar.gz?download=1' |
  tar -xz -C "$lab/lambada" lambada_development_plain_text.txt lambada_test_plain_text.txt
uv run --locked python -m pretraining.narrative "$lab/read-base-s42-b3/snapshot-76000.pt"
```

The three score columns use the full story, just the last 12 whitespace
fields before the answer, and the full story with earlier fields shuffled
except the opening field. The shuffled control retains the answer if it
appears earlier. `bucket` distinguishes absent (0), earlier only (1), and
recent (2) target words. `nll` sums loss over the final word, not the
whole story. `hit` requires every target token to be the greedy choice
through the known target length; it does not check the next word boundary.
This is a diagnostic, not an official LAMBADA score. Reserve `--final` for
the chosen snapshots: the test passages come from different novels.

#### Does Waltzer prefer grammatical English?

Use [Warstadt et al.'s BLiMP](https://aclanthology.org/2020.tacl-1.25/)
(CC BY 4.0) **only after selection**. This compares 67,000 English sentence
pairs from the original archive, not the BabyLM evaluation. From the workspace
root, download the pinned ZIP once, then score each chosen frozen 32K checkpoint:

```sh
lab=trained-models/waltzer-rd-20261218
curl -fL https://raw.githubusercontent.com/alexwarstadt/blimp/3e56b06fcabca9b30822fc66435fca6b1aa40bb1/BLiMP.zip -o "$lab/BLiMP.zip"
uv run --locked python -m pretraining.grammar "$lab/read-base-s42-b3/snapshot-76000.pt"
```

The scorer verifies the archive and tokenizer. One `<END_OF_DOCUMENT>` token
provides context for the first token. Only sentence tokens contribute to the
summed negative log likelihood. The grammatical sentence must have a lower
total loss to win; ties fail. `grammar-final-STEP.npz` beside the checkpoint
stores `nll` and `lengths` in good, bad column order, with `paradigm`, original
`row` (pair ID) and `phenomenon`. The scorer refuses to overwrite a result.

### Weight size versus quality

Measure one frozen 32K snapshot at several precisions. The first command
only packs arrays from the file. The second also runs the usual 512
development passages and 384 list recall prompts on CUDA.

```sh
snapshot=trained-models/waltzer-rd-20261218/read-copy-s42-b3/snapshot-76000.pt
uv run --locked python scripts/waltzer_weight_budget.py "$snapshot"
uv run --locked python scripts/waltzer_weight_budget.py "$snapshot" --score --formats fp16 int8 int6 int4 table8-rest4 lookup4 lookup4-hot
```

Each JSON line reports **weight buffers only**, before and after gzip.
It excludes the tokenizer, headers, optimizer and inference cache. Each
group of 64 weights shares an FP16 peak (`int4-g32` uses 32). `table8-rest4`
keeps the shared input/output table at 8 bits and packs the rest at 4.
Smaller `suffix_nll` means better text prediction. `complete_items` counts
correct consecutive list entries before the first mistake, by prompt.

`lookup4` keeps small tensors at FP16 and fits a separate set of 16
values for each large matrix. It stores two indices per byte and one signed
FP16 peak per group. `lookup4-hot` also keeps the 4,096 most frequent token
vectors at 8 bits. That variant needs CUDA and the original training packs
even for sizing: it reconstructs the sampled targets, not validation text.

The experiment unpacks the bytes before evaluating. It measures the quality
cost of storing fewer bits, **not** native low-bit inference speed or VRAM.
It neither modifies the snapshot nor exports a runnable browser model.

### Short conversations and reading reviews

Use a **fresh copy of a base**, not the tool assistant. This teaches short
answers to everyday questions, two-turn conversations, questions about a
paragraph and simple purchase reviews. Training never touches the source
checkpoint. Each update has four replies of each kind.

```sh
lab=trained-models/waltzer-rd-20261218
snapshot="$lab/read-base-s42-b3/snapshot-76000.pt"
uv run --locked python scripts/waltzer_assistant/basic.py "$snapshot" --steps 512
```

`basic-validation-STEP-512.json` saves the generated replies after 200 and
512 updates. Check `exact` (all turns, including a clean stop), `final_exact`
(last turn only) and `margin` (preference for the right answer over a foil
when given the correct history). The second turn uses the model's **own**
first reply for generation. Compare both members of each `(kind, pair)`;
in reviews the same product gets opposite opinions.

Run the same command again with `--reading` to ask the same short questions
with an answer sentence and then with two competing facts in both orders.
It also asks about a second person after the assistant's own first reply.
`reading-validation-STEP-512.json` keeps the two questions, both answers,
clean stops and the final preference. Use `--reading --final` **after**
the chosen copy's primary `--final` evaluation. Neither mode trains.

After selection, load the validated `basic-STEP-512.pt` without further
training. This also checks all 1,000 Amazon examples from [Kotzias (2015),
Sentiment Labelled Sentences](https://doi.org/10.24432/C57604) (UCI, CC BY 4.0).
Each original sentence becomes a review followed by “Did the customer
like their order?” The positive/negative labels serve as yes/no references.

```sh
curl -fL 'https://archive.ics.uci.edu/static/public/331/sentiment+labelled+sentences.zip' -o "$lab/sentiment-uci.zip"
uv run --locked python scripts/waltzer_assistant/basic.py "$snapshot" --steps 512 --final
```

For the final reading check, download the pinned [Stanford CoQA validation
set](https://stanfordnlp.github.io/coqa/). The first two questions must
have different short answers present in their marked evidence. Ask both
with the whole story, only the evidence, or no story. Score both answers
with the assistant's own first reply in the conversation. This is a small
transfer check against a single reference, **not** the CoQA leaderboard
metric. Keep passages and generated reports local.

```sh
hf download --repo-type dataset stanfordnlp/coqa data/validation-00000-of-00001.parquet \
  --revision 0d9e9952f1ef6e5415492d3d84b5873259137e3c --local-dir "$lab/coqa"
uv run --locked python scripts/waltzer_assistant/basic.py "$snapshot" --steps 512 --reading --final
```

### Exact answers for an app

Can the assistant obey `Answer with either "YES"/"NO" only.` without a
parser fixing its response? After the 512-update `basic.py` comparison
above, run a second, independent assistant on the same base snapshot:

```sh
uv run --locked python scripts/waltzer_assistant/instructions.py "$snapshot" --steps 512
```

The new assistant gets the same questions in the same order, but three
quarters of its binary lessons now specify a response format. For example,
a positive review might require `YES`, `yes` or `0`, depending on the
instruction. Ordinary conversation lessons stay unchanged.

`instructions-validation-STEP-512.json` compares both assistants on the
same prompts. For each `upper` prompt:

- `format_ok` requires exactly `YES` or `NO` followed by end of document.
  Extra spaces, punctuation, additional words and an unfinished reply fail.
- `meaning_ok` is a separate diagnostic: the right label or underlying
  yes/no word, allowing differences in case, whitespace and punctuation.
- `exact` requires the **right literal string** and a clean stop.

Check `order` (options reversed), `before` (instruction first), `lower`,
and the digit and letter mappings. The `_order` variants change only
presentation. `_flip` changes which label is correct. No tokens are masked
during generation. `ordinary` records performance without a format request.

Use `--final` only after selection. It reloads both validated assistants
without training, changes the questions, and asks for exact uppercase
labels on all 1,000 UCI Amazon reviews.

### Assistant transfer experiment

Use a separate adaptation directory per frozen trial. The research scripts
read structured v3 examples from `datasets/tool-calling-bundle-v3` and
`datasets/waltzer-stack-exchange`, not their old encoded IDs. From the
workspace root:

```sh
lab=trained-models/waltzer-rd-20261218
uv run --locked python scripts/waltzer_assistant/prepare.py "$lab/assistant-32k" --tokenizer trained-models/tokenizers/waltzer-v1.1-32k.json
uv run --locked python scripts/waltzer_assistant/adapt.py "$lab/read-base-s42-b3/snapshot-76000.pt" "$lab/assistant-32k" "$lab/adapt-read-base-76000" --until-step 1000
```

The bounded probe uses the tool trainer's batch size, learning rate, warmup,
assistant mask and AdamW settings. It adds controlled weather and chat
examples, so it is not a production fine-tune. Repeat the second command
with a larger endpoint to resume. Only use `--confirmation` on a frozen
finalist at its saved endpoint. No predicted calls run. A call is exact
only if greedy decoding matches the reference through `<EXECUTE>`. Answers
receive the supplied reference result. End-to-end credit requires both
the exact call and a reply with the right station, measurement and unit.

`arguments_given_name` tests argument-bearing calls after supplying the
correct name. It includes all delimiters and the stop. The separate
`routing` rows hold station and catalog fixed but change the request.
Given `read_`, the model must pick between two digits. We swap which
description gets each digit and which appears first. Both margins must
be positive to answer both requests correctly. Check literal questions
and paraphrases separately. This tests selection, not free generation.

`catalogs` asks a related question on the bundled multi-tool requests:
given the call marker, would greedy decoding **restricted to the offered
names** pick the correct tool? A positive margin means the right token
won at every branch, including where one name ends and another continues.
`original` and `reversed` give the margins in each catalog order. The
first request is the original. Where possible, the second asks for a
different tool from the same catalog, matched by schema, description and
parameter count, not alias. Require all four margins to be positive for
a reliable switch. This neither chooses whether to call nor supplies any
arguments. Compare with `name_exact` and `call_exact` from free decoding.

`relevance` is also available at **step 0**, before assistant training.
Score each description separately followed by a blank line and the same
request. A positive margin means the request was more likely after the
correct description than after any other. Pair `original` and `alternate`
by `group` (the catalog index). `literal` and `paraphrase` pair two weather
requests per station. This tests text matching without names, syntax or
arguments. It costs a separate sequence per candidate and doesn't test
whether to call a tool.

For a development-only wording check, run `scripts/waltzer_assistant/rephrase.py`
with the same three paths as `adapt.py`. This compares five wordings at
each station while holding the catalog, requested reading and result fixed.
No training or tool execution is involved.

### Can the model use a familiar toolbox?

From the workspace root, after the assistant reaches a saved evaluation:

```sh
uv run --locked python scripts/waltzer_assistant/toolbox.py "$lab/read-base-s42-b3/snapshot-76000.pt" "$lab/assistant-32k" "$lab/adapt-read-base-76000"
```

This tests four familiar weather tools on 24 new stations. Change the
wording, correct a station or requested measurement, and reverse the catalog.
Compare `call_exact` (free choice through the execute marker) with
`legal_call` (force the call marker and constrain the name to the four
offered, but not the argument). Neither dispatches a call. Check
`false_call` separately on requests to abstain, unsupported readings and
direct answers. `results` uses two conflicting observations per station
with the reference call, as in the general assistant evaluation.

The development report also replays the saved sampler cursor. `low_exposure`
uses only undrawn requests for declarations that occurred in at least four
distinct drawn rows, with at least one new argument value. This measures
transfer within the training distribution, not generalization to new
schemas. Do not reuse the sample after further training. Reports are
`toolbox-validation-STEP.json` in the adaptation directory. Only run
`--confirmation` after the ordinary confirmation evaluation on a frozen
candidate. It uses new stations and wording, without the low-exposure sample.

### Assistant wire-format controls

Two separate adaptation controls use `prepare.py --variant spaced` or
`--variant rebind`. Use a **fresh** data directory and adaptation directory
for each. `spaced` prefixes each argument with one wire-format space so the
first token can match words inside the user's question. Remove exactly one
space to recover the payload, never strip arbitrary whitespace. `rebind`
instead changes about half the training weather catalogs to interchangeable
names, preserving description-to-call assignments for both observations.
Neither changes the model or the standard comparison. Compare exact calls
and replies, not byte-normalized loss between different wire formats.

The score JSON groups matched language examples under `transfer`. Each pair
has two prompts and two possible continuations. `correct_shift` counts pairs
where changing the prompt moves the relative likelihood in the intended
direction. `both_correct` requires the preferred answer to flip correctly,
a higher bar. Compare within categories and read the cases. Reused sentence
patterns make these diagnostics, not independent benchmark questions.

### Does a short change in the pretraining mix help?

Branch twice from the same frozen finalist checkpoint. Keep the ordinary
schedule for `control`. For `problems`, replace 10 percentage points of
general web text with Q&A and 10 points of video transcripts with equal
shares of the two math sources. Wikipedia stays at 15%. The other 80% of
updates use the exact same windows at the same steps.

```sh
lab=trained-models/waltzer-rd-20261218
snapshot="$lab/read-base-s42-b3/snapshot-42000.pt"
for arm in control problems; do
  out="$lab/mix-$arm-s42-b3"
  uv run --locked python scripts/waltzer_assistant/mix.py "$snapshot" "$arm" "$out" --steps 4000
  uv run --locked python -m pretraining.trial score "$out/snapshot-46000.pt"
  uv run --locked python -m pretraining.knowledge "$out/snapshot-46000.pt"
  uv run --locked python scripts/waltzer_assistant/adapt.py "$out/snapshot-46000.pt" "$lab/assistant-32k" "$lab/adapt-mix-$arm-46000" --until-step 1500
done
```

Use new output directories and the same positive multiple of 1,000 updates
for both arms. The example assumes the 32K assistant corpus is prepared.
Both copies start fresh AdamW optimizers with the same short schedule.
The output weights are for evaluation and assistant adaptation, **not**
resuming a regular pretraining run. `report.json` records the source
counts, row-plan hash and validation losses on the original mix. Compare
the two branches with each other, not with an uninterrupted run. A lower
loss on the oversampled sources alone doesn't establish better reasoning.

### Can the model track who has what?

Start two independent, in-memory adaptations of the same frozen 32K base.
Each short scene has two people and two objects. Swap who holds which
object and ask about each person. `paired` presents the four versions in
one update. `shuffled` spreads the same examples across updates, with
identical exposure by the midpoint and end.

```sh
lab=trained-models/waltzer-rd-20261218
snapshot="$lab/read-base-s42-b3/snapshot-76000.pt"
uv run --locked python scripts/waltzer_assistant/bindings.py "$snapshot" paired --steps 512
uv run --locked python scripts/waltzer_assistant/bindings.py "$snapshot" shuffled --steps 512
```

Use a positive even step count. The scripts write `bindings-{order}-{steps}.json`
beside the snapshot and never save adapted weights. `margin` is the logit
of the correct object minus the other object's logit. Check whether **all
four** margins for a scene are positive. `hit` is stricter: the model must
prefer the answer over every other vocabulary item. Compare unfamiliar
names and objects, reworded statements and questions, longer gaps, and
keeping versus trading possessions. The last two distinguish remembering
the original association from updating it. The same reports include
`context_pairs` and `transfer` from the regular development prompts. Check
these for transfer outside the exercise before inferring a broader gain.

For a separate curriculum comparison, append `--varied` to the `shuffled`
command. This keeps the people, objects and row order but also varies the
sentence and question, and teaches some single trades and keeps. Its
`bindings-shuffled-varied-512.json` includes the same six checks plus
untrained synonyms and all four two-event sequences. Getting **both**
“trade, then keep” and “trade, then trade” right rules out relying on the
first event alone. This intervention changes several training features
together and uses more input tokens, not more supervised answers.

To isolate teaching order from the mix of examples, repeat the exercise
with `staged --steps 1024` and `mixed --steps 1024` (no `--varied`).
Both include exactly the plain and varied 512-update datasets above.
`staged` teaches retrieval first, then variations on the same scenes;
`mixed` shuffles all rows together. Compare at the **end**: halfway through,
only the staged run has seen all the plain examples.

### Does it know where an object ended up?

Use the [Drożdż and Heilbron narrative study](https://aclanthology.org/2026.emnlp-main.2231/)
as a diagnostic, not as training data. The commands below fetch the authors'
public Pythia prompts and MIT license at a pinned revision, not model weights
or executable code. `locations.py` checks each CSV against its SHA256.

```sh
lab=trained-models/waltzer-rd-20261218
data="$lab/entity-tracking-emnlp"
src=https://raw.githubusercontent.com/karolinadrozdz/entity_tracking_EMNLP/8bd6c7832e6a3caa87727f6c5cae92493593d037
mkdir -p "$data"
curl -fL "$src/LICENSE" -o "$data/LICENSE"
tables="$src/model_results/results_pythia/results_pythia"
curl -fL "${tables}_standard/pythia-70m_implicit.csv" -o "$data/standard.csv"
curl -fL "${tables}_pseudo/pythia-70m_pseudo_implicit.csv" -o "$data/pseudo.csv"
curl -fL "${tables}_improbal/pythia-70m_improbable_implicit.csv" -o "$data/improbable.csv"
snapshot="$lab/read-base-s42-b3/snapshot-76000.pt"
uv run --locked python scripts/waltzer_assistant/locations.py "$snapshot"
```

Append `--adapted "$lab/adapt-read-base-76000"` to score its latest assistant
copy on the same plain stories. No chat wrapper or generation is involved.
Read `locations-<step>.json` beside the weights:

- `ending_margin` compares both full continuations. They change **two**
  locations. `location_margin` isolates just the location the object was
  picked up from. Positive values favour the correct choice.
- `pair` asks about the first and second objects in the **same** story.
  Require both margins positive. `hit` additionally tests whether greedy
  decoding would give every subword of the correct location.
- `swapped_moves` reverses which object goes to which destination in the
  100 two-object stories per file. The introduction, location order and
  questions stay fixed. Require all four answers across both versions.

The paired and swapped questions are local controls, not paper scores.
Compare common, invented and unlikely objects separately. A high score
on one ending per story can reflect recency rather than object tracking.

### Should a proposed station change take effect?

Compare two **in-memory** copies of the 42k `read-copy` model after 6,000
assistant updates on the `spaced` argument format. The commands expect
`assistant-spaced-32k` and `adapt-spaced-read-copy-42000` under the lab
directory. No external tool is called.

```sh
uv run --locked python scripts/waltzer_assistant/corrections.py changes --steps 512
uv run --locked python scripts/waltzer_assistant/corrections.py balanced --steps 512
```

Both see the same station pairs, readings and catalogs in both mention
orders and predict the same number of each argument. `changes` teaches
only confirmed corrections. `balanced` rejects half the suggestions.
Only argument tokens and the execution marker receive loss. The two
exercises use different words, not contradictory labels on identical text.

Read `corrections-<condition>-512/report.json` for before/after margins
on unseen places, negations, reversed roles and two successive proposals.
`margin` compares the correct argument against the best alternative given
the reference tool. `argument` requires that exact argument and stop,
and `call` requires the whole call including the tool name. Check both
decisions for each mention order. Compare `validation-512.json` with the
original assistant's `validation-6000.json` for losses on ordinary usage.

### Does choosing between descriptions help with real tool calls?

`intent.py` takes single-call examples from the assistant experiment's
**training split only**. It pairs different requests from the same catalog,
shows just the two relevant descriptions, and trains on a one-token ` A`
or ` B` answer. Every pair appears with both label assignments and both
display orders. It reserves 128 training schemas for this exercise's
assessment, separate from the standard assistant evaluation.

```sh
lab=trained-models/waltzer-rd-20261218
snapshot="$lab/read-base-s42-b3/snapshot-76000.pt"
uv run --locked python scripts/waltzer_assistant/intent.py "$snapshot" "$lab/assistant-32k" "$lab/choices-read-base-76000" --steps 512
uv run --locked python scripts/waltzer_assistant/adapt.py "$lab/choices-read-base-76000/adapted.pt" "$lab/assistant-32k" "$lab/adapt-intent-read-base-76000" --until-step 1500
```

Read `report.json` beside `adapted.pt` for choice accuracy. To test
transfer, compare the second command with a fresh `adapt.py` run starting
from the **original** snapshot at the same 1,500 assistant updates.
The choice intervention costs additional training time. Neither picking
a letter nor producing valid call syntax establishes that the right tool
was selected.

### Inspect loop behaviour

At each validation, the trainer uses the first fixed batch from each source
and averages the eight sources equally for diagnostics. The training log and
`pretrain-metrics.sqlite3` contain the same `loop 1 …` measurements. For example:

```sh
sqlite3 trained-models/waltzer/runs/read-base/pretrain-metrics.sqlite3 \
  "SELECT name, round(value, 4) FROM metrics WHERE name GLOB 'loop *'
   AND step = (SELECT max(step) FROM metrics WHERE name GLOB 'loop *') ORDER BY name;"
```

- `pass 2 reentry gate` measures the fraction of the previous output kept
  before re-entry normalization. `layer 4 cross-loop gate` and `layer 8
  cross-loop gate` measure the mean weight on pass one's global attention.
- `pass N layer M mixer gate` and `ffn gate` show average residual write
  strengths. Layers are numbered within the core, starting at 1.
- `pass N hidden rms` measures activation size. `cosine 1-2` averages
  the cosine similarity between passes at matching token positions.
  High similarity means similar directions, not necessarily redundant work.

### Slow down overnight

In the pretraining dashboard, press **D** to edit the delay while training
or while idle. Enter seconds (try `0.5`), press **Enter** to apply, or **Esc**
to cancel. Enter `0` to turn it off. Changes take effect without restarting,
including during an existing delay, and last until you close the dashboard.

`PretrainConfig.step_delay_seconds` in [`pretraining/config.py`](src/pretraining/config.py)
sets the initial dashboard value and the headless delay. The default is `0.0`.

The worker idles after each completed optimizer update. Each forward-only
validation batch uses one third of the same live delay. Reported training
tokens/s includes update delays but excludes validation time. Checkpoint
compatibility, learning-rate schedule, and validation cadence in steps are
unchanged. This spaces out GPU work without capping power during individual
batches or slowing previews.

### Run without the dashboard

Set `PretrainConfig.headless` to `True` to start pretraining immediately
without a TTY. `ToolConfig.headless` does the same for `train`.

Metrics, text previews, and errors stream to stderr and are written to the
[training log](#training-logs). Send `SIGTERM` to the training PID printed at
startup (or press Ctrl+C in the foreground) and wait for `Training stopped.`
The worker saves its latest completed update before exiting. A failed run
exits with status 1; a cooperative stop exits with status 0.

### Checkpoints and previews

In Textual, press **S** to start or resume, **X** to stop, or **Q** to stop and
quit. Pretraining uses fused AdamW. Each 1,000-update cycle draws 150 updates
from Wikipedia, 150 from FineWeb-Edu, 287 from FineWeb, 165 from arXiv,
146 from YouTube Commons, 61 from SwallowMath, 36 from Stack Exchange Q&A,
and 5 from PrimeIntellect Math. Each update draws from one source.
Validation reports each source separately and weights the combined loss by
the same mix.
Training runs until you stop it. The learning rate
warms up over 4M target tokens to `3e-4`, then decays to `3e-5` at
`PretrainSettings.pretrain_decay_end_tokens` (200M by default) and stays there. Only
completed updates advance the schedule. Progress reports appear every 100
updates and checkpoints every 200. Validation runs after the first update
and every 500 updates, using 30 batches per source (60 windows). A new best
validation score also saves a checkpoint. Stopping saves the latest completed update.

Each training loss point averages the successful updates since the previous
report. The first update after launch reports immediately, and stopping
reports any partial interval. Skipped FP16 retries do not count.

`pretrain-latest.pt` stores resumable state; `pretrain-best.pt` stores weights
at the best weighted validation loss. To resume pretraining, use the same
bundle manifests, source mix, run directory, model context, batch size, seed,
and learning-rate schedule. Resume checks the model schedule, not just
tensor shapes. It restores AdamW moments, scaler where applicable, RNGs,
data cursor and scored-target counter. Checkpoints without that counter
are for evaluation or weight initialization, not full resume.

To reuse weights without continuing old run state, set `PretrainConfig.init_from`
to the path of a latest or best pretraining checkpoint. The selected
candidate's run directory must not contain checkpoints.

This requires the same tokenizer and model settings, including context.
Step, data cursor, validation history, optimizer state, and scaler start fresh.
Once the new run has a checkpoint, set `PretrainConfig.init_from` back to `None` to resume it.

If the saved source mix differs, start a new run with `PretrainConfig.init_from`
to reuse compatible weights without carrying over the old optimizer or cursor.

On a non-finite training loss, pretraining replays the failed batch before
backpropagation and logs the first non-finite operation it can observe,
including its module and loop pass. It still stops without applying the update.

The **Generated examples** panel samples after the first completed update of
each session and every 500 updates. Press **E** to edit the prompt and
**Enter** to insert a newline. Click **Generate** or press **Tab** then
**Enter** to apply the prompt and request a preview; **Esc** cancels.
The preview shows the prompt in muted text and the continuation in the accent color.
Press **G** to draw a fresh sample without changing the prompt. While training,
requests run at a completed update; while idle, they use the latest checkpoint
without starting training or writing a checkpoint.

Edits last for the dashboard session. `PretrainConfig.sample_prompt` sets the initial
prompt and the headless prompt, without affecting checkpoint compatibility.

Set `PretrainSettings.sample_temperature` for pretraining or
`ToolSettings.sample_temperature` for tool fine-tuning. The default is
`0.9`. Previews and the bundled generator apply a 1.15 repetition penalty
once per distinct token in the last 128 generated tokens, excluding
whitespace-only tokens and control IDs. Prompt tokens do not count.
They keep the 50 highest adjusted logits and sample from the smallest
prefix covering 95% of their probability mass.
Sampling does not affect weight updates or greedy validation.

## Training logs

For both `pretrain` and `train`, each headless launch or dashboard start
opens a new `<run-dir>/training.log` segment. This includes pressing **S**
after **X** (Stop). Launch archives any nonempty previous log as
`training.log.1`, shifting older archives up to `training.log.1000`. The
`.1` archive is the newest and `.1000` is the oldest retained. Stopping or
quitting does not rotate the log.

## Training metric history

Dashboard and headless runs share a SQLite history in the run directory:
`pretrain-metrics.sqlite3` for `pretrain`, and `metrics.sqlite3` for `train`.
The database records finite scalar metrics by step, not text previews or
log messages. On resume it keeps metrics through the restored checkpoint step
and removes later points, which may come from updates that were not saved.
Existing `training.log` files are not imported.

## Prepare the data

Set up the repository environment using the [development guide](../../DEVELOMENT.md).
Run these commands from the workspace root:

```sh
uv run --locked waltzer prepare-data --output-dir datasets/tool-calling-bundle-v3-32k
```

Preparation uses seed 42 by default and refuses an existing output path.
It generates inspectable JSONL from bundled Python simulations under
`structured/`, then uses the Waltzer Base tokenizer to write `train.parquet`
and `validation.parquet`. Each row stores `tokens`, `loss_mask`, and
`schema_id`; the mask selects assistant payloads, not runtime-supplied turn markers.
Keep the splits, tokenizer, and manifest together.

Each schema can define up to ten independent tasks. By default, **each
training task** generates 175 cases with six presentations per case, and
each validation task generates 100 cases with two presentations per case.

`Task.traces` contains alternative conversations. Each presentation picks
one trace, then chooses a wording for each `User` and `Assistant` step.
A `Call` selects an offline simulator by tool ID and emits both the
supervised assistant call and the unsupervised tool result.

```python
traces=(
    (
        User(("How long will a {size} parcel take by {service}?",)),
        Call("estimate_parcel_delivery_days", size="{size}", service="{service}", save_as="eta"),
        Assistant(("Expected delivery: {eta} days.",)),
        User(("And how much would that cost?",)),
        Call("shipping_quote", size="{size}", service="{service}", save_as="fee"),
        Assistant(("The fee is {fee}.",)),
    ),
)
```

With no argument templates, `Call` uses the simulator's case preparation.
Explicit arguments can reference case fields or earlier results. For dict
results, use dotted fields such as `{parcel.service}`. The prompt contains
every tool called by the selected trace and random alternatives up to five
total. All offered tools use the same rendering and shuffle policy.
Set `Schema.offer_all_tools` for conditional workflows where the presence of
a tool would otherwise reveal which branch the assistant should take.

When adding training schemas, use the same catalog and overlapping case
inputs for tasks with different goals. For example, a user might ask to
check availability, preview an action, or perform it for the same item.
Vary tool aliases, argument values, and results. When a later call depends
on a lookup, pass the returned value rather than revealing it in the prompt.
Keep near-duplicates out of the held-out validation split.

Preparation accepts `--base-dir`; training reads `base_dir` from its launch
config. Both default to `trained-models/releases/waltzer-v1.1-54M-base`. Use a
bundle with FP32 weights. The base context determines the row limit: an 800-token model
accepts up to 801 stored IDs, since the last ID is only a target. Overlength
interactions are rejected, not truncated. Use `--seed N` to vary the corpus.
Tool bundle v3 requires a fresh preparation and a new fine-tuning run from
the same Base. Older tool checkpoints use different framing and cannot resume.

### Stack Exchange direct answers

Build the supplement from the same raw question and highly voted answer pairs
used for pretraining. This does not rebuild the tool bundle.

```sh
uv run --locked waltzer prepare-qa \
  --qa /mnt/StorageBox/datasets/stackexchange-title-best-voted-answer \
  --output-dir /mnt/StorageBox/datasets/waltzer-stack-exchange-full-32k
```

Waltzer sees each question as a user message and the answer as an assistant
message. Roughly half of the prompts offer unrelated tools; none of the
answers calls them. Preparation scans every shard and keeps every complete
pair that fits, including repeated questions. Repeated questions stay in the
same split under the pretraining holdout rule. Pairs too long even without
tools are counted in the manifest and skipped rather than truncated. No
missing-context filtering.

## Train in Textual

```sh
uv run --locked waltzer train
```

Edit [`ToolConfig`](src/tool_calling/config.py) to change the launch settings.
By default it uses the v3 tool bundle and the full Stack Exchange supplement
and writes to `trained-models/waltzer-v1.1-54m-with-full-qa`. For a tool-only run, set
`qa_dir = None` and choose a different `run_dir`. Set `headless = True` to
start immediately without the dashboard; SIGINT or SIGTERM saves and stops.

Stack Exchange supplies **5% of sampled rows** in expectation, not 5% of
supervised tokens. Validation uses a fixed sample of 128 rows from the
on-disk Stack Exchange holdout and reports answer loss and first-token
tool-call rate by tool availability. The existing tool validation metrics
are unchanged.

Press **S** to start or resume. Training runs until you press **X** to stop or
**Q** to stop and quit. The dashboard shows completed steps without a total.
Tool fine-tuning uses fused AdamW, batch size 6, and CUDA FP16 autocast with
gradient scaling. The learning rate warms up linearly to `3e-5` on completed
update 200 and then holds. Overflow skips don't advance the schedule. Fresh
runs report held-out loss and tool-choice accuracy at step 0 before updating
any weights. Tune the recipe in [`tool_calling/settings.py`](src/tool_calling/settings.py)
without changing pretraining settings.

The `waltzer train` command enables expandable CUDA memory segments by
default to reduce fragmentation from variable batch lengths. An explicit
`PYTORCH_ALLOC_CONF` or `PYTORCH_CUDA_ALLOC_CONF` overrides the default.

The training split stays on disk. Startup reads the Parquet footer rather
than decoding the training corpus; batches fetch rows through a bounded
row-group cache. The small validation split is loaded into memory. Neither
split is hashed at startup. Existing prepared bundles and checkpoints do
not need to be rebuilt.

Press **D** to edit the live step delay, just as in pretraining. Set
`step_delay_seconds` in `ToolConfig` to change the initial delay in either
launch mode; the default is `0`. The delay applies after completed updates,
and validation forward passes use one third of it. Average update time
includes the update delay. Delay changes are not saved to checkpoints.

The panel below loss shows a fixed simulated Waltzer ticket-booth preview, separate from the
bundled training and validation schemas, after the first completed step of
each session and every 500 steps. **Generated tool call** is the model's proposal.
**Generated answer from supplied reference result** is a separate generation;
it receives a reference call and result even when the proposed call is wrong.
The preview shows the user request, reference call, and receipt on separate
lines instead of repeating the serialized tool catalog. Generated control
markers such as `<EXECUTE>` are displayed, not acted on. Text remains
visible when progress metrics update or training stops.

`training.log` and `checkpoint.pt` live in the run directory. The trainer
checkpoints periodically and saves the latest completed step on Stop or Quit.
A new run loads base weights and starts with fresh AdamW state.
Use the same base bundle, data directories, and run directory to resume.
Adding or removing the Q&A supplement requires a fresh run. Incompatible
checkpoints are never overwritten.

## What the model learns

The model combines causal convolution with local and global attention. During
training, the whole interaction is visible as a causal prefix. The runtime
supplies `<ASSISTANT>` after the user message or tool result to signal that
generation can begin. Next-token loss skips that marker and trains the model
to choose `<TOOL_CALL>` or text; it also supervises the call's `<EXECUTE>` and
the interaction's `<END_OF_DOCUMENT>`. Generation never samples `<ASSISTANT>`.
The validation split holds out schemas, not necessarily operation patterns.
Greedy tool-name accuracy checks the first call's framing and name, not
argument correctness or end-to-end success. `greedy multi-tool name accuracy`
reports the same score on held-out prompts that offered at least two tools.

### Block schedule

`ModelConfig.block_schedule` in [`shared/config.py`](src/shared/config.py)
defines the default architecture for pretraining. Tool fine-tuning reads the
architecture from the selected base release. The default block order is:

| Stage | Block order |
| --- | --- |
| Input · once | Global → Conv-7 → Global |
| Shared core · two passes | Conv-7 → Local-64 → Conv-7 → Global → Conv-7 → Local-128 → Conv-7 → Global |
| Output · once | Conv-7 → Global → Conv-7 |

The model uses a 512-dimensional hidden state, eight attention heads of 64
dimensions each, and a 1,024-dimensional SwiGLU intermediate layer.
The 32,768 × 512 token embedding also scores next-token candidates. Each
token has its own output bias. Both candidates reweight completed pairs of
core blocks after blocks 2, 4, 6 and 8 of each pass. Each token reads the
pass input and that token's earlier updates. Uniform weights leave the
ordinary residual unchanged. The history starts fresh each pass.

`read-copy` adds a 64-dimensional causal pointer. A learned gate allocates
probability to preceding positions including the current input. Repeated
occurrences of the same token add together. A learned sink returns unused
mass to the vocabulary. Use `model.scores(inputs, hidden, selection)` for
partial scoring: `model.logits(hidden)` alone omits this distribution.

Every attention layer normalizes queries and keys with separate RMSNorm
scales shared across heads, then rotates adjacent channel pairs with RoPE
(base 10,000). There is no learned position table. Values are not rotated.

At blocks 7 and 11, pass two uses the same query for two causal reads:
pass one's global keys and values, and pass two's most recent 128 positions
including the current one. Each head learns a blend starting at 50/50.
Gradients flow through both reads. Decoding reuses the first pass's cache
and stores only the local window for the second pass at these blocks.

The first pass takes the input stack's output directly. A learned sigmoid gate
blends that input with the first pass's output for each token before LayerNorm.
The blend starts at about 12% first-pass output. Gradients flow through both passes.

Each mixer and feed-forward branch applies RMSNorm to its input and its update.
A separate sigmoid gate scales each normalized update before the residual addition.
The core shares the mixers and feed-forward layers but learns different gates
for each pass. The 14 distinct blocks run 22 times per forward pass in total.

`Local-64` includes the current token and up to 63 earlier positions.
On the RTX 2080, local attention uses the pinned Turing fork in FP16.
On Ampere and newer GPUs, pretraining uses PyTorch's native windowed
attention and BF16. Global attention uses causal PyTorch SDPA. One matrix
multiply projects queries, keys and values for all heads. Parameters and
optimizer state retain the original per-head order.

Both paths keep FP32 parameters, residuals, convolution gate products,
depthwise convolution and convolution output. The SwiGLU product is clamped
to ±2,048. On Turing the attention output and SwiGLU down projections also
run in FP32 for headroom, with gradient scaling. Native BF16 runs both
projections in BF16 without scaling.
