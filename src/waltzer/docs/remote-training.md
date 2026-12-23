# Pretrain Waltzer v1.1 on Vast.ai

[Waltzer guides](README.md)

Use `run` for [one GPU](#rent-one-gpu) or [several GPUs on one host](#rent-several-gpus-on-one-host) that synchronize every update. Use [fleet](#rent-a-fleet) for independent local updates between merges. Only `run --yes` and `fleet --yes` can rent machines. To retrieve weights without renting, go to [Fetch a checkpoint](#fetch-a-checkpoint).

## Prepare the workstation

Run commands from the workspace root on Linux. Sync the workspace, start a systemd user manager, install OpenSSH, authenticate the `vastai` CLI and register your SSH public key with Vast. **Keep the workstation awake and online.** It runs the controller, manages billing and publishes checkpoints. You can close the dashboard, but closing the controller ends the run.

The default pack uses a 32,768-ID vocabulary and stores 32,768 targets per row. It occupies 114.01 GB in the private `waltzer-pretraining` R2 bucket. Create a Cloudflare [Object Read & Write key](https://developers.cloudflare.com/r2/api/tokens/) restricted to that bucket. Sign in to `cf` with a single account, then enter the two S3 fields at the hidden prompts:

```sh
uv run --locked waltzer-remote configure
```

The controller stores the key in `$XDG_CONFIG_HOME/waltzer/r2.json` (default `~/.config/waltzer/r2.json`, mode 0600). The host gets neither account credentials, a private SSH key nor the checkout. **The host can read the staged data and model.** Use only material allowed on a third-party machine.

## Publish a pack

Skip this step when using the [default pack](../src/pretraining/remote/protocol.py). To upload a new [prepared corpus](data.md#repack-the-streams), point `PretrainConfig` at all seven directories, keep their standard basenames and run with Python 3.14 on the workstation:

```sh
uv run --locked python -m pretraining.remote.publish_pack --yes
```

This writes to private R2 and may incur storage charges. It does **not** rent a GPU. The publisher checks local SHA-256 digests, uploads only missing objects with a content checksum and refuses to replace an object. Rerun the same command after an interruption. Manifests go last. Wait for `Published and verified` before using the final 64-character digest as `--pack-id` with a new run name.

## Choose a context

Waltzer v1.1 uses **8,192 tokens per window**. The default for `run` and `fleet` is one window per GPU. Each 32K row supplies four independent windows without dropping any targets. For a new run on a single GPU, choose the batch before renting:

| GPU | Single-GPU options | Training tokens/s | Peak reserved, including validation |
| --- | --- | ---: | ---: |
| RTX 4090 | `--global-batch 1` (default) | 73,227 | 13.1 GiB |
| RTX 5090 | `--global-batch 2` | 110,562 | 23.3 GiB |

These [short BF16 runs](../../../EXPERIMENTS_LOG.md) used the standard tiled copy head. Throughput excludes setup, validation and saves. Use one window if you want the same run to move between a single 4090 and a single 5090. Batch size is part of the checkpoint recipe.

For other experiments, set `--context-length` on a fresh run. At 16,384 tokens each row supplies two windows, but even one window exhausted a 4090 during validation. Lengths that don't divide 32,768 leave an [unused tail](data.md#repack-the-streams). The rental minimum does not guarantee that a given batch fits.

## Check prices before renting

These searches cannot rent. They show eligible verified UK/EU offers. Prices here are examples, not current quotes.

```sh
uv run --locked waltzer-remote offers --gpu 'RTX 5090' --bid 0.40 --max-hourly 0.50
uv run --locked waltzer-remote offers --gpu 'RTX 5090' --on-demand --max-hourly 0.65 \
  --max-download 0.003 --max-upload 0.006
```

- Choose one market for the search and launch. `--bid` sets an interruptible GPU bid in USD/hour for `run`. `--on-demand` pays the advertised rate and avoids being outbid. Neither prevents network loss. Replacements never switch markets.
- Prices and `--max-hourly` are for the whole host, not per GPU. The hourly cap includes disk (default 180 GB per host). Check transfer charges too: `--max-download` defaults to $0.002/GB inbound and `--max-upload` to $0.01/GB outbound. Allow for the full pack on each rental.
- `--minutes` includes setup and replacements. `--budget` reserves compute and disk at the hourly cap plus setup, data and checkpoint transfers at the specified limits. **This is a planning limit in USD, not a billing guarantee.** Unrelated traffic, R2 storage and fees while Vast is unreachable can fall outside it. Set provider billing controls too.

## Rent one GPU

**Paid:** use a unique run name. This authorizes a three-hour lease with at most one replacement on the same clock.

```sh
uv run --locked waltzer-remote run v11-01 \
  --gpu 'RTX 5090' --global-batch 2 --bid 0.40 --max-hourly 0.50 \
  --minutes 180 --budget 4 --replacements 1 --yes
```

The controller checks manifests and object sizes before renting. The host verifies tokenizers, manifests and validation data, then downloads one random training shard from each source before starting the background queue. A full shard is about 16 MiB. The default pack needs **at most 161 MB of corpus data per host** to start, excluding runtime installation and any checkpoint restore. The rest of the 6,796 training shards can arrive during training. The host still needs room for the full pack.

Each machine shuffles its downloads independently. Trainers keep the source mix fixed and draw uniformly with replacement from each source's available windows. Shards join only after size and SHA-256 checks. Early arrivals get more draws than late ones. Unlike [local pretraining](pretraining.md), the model seed does not reproduce the row sequence.

A temporary R2 connection failure, interrupted read or server error gets two retries. Each retry discards the partial file and starts at byte zero. If a background download still fails in `run`, the worker attempts a final checkpoint before reporting the error. Check the last **R2 committed** update before resuming. Invalid credentials, wrong sizes and checksum mismatches fail immediately. Uploads are never replayed.

`run` uses BF16 and fused AdamW. The learning rate warms up to `6e-4` over 4M positions and holds. The trainer reports every 100 updates, validates the [same fixed sample as local training](pretraining.md#read-the-charts) after update 1 and every 5,000 updates, and skips previews. There is no default step limit. For a bounded run, set `--until-step` to 1 or a positive multiple of 100.

## Rent several GPUs on one host

Use the same exact `--gpus` count for `offers` and `run`. All GPUs must support native BF16. **Read-only:** search for a two-GPU host at an example total price cap.

```sh
uv run --locked waltzer-remote offers --gpu 'RTX 5090' --gpus 2 \
  --on-demand --max-hourly 1.30
```

**Paid:** this authorizes one host with two GPUs. The host downloads one shared copy of the data. Multi-GPU performance is unbenchmarked.

```sh
uv run --locked waltzer-remote run v11-pair-01 \
  --gpu 'RTX 5090' --gpus 2 --global-batch 4 --on-demand --max-hourly 1.30 \
  --minutes 180 --budget 6 --yes
```

`--global-batch` counts windows across all GPUs. It defaults to the GPU count and must be positive and divisible by `--gpus` before rental. Here each GPU gets two windows from one sample stream. PyTorch DistributedDataParallel (DDP) synchronizes gradients over NCCL before every update. Rank zero alone handles validation, metric history and checkpoints.

The example advances warmup by 4 × 8,192 = 32,768 targets per update. Omitting `--global-batch` on the same pair gives one window each and advances by 16,384 targets. Reporting, validation, saves and `--until-step` still count synchronized updates.

## Rent a fleet

Search first. Fleet hosts need CUDA 13.2+, native BF16 and at least 16 GB per GPU. The ranking uses advertised TFLOPS per dollar including disk, with a slight UK preference. It excludes transfer fees and does not measure throughput.

```sh
uv run --locked waltzer-remote fleet-offers --on-demand --max-hourly 0.45 \
  --min-gpus 1 --max-gpus 2 --max-download 0.003 --max-upload 0.006
```

**Paid:** this rents two distinct machines and uses every GPU on both, for two to four replicas. Disk and hourly caps apply per machine. Time and budget cover the entire fleet.

```sh
uv run --locked waltzer-remote fleet v11-fleet-01 \
  --hosts 2 --min-gpus 1 --max-gpus 2 --on-demand --max-hourly 0.45 \
  --max-download 0.003 --max-upload 0.006 --sync-steps 500 \
  --minutes 30 --budget 2 --until-step 1500 --yes
```

- For fleet-style local updates on one two-GPU machine, use `--hosts 1` and set both GPU limits to 2. Use `--gpu` to restrict the GPU type. To pin contracts, repeat `--offer` once per host with IDs from the search. No substitutions or automatic replacements are allowed with pinned offers.
- For interruptible fleets, replace `--on-demand` in both commands with, for example, `--bid 0.30`. Here the bid is a **ceiling per machine**, excluding disk. The controller bids $0.001/hour above the higher of the minimum and current GPU price, skipping offers outside either cap.
- `--until-step` counts local updates per GPU and must end on a merge boundary. Omit it to run until Stop or a lease or spending limit.

Each GPU has its own sampler and AdamW state. `--batch-per-gpu` defaults to one window per local update. One downloader per host publishes verified shards to all local trainers. Every `--sync-steps` updates (default 500), they exchange weight changes through local disk. Across hosts, each GPU also uploads its FP16 change to R2 once (about 107 MB). Each other host downloads it once. One trainer per host averages changes in rank order. The controller checks matching digests without relaying weights, then every replica applies the same [DiLoCo](https://arxiv.org/html/2311.08105) momentum update.

The dashboard counts scored tokens across replicas, but updates and warmup advance at the per-GPU rate. Fleet tokens/s includes synchronization, validation and waits. The slowest host sets the pace. Compare cost and time to the same validation loss. Replica zero validates at the first merge, every 5,000 updates rounded up to a full round, and on Stop.

## Watch, stop and clean up

Use a second terminal on the controller workstation. Substitute `v11-fleet-01` for a fleet.

```sh
uv run --locked waltzer-remote watch v11-01
uv run --locked waltzer-remote stop v11-01
```

`watch` reads local SQLite history and logs under `trained-models/waltzer/remote/v11-01/`. **Q only detaches.** `stop` or Ctrl+C in the controller requests a final save. A fleet finishes its current round. The controller requests Stop six minutes before the deadline, or halfway through leases shorter than 12 minutes. Slow merges or uploads can still hit the hard deadline.

Wait for confirmation that all contracts were destroyed. A separate systemd user service watches the controller PID and deadline. If the controller crashes and leaves a lease receipt, run this on the original workstation. It refuses active local runs and checks the exact rental label before deleting instances.

```sh
uv run --locked waltzer-remote cleanup v11-01 --yes
```

If the workstation goes offline, check the contracts directly in [Vast](https://console.vast.ai/instances/).

## Recover and resume

Look for **R2 committed** in the log. Dashboard steps beyond that point are provisional.

- **Single host (`run`):** one or several GPUs use the same non-fleet checkpoint with one optimizer state. The trainer saves on host every 2,500 updates and on improvements. Update 1, every 12,500 updates and Stop trigger R2 publication. Training overlaps one upload at a time. The next publication waits if necessary. Stop drains pending uploads and the final save.
- **Fleet:** publishes at the first merge, every 12,500 local updates rounded up to a full round, and the final merge. Each generation includes all optimizers and shared outer momentum. `pretrain-latest.pt` belongs to replica zero, `replica-1.pt` and higher to the other replicas. Use `pretrain-best.pt` for export.

Only complete latest checkpoints, any changed best weights and matching SQLite history advance `runs/v11-01/current.json`. After a loss, charts, weights, optimizers, model RNGs, learning rate and source schedule roll back together. Individual row draws restart fresh.

`--replacements` defaults to zero. A replacement requires confirmed removal of the lost contract, remaining funds and an eligible machine. Training or storage failures do not trigger a new rental. In a fleet the replacement must have the same GPU count as the lost host. Healthy hosts keep their downloads, but all replicas restart from the same generation.

**Paid:** to continue later, authorize a new lease with `--resume`. Use it even at step zero if the controller claimed the name before finding an offer.

```sh
uv run --locked waltzer-remote run v11-01 --resume \
  --gpu 'RTX 5090' --global-batch 2 --on-demand --max-hourly 0.65 \
  --max-download 0.003 --max-upload 0.006 --minutes 180 --budget 4 --yes
```

A new lease can change markets. The model, pack, mix and training settings must match exactly. Repeat any nondefault `--pack-id` and `--context-length`. Runs from the old 1,024-position packs cannot resume on the new corpus.

With `run --resume`, keep the same `--global-batch` but you can change `--gpus` to any count that divides it. For example, a single 5090 running two windows can resume on two 4090s with `--gpus 2 --global-batch 2`. If the original run used the default batch, explicitly specify that total when changing GPU count.

Fleet checkpoints are separate, even for a one-host fleet. Repeat `fleet` with `--resume`, a new lease allowance, the same `--batch-per-gpu`, total GPU count and merge interval, and a higher step limit or none.

## Fetch a checkpoint

These commands do not rent. To inspect the original `copy-01` run, fetch its committed history and open the local dashboard:

```sh
uv run --locked waltzer-remote fetch copy-01 --history-only
uv run --locked waltzer-remote watch copy-01
```

For history and all published checkpoint files, run:

```sh
uv run --locked waltzer-remote fetch copy-01
```

`fetch` verifies files and prints their local paths without deserializing remote weights. You can fetch and watch historical runs even when their recipes are ineligible for resume.
