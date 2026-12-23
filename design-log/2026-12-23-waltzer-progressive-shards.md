# Start remote training with a growing pool of shards

Change the data-loading part of [interruptible training](2026-12-22-waltzer-finalists-and-interruptible-training.md). Several workers disappeared before they finished downloading the 114.66 GB pack. Waiting for all 856 training shards meant paying for setup without taking an optimizer step.

Each new host downloads the original files in a fresh random order, starting with one training shard per source. Verify every file before use. Draw uniformly with replacement from the available windows of the scheduled source while the pool grows. Keep the full validation set fixed. A replacement restores the optimizer, model RNGs, counters and position in the source mix, not individual row draws.

This favours early arrivals and permits repeats. We accept that in exchange for earlier training without a second pre-shuffled copy in R2. The full disk and transfer allowance still applies. Local training retains its seeded epoch permutations.
