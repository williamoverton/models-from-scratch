# Teach a planning assistant to finish a tool task

[Waltzer guides](README.md) · [Tool dataset](tool-calling.md) · [Teacher distillation](assistant-distillation.md)

This experiment continues an existing THINK assistant. It does **not** change the base model or the chat default. Waltzer has to choose an operation, supply the arguments in the declared order, read the result, decide whether another call is needed, and answer. No proposed call is executed.

## Prepare on the workstation

Run from the workspace root with the [local environment](getting-started.md), the original structured v3 bundle, and the local research lab. The lab must contain the expanded base, the `release-fields-20261227` and `route-shuffle` training plans with their JSON sidecars, and a frozen assistant checkpoint including optimizer state. Use the pinned [LFM3-1.7B](https://huggingface.co/LiquidAI/LFM3-1.7B/tree/f72dfe953f534820b0cbbbff63b003fd2d43ced5) snapshot. Keep the course and checkpoints local. See the [teacher licence and setup](assistant-distillation.md#start-from-a-saved-assistant).

```sh
scripts=scripts/waltzer_assistant
lab=trained-models/waltzer/assistant-think-20261225
parent="$lab/release-fields-20261227/step-2560.pt"
course=trained-models/waltzer/tool-rl-20261227
run="$lab/tool-stop-control-20261227"
```

Only for a **new** course directory:

```sh
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 uv run --locked --group distillation python \
  "$scripts/tool_rl_pack.py" "$parent" datasets/tool-calling-bundle-v3-32k "$course"
```

Preparation reads the complete structured files to check their hashes and record counts. It selects distinct requests across tasks, round-trips the recorded decisions through Waltzer's parser and offline environment, and renders native LFM3 prompts. It verifies the local teacher files but runs neither model. The output is `manifest.json` plus five JSONL splits:

- `train`: whole tasks. The model sees only the offered tools and the conversation so far.
- `mentor`: individual training decisions, including follow-on calls and answers after results. The **teacher only** gets the next recorded decision as guidance, never subsequent observations. These are prompts, not generated rationales.
- `replay`: earlier reading, unavailable-tool, dialogue and logic examples with their original supervision masks.
- `validation`: requests from the original held-out v3 schemas.
- `chains`: multi-call workflows from complete schemas withheld from this continuation. They come from the original training source, so **earlier assistants may have seen them**. Don't report these as unseen by the parent.

## Start a GPU pilot

Start with supervised practice and distillation (`--no-rl`). This command **starts GPU work**. `--steps` is a cumulative number of successful updates in the new child, not an increment and not a time estimate. When the loss changes, keep the same parent and cached lessons but use a fresh run directory. The old optimizer history belongs to the old objective.

```sh
HF_HUB_OFFLINE=1 uv run --locked --group distillation python \
  "$scripts/tool_rl.py" "$parent" "$course" "$run" --no-rl --steps 128
```

The launcher first obtains 32 complete teacher lessons. LFM3 runs in a separate process and exits before Waltzer takes the GPU. It generates natively, with longer continuations moving to larger caches. Cases that cannot fit a complete reasoning block and action into Waltzer's context are recorded as exclusions, not cut into short targets. See `teacher/journal.jsonl` for teacher generation and scoring time, token counts, alignment and skips. The first student metrics include a baseline on eight single-call and eight chain tasks.

Each cycle has four optimizer updates:

1. **Distil one demonstration.** Learn when to start and end thinking, the reasoning itself and the verified next action.
2. **Practise the first decision** from a user request, without showing any future tool results.
3. **Rehearse one earlier lesson.** Rotate the four replay families to protect skills that tool-heavy practice can displace.
4. **Practise a later decision** from the recorded history of a different task. This teaches the model to use results even when its opening calls are unreliable.

Stop with Ctrl-C or SIGTERM. Rerun the same command to continue. The teacher stages unfinished draws, then journals complete lessons. The student finishes the current update and saves `latest.pt` with the optimizer, scaler, random state, cursor and consumed teacher receipt. Increase `--steps` to extend the same run. Don't rebuild the course, replace the cache, or use `latest.pt` as a parent. If the teacher runs out of eligible prompts the launcher stops rather than reusing lessons silently. A new rate or changed objective needs a new child.

## How Waltzer learns to finish thinking

Each demonstration gives one third of the loss to the reasoning, one third to the recorded call or answer, and one third to the two THINK boundaries together.

- **Reasoning:** 70% forward KL on aligned byte paths and 30% next-token label loss, including the final transition. Unmatched probability stays in the distribution.
- **Action:** Waltzer's own labels for the entire call or answer and its stop, not Liquid's tool syntax.
- **Boundaries:** Half this share teaches `<THINK>`. The other half combines LFM3's stop-versus-continue probabilities (70%) with the observed `<END_THINK>` label (30%). Sum the binary losses over matching one-to-one positions and the actual end. A split token with no aligned stop probability isn't a vote to continue. Don't divide this decision loss by the number of reasoning tokens.

In `progress.jsonl`, `open_nll` and `close_nll` are the losses on the actual markers. `stop_continue_ce` includes earlier decisions to keep thinking. These use the teacher's history. On sampled tasks, compare `think_started` with `think_closed`, check `think_empty` for immediate stops, and use `think_correct` to count correct decisions after a closed block. A lower marker loss alone doesn't demonstrate better tool use. The sampler neither forces thinking nor sets a countdown.

To compare RL with the same supervision, omit `--no-rl` and use a separate run directory. Updates 2 and 4 then add four independent attempts each. Only verified calls reveal results. The later state gets no credit for its supplied history. Don't compare success from a later state to success from the original question.

## What the reward measures

A complete trace earns 1. Half the score is the fraction of correct decisions, the other half requires finishing the task. The first wrong or malformed action ends that attempt. Names, argument order and values must match exactly. For text the recorded response counts, as does a bare number, time or price when that is the tool's entire result and the reference has only that value. Other valid paraphrases or alternative call sequences can score zero. This is a conservative replay environment, not a semantic judge or a live simulator.

Waltzer learns from **differences between attempts**. For each decision, subtract credit already earned, then compare the remaining reward with the mean of the other three attempts. A later error doesn't get credit for a previous correct call. Apply the resulting advantage to the actual sampled tokens, including any thinking. There is no reward for opening a block, using more tokens or proposing a tool. Ties give no policy gradient. Every group still has a supervised example of the correct first decision from that state.

`progress.jsonl` separates `full_` and `suffix_` rewards, completed tasks, mixed groups, tokens, THINK starts/closures and invalid attempts. If `full_mixed` stays near zero, check whether attempts are all failing or all succeeding. A falling label loss alone is not evidence that RL is helping. Report teacher time separately from the student's `seconds` and include it in total wall time.

## Compare saved checkpoints

Use the same panel and request count for the parent, RL child and control. For example, after the pilot:

```sh
for panel in validation chains; do
  for model in "$parent" "$run/step-128.pt"; do
    name=$(basename "$(dirname "$model")")
    uv run --locked --group distillation python "$scripts/tool_rl_episode.py" \
      "$model" "$course" "$course/$name-$panel-128.json" --panel "$panel"
  done
done
```

Reports are create-only. `--rows N` selects a fixed prefix for a shorter comparison. Evaluation always begins at the original request, uses the chat sampler and matches the seed across menu orders. Compare whole-task completion, first decisions in both orders, and attempts when the required operation is removed. No call when a tool is absent does **not** prove the reply was helpful. `tie_or_loss` marks tasks where counting shared words of four or more letters cannot uniquely identify the correct first tool.

Before selecting a child, also compare [assistant development tasks](assistant-experiments.md) for reading, abstention and arithmetic. Don't use the reserved confirmation panels to tune the mix.
