"""Matched base-model previews and context probes, not a human coherence score."""

from statistics import fmean

import torch
from model_tokenizer import Tokenizer
from shared.decoding import GraphDecode, Sampling, repetition_mask
from shared.model import LanguageModel
from shared.precision import amp_dtype

from .transfer_probes import pairs as transfer_pairs

# Keep the second column of prompts out of checkpoint selection.
_PROMPTS = (
    ("reference", "The Pacific Ocean is the largest of the world's oceans. It extends from",
     "The Nile is a major river in northeastern Africa. It flows through"),
    ("reference", "A lighthouse is a tower or other structure designed to",
     "A suspension bridge is a type of bridge in which"),
    ("reference", "The European robin is a small bird found in",
     "The common dolphin is a marine mammal that lives in"),
    ("story", "When Lucy opened the letter, a tiny brass key fell onto the floor. She picked it up and",
     "When Sam lifted the loose floorboard, he found a folded map. He spread it out and"),
    ("story", "I had just missed the last train home. As I walked out of the empty station,",
     "I had forgotten my umbrella. Just as I stepped out of the library into the rain,"),
    ("story", "The boat was taking on water. With only a bucket and a piece of rope, Tom",
     "The kite was stuck in the tree. Armed with a long stick and a ladder, Rose"),
    ("explanation", "A wet towel dries faster in the sun than in the shade because",
     "An ice cube melts faster in warm water than in cold water because"),
    ("explanation", "To make bread rise, bakers add yeast to the dough. The yeast",
     "To keep food cold on a picnic, people put ice in a cooler. The ice"),
    ("list", "# Mammals\n\n- Cats\n- Dogs\n- Monkeys\n- Goats\n\n# Reptiles\n\n- Geckos\n- ",
     "# Fruits\n\n- Apples\n- Pears\n- Grapes\n- Plums\n\n# Birds\n\n- Eagles\n- "),
    ("list", "Things to pack for a camping trip:\n1. A tent\n2. A sleeping bag\n3.",
     "Things to bring to the beach:\n1. A towel\n2. A swimsuit\n3."),
    ("entities", "Anna plays the violin and Ben plays the piano. At the concert, Anna picked up her",
     "Noah plays the guitar and May plays the flute. At the concert, Noah began to strum his"),
    ("entities", "Jack left his boots at the door. Jill put her coat on the chair. When Jack came back for his",
     "Grace left her hat on the bench. Peter hung his scarf on the hook. When Grace returned for her"),
)
_SEEDS = (42, 1729)
_LIMIT = 96
_TEMPERATURE = 0.9
_SHORT = 16


def _samples(model, tokenizer, device, final):
    eod = tokenizer.control_token_ids["<END_OF_DOCUMENT>"]
    eligible = repetition_mask(tokenizer, device)
    sampling = Sampling(temperature=_TEMPERATURE)
    for category, regular, held_out in _PROMPTS:
        prompt = held_out if final else regular
        ids = torch.tensor([tokenizer.encode(prompt)], device=device)
        budget = min(_LIMIT, model.embeddings.context_length - ids.size(1))
        if budget <= 0:
            raise ValueError(f"No context left for continuation: {prompt!r}")
        dtype = amp_dtype() if model.embeddings.token_embedding.weight.dtype == torch.float32 else None
        for seed in _SEEDS:
            decoder = GraphDecode(model, ids, eligible=eligible, autocast_dtype=dtype, sampling=sampling,
                                  generator=torch.Generator(device=device).manual_seed(seed))
            tokens = list(decoder.tokens(budget, {eod}))
            del decoder  # Release the capture and KV cache before the next prefill.
            ended = tokens[-1] == eod
            if ended:
                tokens.pop()
            count = max(0, len(tokens) - 3)
            unique = len({tuple(tokens[i:i + 4]) for i in range(count)})
            yield {
                "category": category, "prompt": prompt, "seed": seed,
                "continuation": tokenizer.decode(tokens, skip_control_tokens=True),
                "tokens": len(tokens), "budget": budget, "eod": ended,
                "fourgrams": count, "repeated_fourgrams": count - unique,
            }


# Cross both assignments with both queries. Neither a fixed answer nor always
# copying the first (or last) mention can solve both queries for an assignment.
_FACTS = (
    ("{a} stayed in room {x}. {b} stayed in room {y}. The hotel was full. {q} stayed in room",
     "{a} sat in row {x}. {b} sat in row {y}. The hall was full. {q} sat in row"),
    ("{a} wore number {x} and {b} wore number {y}. In the team photo, {q} wore number",
     "{a} took bus {x} and {b} took bus {y}. On the way home, {q} took bus"),
    ("{a} moved from flat 9 to flat {x}. {b} moved from flat 8 to flat {y}. {q} now lives in flat",
     "{a} moved from house 8 to house {x}. {b} moved from house 9 to house {y}. {q} now lives in house"),
    ("{a} left a bag in locker {x}. {b} left a bag in locker {y}. {q}'s bag is in locker",
     "{a} left a car in space {x}. {b} left a car in space {y}. {q}'s car is in space"),
)


def _scores(model, tokenizer, device, prompt, choices):
    # Encode across the boundary: the leading space belongs to the answer.
    prefix = tokenizer.encode(prompt)
    rows = [tokenizer.encode(prompt + choice) for choice in choices]
    n = len(prefix)
    if any(row[:n] != prefix or len(row) == n for row in rows):
        raise ValueError(f"Unmatched answer tokenization: {prompt!r} {choices}")
    # Right padding cannot affect earlier causal states. Exclude it from the score.
    width = max(map(len, rows))
    ids = torch.tensor([row + [0] * (width - len(row)) for row in rows], device=device)
    inputs = ids[:, :-1].contiguous()
    logits = model.scores(inputs, model.hidden(inputs), (slice(None), slice(n - 1, None))).float()
    scores = logits.log_softmax(-1).gather(-1, ids[:, n:].unsqueeze(-1))
    return torch.stack([scores[i, :len(row) - n].sum() for i, row in enumerate(rows)]).tolist()


@torch.inference_mode()
def transfer(model: LanguageModel, tokenizer: Tokenizer, *, final: bool = False) -> dict:
    """Measure whether changing the premise shifts and reverses the answer preference."""
    device = model.embeddings.token_embedding.weight.device
    groups = {}
    for category, left, right, a, b in transfer_pairs(final=final):
        aa, ab = _scores(model, tokenizer, device, left, (a, b))
        ba, bb = _scores(model, tokenizer, device, right, (a, b))
        groups.setdefault(category, []).append({
            "prompts": [left, right], "answers": [a, b], "margins": [aa - ab, bb - ba],
        })

    result = {}
    for category, cases in groups.items():
        # Adding the two margins cancels a fixed preference for either answer.
        margins = [case["margins"] for case in cases]
        result[category] = {
            "pairs": len(cases),
            "correct_shift": sum(x + y > 0 for x, y in margins),
            "both_correct": sum(x > 0 and y > 0 for x, y in margins),
            "mean_margin_nats": fmean((x + y) / 2 for x, y in margins),
            "cases": cases,
        }
    return result


def _probes(model, tokenizer, device, final):
    names = (("Alice", "David"), ("Paul", "Jane"), ("John", "Tom"), ("Mary", "Anne"))
    if final:
        names = (("Emma", "James"), ("Mark", "Kate"), ("Bill", "George"), ("Helen", "Sarah"))
    for regular, held_out in _FACTS:
        template = held_out if final else regular
        for (a, b), values in zip(names, ("12", "34", "56", "17"), strict=True):
            choices = [f" {value}." for value in values]
            for query in (a, b):
                cases = []
                for x, y in (values, values[::-1]):
                    prompt = template.format(a=a, b=b, x=x, y=y, q=query)
                    scores = _scores(model, tokenizer, device, prompt, choices)
                    correct = values.index(x if query == a else y)
                    cases.append({"prompt": prompt, "correct": choices[correct], "log_probs": scores,
                                  "margin": scores[correct] - scores[1 - correct]})
                yield {"choices": choices, "cases": cases}


@torch.inference_mode()
def evaluate(model: LanguageModel, tokenizer: Tokenizer, *, final: bool = False) -> dict:
    """Use caller's CUDA autocast for raw scores and the standard preview sampler for text.

    Compare the same split across checkpoints. Inspect matched text for factuality,
    continuity and category fit: low repetition alone can also mean random text.
    Probe margins are summed conditional log probabilities (correct minus foil,
    in nats, including the period). A pair passes only if both assignments win.
    """
    device = model.embeddings.token_embedding.weight.device
    was_training = model.training
    model.eval()
    try:
        samples = list(_samples(model, tokenizer, device, final))
        pairs = list(_probes(model, tokenizer, device, final))
        capability = transfer(model, tokenizer, final=final)
    finally:
        model.train(was_training)

    margins = [case["margin"] for pair in pairs for case in pair["cases"]]
    fourgrams = sum(s["fourgrams"] for s in samples)
    return {
        "split": "final" if final else "periodic",
        "sampling": {"seeds": list(_SEEDS), "max_new_tokens": _LIMIT, "temperature": _TEMPERATURE,
                     "top_k": 50, "top_p": 0.95, "repetition_penalty": 1.15, "lookback": 128},
        "summary": {
            "samples": len(samples), "mean_tokens": fmean(s["tokens"] for s in samples),
            "eod_rate": fmean(s["eod"] for s in samples),
            "short_rate": fmean(s["tokens"] < _SHORT for s in samples), "short_below_tokens": _SHORT,
            "repeated_fourgram_rate": sum(s["repeated_fourgrams"] for s in samples) / fourgrams if fourgrams else None,
            "context_pairs": len(pairs), "context_accuracy": fmean(m > 0 for m in margins),
            "context_pair_accuracy": fmean(all(c["margin"] > 0 for c in p["cases"]) for p in pairs),
            "context_mean_margin_nats": fmean(margins),
        },
        "samples": samples, "context_pairs": pairs, "transfer": capability,
    }
