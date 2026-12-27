"""Frozen LFM3 scoring for complete turns and answer-only experiments. No tool execution."""

import json
from dataclasses import dataclass
from hashlib import sha256
from itertools import accumulate, pairwise
from pathlib import Path

import torch
from distill_alignment import Predictions
from shared.precision import amp_dtype
from tool_calling.prepare_data import _sha256
from torch.nn.utils.rnn import pad_sequence

REPO = 'LiquidAI/LFM3-1.7B'
REVISION = 'f72dfe953f534820b0cbbbff63b003fd2d43ced5'
WEIGHTS = '135922caef64e81e52af88ede8b7c3ddaa9d6da220a9737fb3065275dbfb4330'
FILES = ('LICENSE', 'chat_template.jinja', 'config.json', 'configuration_lfm3.py', 'generation_config.json',
         'lfm3_conv.py', 'modeling_lfm3.py', 'special_tokens_map.json', 'tokenizer.json', 'tokenizer_config.json')
SOURCE = 'c53989da99d9136adce7f4fe2c4085f3bcddefcf3ead01ff3a564e6b2d546481'


def snapshot() -> Path:
    """Verify the pinned implementation, template and weights before loading any model code."""
    from huggingface_hub import snapshot_download

    root = Path(snapshot_download(REPO, revision=REVISION, allow_patterns=[*FILES, 'model.safetensors']))
    inventory = ''.join(f'{_sha256(root / name)}  {name}\n' for name in FILES)
    if sha256(inventory.encode()).hexdigest() != SOURCE or _sha256(root / 'model.safetensors') != WEIGHTS:
        raise ValueError(f'Unexpected teacher files at {root}')
    return root


def byte_vocabulary(path: Path) -> dict[int, bytes]:
    """Invert ByteLevel's printable alphabet without decoding individual tokens as Unicode."""
    data = json.loads(path.read_bytes())
    if data['decoder']['type'] != 'ByteLevel' or data['normalizer'] is not None:
        raise ValueError('Expected lossless ByteLevel BPE')
    visible = [*range(33, 127), *range(161, 173), *range(174, 256)]
    inverse = {chr(i): i for i in visible}
    for i, byte in enumerate(b for b in range(256) if b not in visible):
        inverse[chr(256 + i)] = byte
    # The model vocabulary excludes every added control (even non-special think tags).
    return {i: bytes(inverse[c] for c in piece) for piece, i in data['model']['vocab'].items()}


@dataclass(frozen=True)
class TeacherTurn:
    """The last context ID predicts the first generated piece. Terminal EOS is not an input."""

    context: list[int]
    answer: list[int]


class LFM3:
    """Render Liquid's own template and project only supervised states through the 128K head."""

    def __init__(self):
        from transformers import AutoTokenizer

        self.root = snapshot()
        tokenizer = AutoTokenizer.from_pretrained(self.root, local_files_only=True, trust_remote_code=False)
        if tokenizer is None:
            raise ValueError('Missing LFM3 tokenizer')
        self.tokenizer = tokenizer
        self.vocab = byte_vocabulary(self.root / 'tokenizer.json')
        self.stop = self.tokenizer.eos_token_id
        markers = self.tokenizer.get_added_vocab()
        self.close = markers['</think>']
        self.controls = tuple(markers)
        self.model = None

    def render(self, row) -> TeacherTurn:
        """Use empty thinking for direct replies or the same short verified calculation as Waltzer."""
        plan = row.get('plan', '')
        answer = row['answer']
        fields = [m['content'] for m in row['messages']] + [plan, answer]
        if any(marker in text for text in fields for marker in self.controls):
            raise ValueError(f'Teacher control inside ordinary text: {row["id"]}')
        final = {'role': 'assistant', 'thinking': plan, 'content': answer}
        rendered = self.tokenizer.apply_chat_template([*row['messages'], final], tokenize=False,
                                                      enable_thinking=bool(plan), add_generation_prompt=False)
        suffix = self.tokenizer.eos_token + '\n'
        if not isinstance(rendered, str) or not rendered.endswith(f'<think>{plan}</think>{answer}{suffix}'):
            raise ValueError('Unexpected LFM3 answer framing')
        tokens = self.tokenizer.encode(rendered.removesuffix(suffix), add_special_tokens=False)
        start = len(tokens) - tokens[::-1].index(self.close)
        if b''.join(self.vocab[i] for i in tokens[start:]) != answer.encode():
            raise ValueError(f'Non-reversible teacher answer: {row["id"]}')
        return TeacherTurn(tokens[:start], tokens[start:])

    def load(self):
        """Use the pinned implementation: this release's default RoPE leaves half the global head unrotated."""
        from transformers import AutoModelForCausalLM

        loaded = AutoModelForCausalLM.from_pretrained(
            self.root, local_files_only=True, trust_remote_code=True, use_safetensors=True,
            dtype=amp_dtype(), attn_implementation='sdpa', output_loading_info=True)
        if not isinstance(loaded, tuple):
            raise TypeError('LFM3 loader did not return the weight loading report')
        model, info = loaded
        if any(info.get(k) for k in ('missing_keys', 'unexpected_keys', 'mismatched_keys', 'error_msgs')):
            raise ValueError(f'Incomplete teacher weights: {info}')
        frequencies = model.model.rotary_emb.full_attention_inv_freq
        if frequencies.count_nonzero().item() != frequencies.numel() // 2 or model.config.eos_token_id != self.stop:
            raise ValueError('Wrong LFM3 positional encoding or stop token')
        self.model = model.eval().requires_grad_(False).to('cuda')

    @torch.inference_mode()
    def draft(self, turns: list[TeacherTurn], limit: int) -> list[list[int]]:
        """Greedily extend empty public answers. Keep native IDs up to and including semantic stop."""
        from transformers import GenerationConfig

        model = self.model
        if model is None:
            raise RuntimeError('Load the live teacher before drawing a prefix')
        pad = self.tokenizer.pad_token_id
        prompts = [torch.tensor(t.context) for t in turns]
        batch = pad_sequence(prompts, batch_first=True, padding_value=pad, padding_side='left').to('cuda')
        # Padding is not history. Only ordinary pieces and the public stop are legal actions.
        suppressed = [i for i in range(len(self.vocab), model.config.vocab_size) if i != self.stop]
        # The checkpoint's chat defaults include a repetition penalty and low temperature.
        config = GenerationConfig(max_new_tokens=limit, do_sample=False, use_cache=True, pad_token_id=pad,
                                  temperature=1., repetition_penalty=1., eos_token_id=self.stop,
                                  suppress_tokens=suppressed)
        output = model.generate(input_ids=batch, attention_mask=batch.ne(pad).long(), generation_config=config)
        return [s[:s.index(self.stop) + 1] if self.stop in s else s for s in output[:, batch.size(1):].tolist()]

    @torch.inference_mode()
    def score(self, turns: list[TeacherTurn], top_k: int, *, include_opening: bool = False,
              full_turn: bool = False) -> list[Predictions]:
        """Score every path position, including the end of thinking when present in the target."""
        if self.model is None:
            self.load()
        model = self.model
        assert model is not None
        inputs = pad_sequence([torch.tensor(t.context + t.answer) for t in turns], batch_first=True,
                              padding_value=self.tokenizer.pad_token_id).to('cuda')
        # Right padding is strictly in the future of every selected position.
        if full_turn and inputs.size(1) > 1024:
            # Bound prefill workspace, not context. Every chunk sees all cached prior positions.
            cache = None
            chunks = []
            for part in inputs.split(1024, dim=1):
                output = model.model(part, past_key_values=cache, use_cache=True)
                chunks.append(output.last_hidden_state)
                cache = output.past_key_values
            hidden = torch.cat(chunks, dim=1)
            del chunks, cache, output
        else:
            hidden = model.model(inputs, use_cache=False).last_hidden_state
        labels = torch.tensor([i for t in turns for i in (*t.answer, self.stop)], device='cuda')
        if full_turn:
            # A boundary is a choice competing with ordinary text, not an ordinary byte piece.
            boundaries = []
            for turn in turns:
                count = turn.answer.index(self.close) + 1
                boundaries.extend([self.close] * count + [self.stop] * (len(turn.answer) + 1 - count))
            stops = torch.tensor(boundaries, device='cuda')
        selected = torch.cat([h[len(t.context) - 1:len(t.context) + len(t.answer)]
                              for h, t in zip(hidden, turns, strict=True)])
        offsets = list(accumulate((len(t.answer) + 1 for t in turns), initial=0))
        pieces, openings = [], []
        # Bound the large projection even on a batch of long replies.
        chunk_size = 96
        for start, vectors, target in zip(range(0, len(labels), chunk_size), selected.split(chunk_size),
                                          labels.split(chunk_size), strict=True):
            logits = model.lm_head(vectors)
            if full_turn:
                boundary = stops[start:start + len(target), None]
                choice = logits.gather(1, boundary)
                logits[:, len(self.vocab):] = -torch.inf
                logits.scatter_(1, boundary, choice)
            else:
                logits[:, len(self.vocab):self.stop] = -torch.inf
                logits[:, self.stop + 1:] = -torch.inf
            logp = logits.log_softmax(-1, dtype=torch.float32)
            if include_opening:
                for offset in offsets[:-1]:
                    if start <= offset < start + len(vectors):
                        row = logp[offset - start]
                        openings.append(torch.cat((row[:len(self.vocab)], row[self.stop, None])).exp_())
            values, ids = logp.topk(top_k, dim=1)
            known = logp.gather(1, target[:, None])
            finish = logp.gather(1, boundary) if full_turn else logp[:, self.stop, None]
            pieces.append((ids.int(), torch.cat((values, known, finish), dim=1)))
        ids, scores = (torch.cat(parts).cpu().numpy() for parts in zip(*pieces, strict=True))
        if not torch.from_numpy(scores).isfinite().all():
            raise FloatingPointError('Non-finite LFM3 scores; no cache shard published')
        first = torch.stack(openings).cpu().numpy() if include_opening else None
        results = []
        for i, (start, end) in enumerate(pairwise(offsets)):
            span = slice(start, end)
            results.append(Predictions(ids[span], scores[span, :-2], scores[span, -2], scores[span, -1],
                                       first[i] if first is not None else None))
        return results
