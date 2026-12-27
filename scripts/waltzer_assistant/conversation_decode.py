"""Keep the frozen native LFM3 layers busy across conversations of different lengths.

Each lane has its own absolute RoPE position, convolution history and repetition
set. K/V storage is circular only in the teacher's sliding-attention layers.
"""

from types import SimpleNamespace

import torch


class LaneCache:
    """The subset of the native cache interface used by a *single* decode step after prefill."""

    def __init__(self, model, batch, size):
        config = model.config
        self.position = torch.zeros((batch, 1), device='cuda', dtype=torch.long)
        self.columns = torch.arange(size, device='cuda')
        self.window = config.sliding_window
        self.layers = []
        for kind in config.layer_types:
            if kind == 'conv':
                state = torch.zeros((batch, config.hidden_size, config.conv_L_cache), device='cuda', dtype=model.dtype)
                self.layers.append(SimpleNamespace(record_past=False, conv_states=[state]))
            else:
                width = self.window if kind == 'sliding_attention' else size
                shape = (batch, config.num_key_value_heads, width, config.head_dim)
                keys = torch.zeros(shape, device='cuda', dtype=model.dtype)
                self.layers.append(SimpleNamespace(keys=keys, values=torch.zeros_like(keys)))

    def get_seq_length(self):
        """This is a nonempty decode cache. RoPE and masks use the individual positions instead."""
        return self.columns.numel()

    def has_previous_state(self, layer_idx):
        """Prefill always installs the complete convolution state before a lane is used."""
        return self.layers[layer_idx].conv_states[0] is not None

    def import_row(self, row, cache, length):
        """Place the native prefill's last window at the same circular offsets used during decoding."""
        self.position[row] = length
        for lane, source in zip(self.layers, cache.layers, strict=True):
            if hasattr(lane, 'conv_states'):
                lane.conv_states[0][row].copy_(source.conv_states[0][0])
                continue
            n = source.keys.size(2)
            width = lane.keys.size(2)
            start = (length - n) % width
            first = min(n, width - start)
            for dest, data in ((lane.keys, source.keys), (lane.values, source.values)):
                dest[row, :, start:start + first].copy_(data[0, :, :first])
                if first < n:
                    dest[row, :, :n - first].copy_(data[0, :, first:])

    def update(self, keys, values, layer_idx):
        """Insert one timestep per lane. Attention is invariant to permutation of complete K/V pairs."""
        layer = self.layers[layer_idx]
        width = layer.keys.size(2)
        index = (self.position % width)[:, None, :, None].expand_as(keys)
        layer.keys.scatter_(2, index, keys)
        layer.values.scatter_(2, index, values)
        return layer.keys, layer.values

    def masks(self):
        """Hide unfilled positions, including any previous occupant's suffix."""
        active = (self.columns <= self.position)[:, None, None, :]
        return {'full_attention': active, 'sliding_attention': active[..., :self.window], 'conv': None}


class Decoder:
    """Capture the publisher's one-token forward pass and native general-chat sampling rule."""

    def __init__(self, teacher, batch, capacity):
        self.model = teacher.model
        self.stop = teacher.stop
        self.close = teacher.close
        self.ordinary = len(teacher.vocab)
        self.batch = batch
        self.capacity = capacity
        self.cache = LaneCache(self.model, batch, capacity)
        self.tokens = torch.zeros((batch, 1), device='cuda', dtype=torch.long)
        self.used = torch.zeros((batch, self.model.config.vocab_size), device='cuda', dtype=torch.bool)
        self.boundary = torch.full_like(self.tokens, self.close)
        self.stream = torch.cuda.Stream()
        self.graph = None
        self.warm = False

    def _sample(self, logits, used, boundary):
        """Use the checkpoint's penalty, temperature and top-k, retaining ties at the cutoff."""
        params = self.model.generation_config
        scores = logits.float()
        penalty = params.repetition_penalty
        adjusted = torch.where(scores < 0, scores * penalty, scores / penalty)
        filtered = torch.where(used, adjusted, scores).div_(params.temperature)
        threshold = filtered.topk(params.top_k).values[:, -1:]
        filtered.masked_fill_(filtered < threshold, -torch.inf)
        # An exponential race samples the categorical distribution without a device-wide sync.
        choice = (filtered.softmax(-1) / torch.empty_like(filtered).exponential_()).argmax(1, keepdim=True)
        # Compare these unmodified event probabilities to a separate native prefill while scoring.
        norm = torch.logaddexp(scores[:, :self.ordinary].logsumexp(1, keepdim=True), scores.gather(1, boundary))
        return choice, scores.gather(1, choice) - norm

    def _start(self, row, prompt, path):
        """Run unpadded native prefill. Limit temporary workspace without changing context."""
        ids = torch.tensor([prompt + path if path else prompt], dtype=torch.long, device='cuda')
        cache = None
        for part in ids.split(512, dim=1):
            output = self.model.model(part, past_key_values=cache, use_cache=True)
            cache = output.past_key_values
        self.cache.import_row(row, cache, ids.size(1))
        self.used[row].zero_().scatter_(0, ids[0], True)
        self.boundary[row] = self.stop if self.close in path else self.close
        scores = self.model.lm_head(output.last_hidden_state[:, -1])
        choice, value = self._sample(scores, self.used[row:row + 1], self.boundary[row:row + 1])
        self.tokens[row].copy_(choice[0])
        return int(choice.item()), float(value.item())

    def _step(self):
        """Decode one token in each occupied lane. All tensors consumed on replay have stable addresses."""
        self.used.scatter_(1, self.tokens, True)
        self.boundary.masked_fill_(self.tokens == self.close, self.stop)
        result = self.model.model(self.tokens, attention_mask=self.cache.masks(), position_ids=self.cache.position,
                                  past_key_values=self.cache, use_cache=True)
        self.cache.position.add_(1)
        logits = self.model.lm_head(result.last_hidden_state[:, -1])
        choice, self.value = self._sample(logits, self.used, self.boundary)
        self.tokens.copy_(choice)

    def _advance(self):
        """Warm up on real tokens, then replay the same native layers over fresh caches."""
        if not self.warm:
            current = torch.cuda.current_stream()
            self.stream.wait_stream(current)
            with torch.cuda.stream(self.stream):
                self._step()
            current.wait_stream(self.stream)
            self.warm = True
            return
        if self.graph is None:
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=self.stream):
                self._step()
        self.graph.replay()

    @torch.inference_mode()
    def draw(self, prompts, paths, probabilities, remaining, pause, seed):
        """Refill finished lanes immediately. Keep full prefixes for the next cache size."""
        torch.cuda.manual_seed(seed)
        remaining = (i for i in remaining if len(prompts[i]) + len(paths[i]) < self.capacity)
        active = {}
        free = list(reversed(range(self.batch)))
        while not pause.is_set():
            while free and (index := next(remaining, None)) is not None:
                row = free.pop()
                first, value = self._start(row, prompts[index], paths[index])
                paths[index].append(first)
                probabilities[index].append(value)
                if first == self.stop or len(prompts[index]) + len(paths[index]) >= self.capacity:
                    free.append(row)
                else:
                    active[row] = index
            if not active:
                break
            self._advance()
            # Never keep a token after native EOS or let a full-context lane wrap its global cache.
            sampled = torch.cat((self.tokens.float(), self.value), dim=1).tolist()
            for row, index in list(active.items()):
                token, logp = sampled[row]
                paths[index].append(int(token))
                probabilities[index].append(logp)
                if token == self.stop or len(prompts[index]) + len(paths[index]) >= self.capacity:
                    free.append(row)
                    del active[row]
