"""Single-sequence CUDA decoding for training previews and standalone releases."""

import torch

from .model import DecodeCache, LanguageModel


class GraphDecode:
    """Decode one sequence while model weights remain fixed."""

    def __init__(self, model: LanguageModel, ids: torch.Tensor, *, fp16: bool) -> None:
        self.model = model
        self.cache = DecodeCache()
        self.fp16 = fp16
        self.token = ids.new_empty((1, 1))
        self.position = ids.new_full((1,), ids.size(1))
        self.graph = None
        self.stream = None
        with self._precision():
            self.logits = model.prefill(ids, self.cache)

    def _precision(self):
        """Capture casts inside the graph, never pointers into an autocast weight cache."""
        return torch.autocast("cuda", dtype=torch.float16, enabled=not self.fp16, cache_enabled=False)

    def _step(self) -> None:
        """Consume the token in the fixed input slot and advance the cache."""
        self.logits = self.model.forward_graph_token(self.token, self.cache, self.position)
        self.position.add_(1)

    def advance(self) -> None:
        """Update logits after sampling into self.token, within the remaining context."""
        if self.stream is None:
            # Use the first real incremental step to warm up the capture stream.
            current = torch.cuda.current_stream(self.token.device)
            self.stream = torch.cuda.Stream(device=self.token.device)
            self.stream.wait_stream(current)
            with torch.cuda.stream(self.stream), self._precision():
                self._step()
            current.wait_stream(self.stream)
            return
        if self.graph is None:
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=self.stream), self._precision():
                self._step()
        self.graph.replay()


def sample_next_token(logits: torch.Tensor, temperature: float, generator: torch.Generator,
                      *, out: torch.Tensor) -> int:
    """Sample the smallest prefix covering 92% of the top 50 tokens' mass."""
    scores, ids = logits.float().topk(min(50, logits.size(-1)), dim=-1)
    weights = scores.div_(temperature).softmax(dim=-1)
    # Mask by the preceding cumulative mass so the crossing token stays eligible.
    weights[..., 1:].masked_fill_(weights[..., :-1].cumsum(dim=-1) >= 0.92, 0.0)
    choice = torch.multinomial(weights, 1, generator=generator)
    # Write directly to the graph input; only the stop decision needs a host value.
    torch.gather(ids, -1, choice, out=out)
    return out.item()
