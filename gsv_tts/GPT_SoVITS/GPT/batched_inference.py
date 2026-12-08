import torch
from torch.nn.utils.rnn import pad_sequence
from tqdm import tqdm

from .utils import sample


def select_bucket(buckets, length):
    for bucket in buckets:
        if length <= bucket.max_kv_cache:
            return bucket
    raise ValueError(f"GPT prefix length {length} exceeds the KV cache capacity {buckets[-1].max_kv_cache}")


class BatchedInference:
    @torch.inference_mode()
    def infer_batched(
        self, x: list[torch.LongTensor], y: list[torch.LongTensor],
        bert_feature: list[torch.LongTensor], top_k: int = 15, top_p: float = 1.0,
        temperature: float = 1.0, repetition_penalty: float = 1.35, check_interval: int = 5,
    ):
        if check_interval < 1:
            raise ValueError("check_interval must be positive")
        count = len(x)
        device = x[0].device
        sizes = sorted(self.cuda_graph_buckets)
        batch_size = next((size for size in sizes if size >= count), sizes[-1])
        buckets = self.cuda_graph_buckets[batch_size]
        largest = buckets[-1]
        capacity = largest.max_kv_cache
        prefix_lengths = [phones.size(0) + prompt.size(0) for phones, prompt in zip(x, y)]
        select_bucket(buckets, max(prefix_lengths))

        # K/V and their lengths share storage across all buckets of this batch size.
        lengths = largest.kv_cache_len
        lengths.zero_()
        slots = torch.arange(batch_size, device=device)
        text_lengths = torch.zeros_like(lengths)
        pe = (self.ar_audio_position.alpha * self.ar_audio_position.pe).transpose(0, 1)
        mask = getattr(largest, "decode_attn_mask", None)
        if mask is not None:
            mask.zero_()
            positions = torch.arange(capacity, device=device)

        # The prefill already predicts one token, even when the prefix fills the cache.
        tokens = torch.empty((batch_size, capacity + 1), dtype=torch.long, device=device)
        samples = torch.zeros((batch_size, 1), dtype=torch.long, device=device)
        # Batch sampling currently takes no token history, so repetition_penalty is inactive.
        sampling = dict(top_k=top_k, top_p=top_p, temperature=temperature, repetition_penalty=repetition_penalty)

        def prefill(first_slot, first_request, size):
            rows = slice(first_slot, first_slot + size)
            requests = slice(first_request, first_request + size)
            lens = prefix_lengths[requests]
            bucket = select_bucket(buckets, max(lens))
            phones = x[requests]
            prompts = y[requests]
            features = bert_feature[requests]
            text_lengths[rows] = torch.tensor([p.size(0) for p in phones], device=device)
            if size == 1:
                xy, attention = self.process_single_data(
                    phones[0].unsqueeze(0), prompts[0].unsqueeze(0), features[0].unsqueeze(0)
                )
            else:
                xy, last_token, attention = self.process_batch_data(
                    pad_sequence(phones, batch_first=True), pad_sequence(prompts, batch_first=True),
                    pad_sequence(features, batch_first=True), text_lengths[rows, None],
                    torch.tensor([p.size(0) for p in prompts], device=device)[:, None],
                )
            hidden = self.t2s_transformer.process_prompt(
                xy, bucket.k_cache[:, rows], bucket.v_cache[:, rows], lengths[rows], attention
            )
            lengths[rows] = torch.tensor(lens, device=device)
            logits = self.ar_predict_layer(hidden[:, -1] if size == 1 else hidden[last_token])
            first = sample(logits[:, :-1], **sampling)[0]
            samples[rows] = first
            tokens[slots[rows], lengths[rows]] = first[:, 0]
            if mask is not None:
                mask[rows] = (positions < lengths[rows, None])[:, None, None, :]

        next_request = min(count, batch_size)
        prefill(0, 0, next_request)
        origins = list(range(next_request)) + [None] * (batch_size - next_request)
        # Host cursors let the scheduler pick a bucket without synchronizing each token.
        cursors = prefix_lengths[:next_request] + [0] * (batch_size - next_request)
        segments = []
        completed = []
        with tqdm(total=1000) as progress:
            while len(completed) < count:
                longest = max(cursors)
                steps = min(check_interval, capacity - longest)
                bucket = select_bucket(buckets, longest + steps)
                seen_eos = torch.zeros(batch_size, dtype=torch.bool, device=device)
                for _ in range(steps):
                    if progress.n == 1000:
                        progress.refresh()
                        progress.fp.write("\n")
                        progress.reset()
                    xy = self.ar_audio_embedding(samples) * self.ar_audio_position.x_scale + pe[lengths - text_lengths]
                    hidden = self._decode_step(xy, bucket)
                    logits = self.ar_predict_layer(hidden[:, -1])
                    samples = sample(logits, **sampling)[0]
                    tokens[slots, lengths] = samples[:, 0]
                    seen_eos |= samples[:, 0] == self.EOS
                    progress.update()

                for slot, ended in enumerate(seen_eos.tolist()):
                    cursors[slot] += steps
                    request = origins[slot]
                    if request is None:
                        # Inactive rows also advance inside the fixed-size graph.
                        if cursors[slot] == capacity:
                            cursors[slot] = 0
                            lengths[slot] = 0
                        continue
                    if not ended and cursors[slot] < capacity:
                        continue

                    segment = tokens[slot, prefix_lengths[request]:cursors[slot] + 1]
                    if ended:
                        first_eos = (segment == self.EOS).nonzero()[0, 0].item()
                        segment = segment[:first_eos]
                    segments.append(segment.clone())
                    completed.append(request)

                    if next_request < count:
                        prefill(slot, next_request, 1)
                        origins[slot] = next_request
                        cursors[slot] = prefix_lengths[next_request]
                        next_request += 1
                    else:
                        origins[slot] = None
                        cursors[slot] = 0
                        lengths[slot] = 0
                        text_lengths[slot] = 0

        return segments, torch.tensor(completed, device=device)
