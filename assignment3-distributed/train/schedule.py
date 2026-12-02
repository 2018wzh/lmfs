import contextlib
import math
import time

import torch

BUDGET_SECONDS = 28_800
VALID_EVERY = 900


class TrainingClock:
    def __init__(self, entry_wall, entry_monotonic, prior=None):
        self.entry_monotonic = entry_monotonic
        self.start_utc = entry_wall if prior is None else prior['start_utc']
        self.floor = 0.0 if prior is None else max(prior['elapsed_seconds'], entry_wall - self.start_utc)
        self.last = self.floor

    def elapsed(self):
        self.last = max(self.last, self.floor + time.monotonic() - self.entry_monotonic, time.time() - self.start_utc)
        return self.last

    def state_dict(self):
        return {'start_utc': self.start_utc, 'elapsed_seconds': self.elapsed()}


def lr_ratio(progress, schedule):
    progress = min(max(progress, 0.0), 1.0)
    if progress < 0.02:
        return progress / 0.02
    if schedule == 'cosine':
        return 0.1 + 0.45 * (1 + math.cos(math.pi * (progress - 0.02) / 0.98))
    if schedule in ('wsd_end', 'wsd_early'):
        end = 1.0 if schedule == 'wsd_end' else 0.8
        return 1.0 - 0.9 * min(1, max(0, (progress - 0.6) / (end - 0.6)))
    raise ValueError(f'Invalid LR schedule {schedule}')


def accum_at(preset, progress):
    if preset.batch_schedule == 'warm' and progress < 0.1:
        return max(1, preset.accum // 2)
    if preset.batch_schedule == 'grow' and progress >= 0.6:
        return 2 * preset.accum
    return preset.accum


def last8(history):
    seen = set()
    losses = []
    for record in sorted(history, key=lambda r: r['elapsed_seconds']):
        step = record['step']
        if (not 0 <= record['elapsed_seconds'] <= BUDGET_SECONDS or record.get('formal') is not True
                or step <= 0 or step in seen or not math.isfinite(record['loss'])):
            continue
        seen.add(step)
        losses.append(record['loss'])
    return math.fsum(losses[-8:]) / 8 if len(losses) >= 8 else None


class WeightAverage:
    def __init__(self, scheme, params, baseline_tokens, *, block=1 << 20):
        self.scheme, self.params, self.block = scheme, params, block
        self.half_life = 100 * baseline_tokens
        self.ema = self._snapshot() if scheme == 'ema' else None
        self.lawa = []

    @torch.no_grad()
    def _snapshot(self, device='cpu'):
        return {k: rec.tensor.detach().to(device=device, copy=True) for k, rec in self.params.items()}

    @torch.no_grad()
    def after_update(self, tokens):
        if self.ema is not None:
            rate = -math.expm1(-math.log(2) * tokens / self.half_life)
            for key, avg in self.ema.items():
                src = self.params[key].tensor.detach().view(-1)
                for a, p in zip(avg.view(-1).split(self.block), src.split(self.block), strict=True):
                    a.lerp_(p.to(a.device), rate)

    def before_validation(self, step):
        if self.scheme == 'lawa' and (not self.lawa or step > self.lawa[-1][0]):
            if len(self.lawa) == 4:
                self.lawa.pop(0)
            self.lawa.append((step, self._snapshot()))

    @contextlib.contextmanager
    @torch.no_grad()
    def validation_weights(self):
        if self.scheme == 'raw':
            yield
            return
        raw_weights = self._snapshot()
        try:
            for name, record in self.params.items():
                sources = [self.ema[name]] if self.ema is not None else [sample[name] for _, sample in self.lawa]
                for offset in range(0, record.tensor.numel(), self.block):
                    end = offset + self.block
                    view = record.tensor.view(-1)[offset:end]
                    view.copy_(sources[0].view(-1)[offset:end])
                    if len(sources) > 1:
                        view.mul_(1.0 / len(sources))
                        for value in sources[1:]:
                            view.add_(value.view(-1)[offset:end].to(view.device), alpha=1.0 / len(sources))
            yield
        finally:
            for name, rec in self.params.items():
                rec.tensor.copy_(raw_weights[name])

    def state_dict(self):
        return {'scheme': self.scheme, 'ema': self.ema, 'lawa': self.lawa}

    def load_state_dict(self, state):
        if state['scheme'] != self.scheme:
            raise ValueError('Checkpoint uses a different scoring weight policy')
        if self.ema is not None:
            for name, tensor in state['ema'].items():
                self.ema[name].copy_(tensor)
        self.lawa = state['lawa']
