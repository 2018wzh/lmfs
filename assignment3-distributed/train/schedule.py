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


def wsd_decay_progress(progress, schedule, wsd_start=.6):
    if schedule == 'cosine':
        return 0.0
    if schedule not in ('wsd_end', 'wsd_early'):
        raise ValueError(f'Invalid LR schedule {schedule}')
    end = 1.0 if schedule == 'wsd_end' else 0.8
    if not 0.02 <= wsd_start < end:
        raise ValueError(f'wsd_start must be at least 0.02 and less than {end}')
    return min(1.0, max(0.0, (progress - wsd_start) / (end - wsd_start)))


def lr_ratio(progress, schedule, wsd_start=.6):
    progress = min(max(progress, 0.0), 1.0)
    decay = wsd_decay_progress(progress, schedule, wsd_start)
    if progress < 0.02:
        return progress / 0.02
    if schedule == 'cosine':
        return 0.1 + 0.45 * (1 + math.cos(math.pi * (progress - 0.02) / 0.98))
    return 1.0 - 0.9 * decay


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
        if scheme not in ('raw', 'ema', 'lawa', 'tail_ema', 'tail_lawa'):
            raise ValueError(f'Invalid scoring weight policy {scheme}')
        self.scheme, self.params, self.block = scheme, params, block
        self.active = scheme in ('ema', 'lawa')
        self.half_life = (16 if scheme == 'tail_ema' else 100) * baseline_tokens
        self.ema = self._snapshot() if scheme == 'ema' else None
        self.lawa = []

    @torch.no_grad()
    def _snapshot(self, device='cpu'):
        return {k: rec.tensor.detach().to(device=device, copy=True) for k, rec in self.params.items()}

    @torch.no_grad()
    def after_update(self, tokens, progress=0.):
        if not self.active and self.scheme in ('tail_ema', 'tail_lawa'):
            if progress < .75:
                return
            if self.scheme == 'tail_ema':
                self.ema = self._snapshot(device=None)
            self.active = True
            return
        if self.ema is not None:
            rate = -math.expm1(-math.log(2) * tokens / self.half_life)
            for key, avg in self.ema.items():
                src = self.params[key].tensor.detach().view(-1)
                for a, p in zip(avg.view(-1).split(self.block), src.split(self.block), strict=True):
                    a.lerp_(p.to(a.device), rate)

    def before_validation(self, step):
        if self.active and self.scheme in ('lawa', 'tail_lawa') and (not self.lawa or step > self.lawa[-1][0]):
            if len(self.lawa) == 4:
                self.lawa.pop(0)
            self.lawa.append((step, self._snapshot()))

    @property
    def weight_source(self):
        return self.scheme if self.ema is not None or self.lawa else 'raw'

    @contextlib.contextmanager
    @torch.no_grad()
    def validation_weights(self):
        if self.weight_source == 'raw':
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
        return {'scheme': self.scheme, 'active': self.active, 'ema': self.ema, 'lawa': self.lawa}

    def validate_state_dict(self, state):
        if not isinstance(state, dict) or state.get('scheme') != self.scheme:
            raise ValueError('Checkpoint uses a different scoring weight policy')
        tail = self.scheme in ('tail_ema', 'tail_lawa')
        fields = {'scheme', 'active', 'ema', 'lawa'}
        if state.keys() != fields and (tail or state.keys() != fields - {'active'}):
            raise ValueError('Invalid checkpoint weight-average keys')

        legacy_active = self.scheme != 'raw'
        active = state.get('active', legacy_active)
        if type(active) is not bool or (not tail and active != legacy_active):
            raise ValueError('Invalid checkpoint weight-average activation')

        ema, lawa = state['ema'], state['lawa']
        if active and self.scheme in ('ema', 'tail_ema'):
            self._validate_snapshot(ema)
        elif ema is not None:
            raise ValueError('Unexpected checkpoint EMA')

        if not isinstance(lawa, (list, tuple)) or len(lawa) > 4:
            raise ValueError('Invalid checkpoint LAWA window')
        if lawa and not (active and self.scheme in ('lawa', 'tail_lawa')):
            raise ValueError('Unexpected checkpoint LAWA snapshots')
        last_step = -1
        for entry in lawa:
            if not isinstance(entry, (tuple, list)) or len(entry) != 2:
                raise ValueError('Invalid checkpoint LAWA snapshot')
            step, snapshot = entry
            if type(step) is not int or step <= last_step:
                raise ValueError('Checkpoint LAWA steps must be nonnegative and strictly increasing')
            self._validate_snapshot(snapshot)
            last_step = step

    def _validate_snapshot(self, snapshot):
        if not isinstance(snapshot, dict) or snapshot.keys() != self.params.keys():
            raise ValueError('Checkpoint weight-average parameter keys mismatch')
        for name, param in self.params.items():
            value = snapshot[name]
            if (not isinstance(value, torch.Tensor) or value.is_meta or value.layout != torch.strided
                    or value.shape != param.tensor.shape or value.dtype != param.tensor.dtype
                    or not value.is_contiguous()):
                raise ValueError(f'Invalid checkpoint weight-average tensor: {name}')

    def load_state_dict(self, state):
        self.validate_state_dict(state)
        ema = state['ema']
        if ema is not None:
            ema = {name: value.detach().to(
                device=self.params[name].tensor.device if self.scheme == 'tail_ema' else 'cpu', copy=True)
                for name, value in ema.items()}
        lawa = [(step, {name: value.detach().cpu() for name, value in snapshot.items()})
                for step, snapshot in state['lawa']]
        self.active, self.ema, self.lawa = state.get('active', self.scheme != 'raw'), ema, lawa
