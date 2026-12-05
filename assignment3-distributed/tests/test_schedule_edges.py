from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch

from a3.train.schedule import WeightAverage, lr_ratio, wsd_decay_progress


def _average(scheme, baseline_tokens=7):
    raw = torch.nn.Parameter(torch.zeros(5))
    avg = WeightAverage(scheme, {'raw': SimpleNamespace(tensor=raw)}, baseline_tokens, block=2)
    return raw, avg


def _fill(raw, value):
    with torch.no_grad():
        raw.fill_(value)


def _assert_score(raw, avg, value):
    with avg.validation_weights():
        torch.testing.assert_close(raw, torch.full_like(raw, value))


@pytest.mark.parametrize('schedule,end', [('wsd_end', 1.), ('wsd_early', .8)])
def test_wsd_baseline_and_custom_start_share_mtp_decay(schedule, end):
    for start, kwargs in ((.6, {}), (.5, {'wsd_start': .5})):
        for elapsed, decay in ((.01, 0.), (start, 0.), ((start + end) / 2, .5), (end, 1.), (1.2, 1.)):
            assert wsd_decay_progress(elapsed, schedule, **kwargs) == pytest.approx(decay)
            expected = .5 if elapsed < .02 else 1. - .9 * decay
            assert lr_ratio(elapsed, schedule, **kwargs) == pytest.approx(expected)
    assert wsd_decay_progress(1., 'cosine', wsd_start=.5) == 0.
    assert lr_ratio(.8, 'cosine', wsd_start=.5) == lr_ratio(.8, 'cosine')


@pytest.mark.parametrize('start', [float('nan'), .019, .8])
def test_wsd_early_rejects_invalid_start_even_during_warmup(start):
    with pytest.raises(ValueError, match='wsd_start'):
        lr_ratio(.01, 'wsd_early', start)


def test_legacy_ema_checkpoint_preserves_baseline_scoring():
    raw, avg = _average('ema')
    avg.load_state_dict({'scheme': 'ema', 'ema': {'raw': torch.full_like(raw, 2.)}, 'lawa': []})
    _fill(raw, 4.)
    avg.after_update(700)
    assert avg.weight_source == 'ema'
    _assert_score(raw, avg, 3.)
    torch.testing.assert_close(raw, torch.full_like(raw, 4.))


def test_tail_ema_snapshots_at_boundary_then_uses_global_token_half_life():
    raw, avg = _average('tail_ema')
    _fill(raw, 50.)
    avg.after_update(112, progress=.749)
    assert avg.weight_source == 'raw'
    _assert_score(raw, avg, 50.)

    _fill(raw, 2.)
    avg.after_update(112, progress=.75)
    assert avg.weight_source == 'tail_ema'
    _assert_score(raw, avg, 2.)

    _fill(raw, 10.)
    avg.after_update(32, progress=.8)
    avg.after_update(80, progress=.9)
    _assert_score(raw, avg, 6.)
    torch.testing.assert_close(raw, torch.full_like(raw, 10.))


def test_tail_lawa_uses_last_four_distinct_steps_and_rolls_back_failed_validation():
    raw, avg = _average('tail_lawa')
    address = raw.data_ptr()
    _fill(raw, 99.)
    avg.after_update(7, progress=.74)
    avg.before_validation(1)
    assert avg.weight_source == 'raw'
    _assert_score(raw, avg, 99.)

    for step in range(2, 8):
        _fill(raw, float(step))
        avg.after_update(7, progress=.75)
        avg.before_validation(step)
        if step < 6:
            _assert_score(raw, avg, (2 + step) / 2)
        _fill(raw, 99.)
        avg.before_validation(step)
    assert avg.weight_source == 'tail_lawa'
    with pytest.raises(RuntimeError, match='validation failed'), avg.validation_weights():
        torch.testing.assert_close(raw, torch.full_like(raw, 5.5))
        raise RuntimeError('validation failed')
    torch.testing.assert_close(raw, torch.full_like(raw, 99.))
    assert raw.data_ptr() == address


@pytest.mark.parametrize('scheme', ['tail_ema', 'tail_lawa'])
@pytest.mark.parametrize('checkpoint_step', [1, 2, 3])
def test_tail_average_checkpoint_rollback_matches_uninterrupted(scheme, checkpoint_step):
    live_raw, live = _average(scheme)
    ref_raw, ref = _average(scheme)
    progress = [.70, .75, .83, .95, 1.]
    for i in range(checkpoint_step):
        for raw, avg in ((live_raw, live), (ref_raw, ref)):
            _fill(raw, float(i))
            avg.after_update(10 * (i + 1), progress[i])
            if i < checkpoint_step - 1:
                avg.before_validation(i + 1)
    saved = deepcopy(live.state_dict())

    _fill(live_raw, 999.)
    live.after_update(100, progress=.99)
    live.before_validation(8)
    live.load_state_dict(saved)
    _fill(live_raw, float(checkpoint_step - 1))

    for step in range(checkpoint_step, len(progress) + 1):
        for raw, avg in ((live_raw, live), (ref_raw, ref)):
            if step > checkpoint_step:
                _fill(raw, float(step - 1))
                avg.after_update(10 * step, progress[step - 1])
            avg.before_validation(step)
        assert live.weight_source == ref.weight_source
        with live.validation_weights(), ref.validation_weights():
            torch.testing.assert_close(live_raw, ref_raw, rtol=0, atol=0)


def test_weight_average_rejects_bad_snapshot_without_partial_ema_write():
    first, second = (torch.nn.Parameter(torch.full((2,), value)) for value in (1., 2.))
    params = {'first': SimpleNamespace(tensor=first), 'second': SimpleNamespace(tensor=second)}
    avg = WeightAverage('ema', params, 7)
    bad = {'scheme': 'ema', 'active': True, 'ema': {'first': torch.full((2,), 99.), 'second': torch.zeros(1)}, 'lawa': []}
    _fill(first, 3.)
    _fill(second, 4.)
    for validate in (avg.validate_state_dict, avg.load_state_dict):
        with pytest.raises(ValueError, match='second'):
            validate(bad)
        with avg.validation_weights():
            torch.testing.assert_close(first, torch.ones(2))
            torch.testing.assert_close(second, torch.full((2,), 2.))
        torch.testing.assert_close(first, torch.full((2,), 3.))
        torch.testing.assert_close(second, torch.full((2,), 4.))


def test_tail_lawa_rejects_duplicate_checkpoint_steps_without_replacing_window():
    raw, avg = _average('tail_lawa')
    avg.after_update(7, progress=.75)
    _fill(raw, 2.)
    avg.before_validation(2)
    _fill(raw, 4.)
    avg.before_validation(3)
    bad = {**avg.state_dict(), 'lawa': [(2, {'raw': torch.full_like(raw, 99.)})] * 2}
    with pytest.raises(ValueError, match='strictly increasing'):
        avg.load_state_dict(bad)
    _assert_score(raw, avg, 3.)
