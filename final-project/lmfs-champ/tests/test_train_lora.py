import sys
from pathlib import Path
import pytest

torch=pytest.importorskip('torch')
from torch import nn
from torch.nn import functional as F
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from train.train_lora import supervision, selected_ce, choice_ids, target_groups


def test_selected_ce_value_and_gradient():
    torch.manual_seed(4);a=torch.randn(2,5,11,requires_grad=True);b=a.detach().clone().requires_grad_()
    y=torch.tensor([[-100,-100,3,2,-100],[-100,4,-100,1,7]])
    pos=(y[:,1:]!=-100).any(0).nonzero().flatten()
    actual=selected_ce(a[:,pos],y,pos).mean()
    expected=torch.stack([F.cross_entropy(b[i,:-1],y[i,1:],ignore_index=-100) for i in range(2)]).mean()
    actual.backward();expected.backward();torch.testing.assert_close(actual,expected);torch.testing.assert_close(a.grad,b.grad)


def test_mask_and_choice():
    ids,labels=supervision([1,2,3],[7,8],9,6);assert ids==[1,2,3,7,8,9];assert labels==[-100,-100,-100,7,8,9]
    with pytest.raises(ValueError):supervision([1,2,3],[7,8],9,5)
    assert supervision([1,2],[7],9,3,True)[1]==[-100,-100,7]
    logits=torch.randn(1,1,32,requires_grad=True);y=torch.tensor([[-100,18]])
    got=selected_ce(logits,y,torch.tensor([0]),[17,18,21]).mean();expected=F.cross_entropy(logits[0,:, [17,18,21]],torch.tensor([1]));torch.testing.assert_close(got,expected)
    assert choice_ids({'prefix':'[PICK]','prompt':'可选格：2、5、9'})==(17,20,24)


class Fake(nn.Module):
    def named_modules(self,*args,**kwargs):
        linear=nn.Linear(1,1)
        for i in range(32):
            base=f'model.language_model.layers.{i}.'
            for n in ('gate_proj','up_proj','down_proj'):yield base+'mlp.'+n,linear
            if (i+1)%4==0:
                for n in ('q_proj','k_proj','v_proj','o_proj'):yield base+'self_attn.'+n,linear
            else:
                for n in ('in_proj_qkv','in_proj_z','out_proj'):yield base+'linear_attn.'+n,linear
        for i in range(20,24):
            for n in ('attn.qkv','attn.proj','mlp.linear_fc1','mlp.linear_fc2'):yield f'model.visual.blocks.{i}.{n}',linear
        for i in (1,2):yield f'model.visual.merger.linear_fc{i}',linear


def test_exact_groups():
    assert len(target_groups(Fake(),'v1'))==200
    groups=target_groups(Fake(),'exp_b');assert len(groups)==218
    assert list(groups.values()).count((16,32,2e-5))==16
    assert list(groups.values()).count((32,64,5e-5))==2


def test_canonical_visual_export(tmp_path):
    import json
    import struct
    from safetensors.torch import save_file,load_file
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'train'))
    from merge_lora import canonicalize_export
    base=tmp_path/'base';out=tmp_path/'out';base.mkdir();out.mkdir()
    old='model.language_model.visual.blocks.20.attn.qkv.weight'
    new='model.visual.blocks.20.attn.qkv.weight'
    (base/'model.safetensors.index.json').write_text(json.dumps({'weight_map':{new:'model.safetensors'}}))
    value=torch.arange(6).reshape(2,3);save_file({old:value},str(out/'model.safetensors'))
    result=canonicalize_export(out,base);assert result['renamed_visual_keys']==1 and not result['missing']
    torch.testing.assert_close(load_file(str(out/'model.safetensors'))[new],value)
    assert canonicalize_export(out,base)['renamed_visual_keys']==0

def test_sampler_resume_order():
    from train.train_lora import epoch_indices, SEED
    from torch.utils.data.distributed import DistributedSampler
    rows = list(range(24))
    for rank in (0,1):
        sampler = DistributedSampler(rows, num_replicas=2, rank=rank, shuffle=True, seed=SEED)
        original = epoch_indices(sampler, 0, 0)
        assert epoch_indices(sampler, 0, 5) == original[5:]
        assert epoch_indices(sampler, 1, 0) != original


def test_atomic_rotation(tmp_path):
    from train.train_lora import atomic_checkpoint, rotate_checkpoints
    def write(path):
        (path/'state').write_text('complete')
    for step in range(5):
        atomic_checkpoint(tmp_path/f'checkpoint-step-{step:09d}',write)
    atomic_checkpoint(tmp_path/'checkpoint-epoch-000001',write)
    rotate_checkpoints(tmp_path,3)
    assert len(list(tmp_path.glob('checkpoint-step-*'))) == 3
    assert (tmp_path/'checkpoint-epoch-000001'/'state').read_text() == 'complete'
    def fail(path):
        write(path)
        raise RuntimeError('interrupted')
    with pytest.raises(RuntimeError):
        atomic_checkpoint(tmp_path/'broken',fail)
    assert not (tmp_path/'broken').exists()
    assert not list(tmp_path.glob('.checkpoint-*'))


def test_load_directory(tmp_path):
    import json
    from train.train_lora import load_rows
    for name in ('z','a'):
        (tmp_path/f'{name}.jsonl').write_text(json.dumps({'id':name,'image':'','prompt':name,'target':'x','meta':{'private':'secret'}})+'\n')
    rows,root,digest=load_rows(tmp_path)
    assert [r['id'] for r in rows]==['a','z']
    assert root==tmp_path and len(digest)==64


def test_read_only_export(tmp_path):
    import json
    from safetensors.torch import save_file
    from train.merge_lora import canonicalize_export
    base=tmp_path/'base';out=tmp_path/'out';base.mkdir();out.mkdir()
    key='model.visual.weight'
    index={'weight_map':{key:'model.safetensors'}}
    for root in (base,out):
        (root/'model.safetensors.index.json').write_text(json.dumps(index))
    save_file({key:torch.ones(1)},str(out/'model.safetensors'))
    before={p.name:(p.read_bytes(),p.stat().st_mtime_ns) for p in out.iterdir()}
    canonicalize_export(out,base,read_only=True)
    assert before=={p.name:(p.read_bytes(),p.stat().st_mtime_ns) for p in out.iterdir()}

def test_merge_comparison_positions():
    from train.merge_lora import compare
    logits=torch.tensor([[[1.,2.,3.],[4.,5.,6.]]])
    changed=logits.clone()
    changed[0,1,2]+=2
    positions=torch.tensor([3,7])
    targets=torch.tensor([[1,2]])
    result=compare([('code',logits,positions,targets)],[('code',changed,positions,targets)])
    detail=result['fixtures'][0]
    assert detail['causal_position']==7 and detail['max_difference_token']==2
    assert detail['target_token']==2 and detail['target_probability_delta']>0
    assert detail['original_top_ids']==[2,1]


def test_apply_adapter_scale():
    from train.merge_lora import apply_adapter_scale

    class FakeLoraLinear(nn.Module):
        def __init__(self, in_f=4, out_f=3, r=2, lora_alpha=4):
            super().__init__()
            self.base = nn.Linear(in_f, out_f, bias=False)
            self.lora_A = nn.ModuleDict({'default': nn.Linear(in_f, r, bias=False)})
            self.lora_B = nn.ModuleDict({'default': nn.Linear(r, out_f, bias=False)})
            self.scaling = {'default': lora_alpha / r}

        def merged_weight(self):
            dW = self.lora_B['default'].weight @ self.lora_A['default'].weight * self.scaling['default']
            return self.base.weight + dW

    torch.manual_seed(7)
    m_full = FakeLoraLinear()
    m_scaled = FakeLoraLinear()
    m_scaled.load_state_dict(m_full.state_dict())
    base_w = m_full.base.weight.detach().clone()

    # scale == 1.0 must be an exact no-op
    assert apply_adapter_scale(m_full, 1.0) == 0
    full_delta = m_full.merged_weight().detach() - base_w

    # scale == 0.75 must scale merged delta by 0.75, NOT 0.5625
    assert apply_adapter_scale(m_scaled, 0.75) == 1
    scaled_delta = m_scaled.merged_weight().detach() - base_w

    torch.testing.assert_close(scaled_delta, 0.75 * full_delta, rtol=1e-6, atol=1e-6)
    assert not torch.allclose(scaled_delta, (0.75 ** 2) * full_delta, rtol=1e-3, atol=1e-4)

    with pytest.raises(ValueError):
        apply_adapter_scale(m_full, float('nan'))


def test_lr_override_and_config_hash():
    import argparse
    from train.train_lora import inject, training_config_hash

    groups_v1 = target_groups(Fake(), 'v1', lr=7e-5)
    assert len(groups_v1) == 200
    assert all(g[2] == 7e-5 for g in groups_v1.values())

    groups_b = target_groups(Fake(), 'exp_b', lr=7e-5)
    assert list(groups_b.values()).count((16, 32, 2e-5)) == 16
    assert list(groups_b.values()).count((32, 64, 5e-5)) == 2
    assert sum(1 for g in groups_b.values() if g[2] == 7e-5) == 200

    class TinyFake(Fake):
        def __init__(self):
            super().__init__()
            self._mods = {}
            for i in range(32):
                base = f'model.language_model.layers.{i}.'
                for n in ('gate_proj', 'up_proj', 'down_proj'):
                    self._mods[base + 'mlp.' + n] = nn.Linear(2, 2, bias=False)
                if (i + 1) % 4 == 0:
                    for n in ('q_proj', 'k_proj', 'v_proj', 'o_proj'):
                        self._mods[base + 'self_attn.' + n] = nn.Linear(2, 2, bias=False)
                else:
                    for n in ('in_proj_qkv', 'in_proj_z', 'out_proj'):
                        self._mods[base + 'linear_attn.' + n] = nn.Linear(2, 2, bias=False)
            self.mod_dict = nn.ModuleDict({k.replace('.', '__'): v for k, v in self._mods.items()})

        def named_modules(self, memo=None, prefix='', remove_duplicate=True):
            yield prefix, self
            for name, mod in self._mods.items():
                yield name, mod

    try:
        import peft  # noqa: F401
        _, opt_groups, stats = inject(TinyFake(), 'v1', lr=7e-5)
        optimizer = torch.optim.AdamW(opt_groups, weight_decay=0.01)
        assert optimizer.param_groups[0]['lr'] == pytest.approx(7e-5)
        assert str(7e-5) in stats['groups']
        assert stats['groups'][str(7e-5)]['modules'] == 200
    except ImportError:
        pass

    args_default = argparse.Namespace(
        model='m', mode='v1', grad_accum=1, max_length=1024,
        task_weights={}, choice_loss=False, overfit=False, smoke=False, lr=1e-4,
    )
    args_v2 = argparse.Namespace(**{**vars(args_default), 'lr': 7e-5})
    assert training_config_hash(args_default, 2, 100) != training_config_hash(args_v2, 2, 100)


def test_init_adapter_from_mutual_exclusion_and_validation(tmp_path):
    import argparse
    from train.train_lora import load_adapter_weights_only, training_config_hash, validate_adapter_init_args

    # Mutually exclusive with --resume-from
    validate_adapter_init_args(None, None)
    validate_adapter_init_args(tmp_path / 'a', None)
    validate_adapter_init_args(None, tmp_path / 'b')
    with pytest.raises(ValueError, match='mutually exclusive'):
        validate_adapter_init_args(tmp_path / 'a', tmp_path / 'b')

    # Missing dir or empty adapter dir must fail cleanly
    with pytest.raises(FileNotFoundError):
        load_adapter_weights_only(nn.Linear(2, 2), tmp_path / 'missing_dir')
    empty_dir = tmp_path / 'empty_adapter'
    empty_dir.mkdir()
    with pytest.raises(FileNotFoundError):
        load_adapter_weights_only(nn.Linear(2, 2), empty_dir)
    bad_bin = tmp_path / 'bad_adapter'
    bad_bin.mkdir()
    torch.save({'not_a_lora_key': torch.ones(2)}, bad_bin / 'adapter_model.bin')
    with pytest.raises(ValueError, match='No LoRA keys'):
        load_adapter_weights_only(nn.Linear(2, 2), bad_bin)

    # Config hash changes when init_adapter_from is set
    args_base = argparse.Namespace(
        model='m', mode='v1', grad_accum=1, max_length=1024,
        task_weights={}, choice_loss=False, overfit=False, smoke=False, lr=2e-5,
        init_adapter_from=None,
    )
    args_init = argparse.Namespace(**{**vars(args_base), 'init_adapter_from': tmp_path / 'v25_adapter'})
    assert training_config_hash(args_base, 2, 100) != training_config_hash(args_init, 2, 100)


def test_build_v3_dataset_quotas_leakage_and_images(tmp_path):
    import json
    from train.build_v3_dataset import (
        V25_REPLAY_QUOTAS,
        V3_NEW_QUOTAS,
        _classify_v3_bucket,
        assert_unseen_target_sets_disjoint,
        audit_leakage,
        build_v3_dataset,
        copy_image_namespaced,
        dedup_exact_prompt_target,
        get_unseen_12_primary_set,
        get_unseen_12_target_set,
        load_bank_fingerprints,
        load_object_primary_names,
        load_object_target_set,
    )

    assert sum(V3_NEW_QUOTAS.values()) == 5152
    assert sum(V25_REPLAY_QUOTAS.values()) == 8000

    # Real 60-target disjoint assertion (Stage 1 12 + Stage 2 48 = 60)
    real_unseen_48_path = Path(__file__).resolve().parents[1] / 'experiments' / 'object20' / 'unseen_targets_48.json'
    unseen_12_primary = get_unseen_12_primary_set()
    unseen_12_all = get_unseen_12_target_set()
    unseen_48_primary = load_object_primary_names(real_unseen_48_path)
    assert_unseen_target_sets_disjoint(unseen_12_primary, unseen_48_primary)
    assert '考拉' in unseen_12_primary and '树袋熊' in unseen_12_all
    assert '企鹅' not in unseen_12_primary and '企鹅' in unseen_48_primary

    # Object bucket classification from kind="object" + prefix
    assert _classify_v3_bucket({'kind': 'object', 'prefix': '[ASK]'}) == 'object_ask'
    assert _classify_v3_bucket({'kind': 'object', 'prefix': '[GUESS]'}) == 'object_guess'

    # Exact (prompt, target) dedup allows same prompt with DIFFERENT valid targets
    deduped, dropped = dedup_exact_prompt_target([
        {'prompt': 'p1', 'target': 't1'},
        {'prompt': 'p1', 'target': 't1'},
        {'prompt': 'p1', 'target': 't2'},
    ])
    assert dropped == 1 and len(deduped) == 2

    # FAIL CLOSED on missing/empty leakage indexes
    with pytest.raises((ValueError, FileNotFoundError)):
        load_bank_fingerprints(None)
    empty_banks = tmp_path / 'empty_banks'
    empty_banks.mkdir()
    with pytest.raises(ValueError, match='No cards.json'):
        load_bank_fingerprints(empty_banks)
    empty_obj = tmp_path / 'empty_obj.json'
    empty_obj.write_text(json.dumps({'targets': []}), encoding='utf-8')
    with pytest.raises(ValueError, match='0 entries'):
        load_object_target_set(empty_obj)

    # Create synthetic benchmark bank
    banks_dir = tmp_path / 'banks' / 'bank_01'
    banks_dir.mkdir(parents=True)
    bank_cards = [
        {'kind': 'poem', 'prompt': '床前明月光，下一句是什么？'},
        {'kind': 'code', 'prompt': 'Write function\n\ndef secret_fn(x, y):'},
    ]
    (banks_dir / 'cards.json').write_text(json.dumps(bank_cards, ensure_ascii=False), encoding='utf-8')
    bank_fps = load_bank_fingerprints(tmp_path / 'banks')

    # Synthetic object_train and unseen_48
    obj_train_path = tmp_path / 'obj_train.json'
    obj_train_path.write_text(
        json.dumps({'targets': [{'name': '微波炉', 'aliases': []}]}, ensure_ascii=False),
        encoding='utf-8',
    )
    unseen_48_path = tmp_path / 'unseen_48.json'
    unseen_48_path.write_text(
        json.dumps({'targets': [{'name': '企鹅', 'aliases': ['南极鸟']}]}, ensure_ascii=False),
        encoding='utf-8',
    )
    unseen_48 = load_object_target_set(unseen_48_path)

    # Leakage audit MUST hard-fail on benchmark bank prompt overlap
    with pytest.raises(ValueError, match='bank_prompt'):
        audit_leakage(
            [{'id': 'r1', 'kind': 'poem', 'prompt': '床前明月光，下一句是什么？', 'target': '疑是地上霜'}],
            [],
            bank_fps=bank_fps,
            object_train_targets=set(),
            unseen_12_targets=unseen_12_all,
            unseen_48_targets=unseen_48,
        )

    # Leakage audit MUST hard-fail on unseen_targets_48 Object overlap (alias!)
    with pytest.raises(ValueError, match='object_unseen_48'):
        audit_leakage(
            [{'id': 'o1', 'kind': 'object', 'prefix': '[GUESS]', 'prompt': '猜物', 'target': '南极鸟', 'meta': {'target_name': '南极鸟'}}],
            [],
            bank_fps=bank_fps,
            object_train_targets=set(),
            unseen_12_targets=unseen_12_all,
            unseen_48_targets=unseen_48,
        )

    # Leakage audit MUST hard-fail on missing target_name or [ASK] god-view target leakage
    with pytest.raises(ValueError, match='object_missing_target_name_new'):
        audit_leakage(
            [{'id': 'o2', 'kind': 'object', 'prefix': '[ASK]', 'prompt': '20Q', 'target': '它是生物吗？', 'meta': {}}],
            [],
            bank_fps=bank_fps,
            object_train_targets=set(),
            unseen_12_targets=unseen_12_all,
            unseen_48_targets=unseen_48,
        )
    with pytest.raises(ValueError, match='object_ask_target_leak_new'):
        audit_leakage(
            [{'id': 'o3', 'kind': 'object', 'prefix': '[ASK]', 'prompt': '目标可能是长颈鹿吗？', 'target': '它脖子长吗？', 'meta': {'target_name': '长颈鹿'}}],
            [],
            bank_fps=bank_fps,
            object_train_targets=set(),
            unseen_12_targets=unseen_12_all,
            unseen_48_targets=unseen_48,
        )

    # Source-namespaced image copying + SHA256 conflict detection
    src_v2 = tmp_path / 'src_v2'
    src_v3 = tmp_path / 'src_v3'
    out_dir = tmp_path / 'out_v3'
    (src_v2 / 'images' / 'v1').mkdir(parents=True)
    (src_v2 / 'images' / 'v2').mkdir(parents=True)
    (src_v3 / 'pics').mkdir(parents=True)
    (src_v2 / 'images' / 'v1' / 'a.png').write_bytes(b'img_v1_a')
    (src_v2 / 'images' / 'v2' / 'b.png').write_bytes(b'img_v2_b')
    (src_v3 / 'pics' / 'c.png').write_bytes(b'img_v3_c')

    sha_reg = {}
    assert copy_image_namespaced(src_v2, 'images/v1/a.png', out_dir, 'v2', sha_reg) == 'images/v1/a.png'
    assert copy_image_namespaced(src_v2, 'images/v2/b.png', out_dir, 'v2', sha_reg) == 'images/v2/b.png'
    assert copy_image_namespaced(src_v3, 'pics/c.png', out_dir, 'v3', sha_reg) == 'images/v3/pics/c.png'
    assert copy_image_namespaced(src_v3, 'pics/c.png', out_dir, 'v3', sha_reg) == 'images/v3/pics/c.png'
    conflict_dir = tmp_path / 'src_conflict' / 'pics'
    conflict_dir.mkdir(parents=True)
    (conflict_dir / 'c.png').write_bytes(b'DIFFERENT_BYTES')
    with pytest.raises(ValueError, match='SHA256 conflict'):
        copy_image_namespaced(tmp_path / 'src_conflict', 'pics/c.png', out_dir, 'v3', sha_reg)

    # End-to-end directory input build writes merged JSONL + v3_audit.json
    (src_v3 / 'object_ask.jsonl').write_text(
        json.dumps({'id': 'ask1', 'kind': 'object', 'prefix': '[ASK]', 'prompt': '公开历史', 'target': '它是动物吗？', 'meta': {'target_name': '长颈鹿'}}, ensure_ascii=False) + '\n'
        + json.dumps({'id': 'ask1_dup', 'kind': 'object', 'prefix': '[ASK]', 'prompt': '公开历史', 'target': '它是动物吗？', 'meta': {'target_name': '长颈鹿'}}, ensure_ascii=False) + '\n',
        encoding='utf-8',
    )
    (src_v3 / 'code_rft.jsonl').write_text(
        json.dumps({'id': 'new1', 'kind': 'code_rft', 'prefix': '[CODE]', 'prompt': 'def fresh_fn(a):\n', 'target': 'return a'}, ensure_ascii=False) + '\n',
        encoding='utf-8',
    )
    (src_v2 / 'replay.jsonl').write_text(
        json.dumps({'id': 'rep1', 'kind': 'cast', 'prefix': '[CAST]', 'prompt': '选角', 'target': 'A', 'image': 'images/v1/a.png'}, ensure_ascii=False) + '\n',
        encoding='utf-8',
    )
    audit = build_v3_dataset(
        v3_candidates_path=src_v3,
        v25_replay_path=src_v2,
        out_dir=tmp_path / 'merged_out',
        banks_dir=tmp_path / 'banks',
        object_train_path=obj_train_path,
        unseen_48_path=unseen_48_path,
        allow_partial=True,
        assert_disjoint_60=False,
    )
    assert audit['total_rows'] == 3
    assert audit['exact_dedup_dropped'] == 1
    assert audit['v3_new_bucket_counts']['object_ask'] == 1
    assert audit['leakage_audit']['passed'] is True
    assert (tmp_path / 'merged_out' / 'v3_audit.json').is_file()
    assert (tmp_path / 'merged_out' / 'v3_train.jsonl').is_file()


