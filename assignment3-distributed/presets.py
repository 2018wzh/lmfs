import math
from dataclasses import dataclass, replace


@dataclass(frozen=True)
class Preset:
    name: str
    layers: int
    width: int
    heads: int
    ff: int
    vocab: int = 32000
    seq: int = 4096
    microbatch: int = 2
    accum: int = 4
    lr: float = 3e-4
    ffn: str = 'swiglu'
    recompute: bool = False
    kv_heads: int | None = None
    local: int = 0
    doc: bool = False
    qk: bool = False
    cap: float = 0.0
    canon: int = 0
    canon_bypass: float = 0.0
    v1: float = 0.0
    value_embedding: bool = False
    x0: bool = False
    unet: bool = False
    init: str = 'control'
    mtp: float = 0.0
    mtp_head: bool = False
    schedule: str = 'cosine'
    batch_schedule: str = 'fixed'
    average: str = 'raw'
    optimizer: str = 'adamw'
    cautious: bool = False
    cwd: bool = False
    mup: bool = False
    completep: bool = False
    cce: bool = False
    graph: str = 'eager'
    sharded: bool = False
    overlap: bool = True
    variant: str = 'dense'
    attnres_block: int = 6
    moe_width: int | None = None
    peer_side: int = 64
    projection_precision: str = 'baseline'
    recompute_every: int = 1
    muon_lr: float = .02
    wsd_start: float = .60

    @property
    def n_kv(self):
        return self.heads if self.kv_heads is None else self.kv_heads

    @property
    def head_dim(self):
        return self.width // self.heads

    @property
    def tokens_per_update(self):
        return 2 * self.seq * self.microbatch * self.accum

    @property
    def has_aux(self):
        return self.mtp_head or self.mtp > 0

    def __post_init__(self):
        if self.ffn not in ('swiglu', 'gelu', 'relu2'):
            raise ValueError(f'Unknown FFN {self.ffn!r}')
        if self.init not in ('control', 'zero_residual', 'small_residual', 'zero_head'):
            raise ValueError(f'Unknown initialization {self.init!r}')
        if self.variant not in ('dense', 'cola', 'attnres_full', 'attnres_block', 'moe', 'looped_moe',
                                'ngpt', 'engram', 'peer', 'selective_ssm', 'deltanet'):
            raise ValueError(f'Unknown model variant {self.variant!r}')
        if (not 0 <= self.v1 < 1 or not math.isfinite(self.cap) or not math.isfinite(self.mtp)
                or min(self.cap, self.local, self.canon, self.mtp) < 0):
            raise ValueError('Invalid attention, convolution, or loss settings')
        if self.canon_bypass and not self.canon:
            raise ValueError('Canon bypass requires a convolution')
        dimensions = (self.layers, self.width, self.heads, self.ff, self.vocab, self.seq,
                      self.microbatch, self.accum, self.n_kv, self.recompute_every)
        if any(type(n) is not int or n <= 0 for n in dimensions):
            raise ValueError('Architecture dimensions must be positive')
        if self.width % self.heads or self.head_dim % 2 or self.heads % self.n_kv:
            raise ValueError('Need even head dimension and integer Q/KV grouping')
        for name, rate in (('lr', self.lr), ('muon_lr', self.muon_lr)):
            if not math.isfinite(rate) or rate <= 0:
                raise ValueError(f'{name} must be finite and positive')
        for name, allowed in (
            ('schedule', ('cosine', 'wsd_end', 'wsd_early')),
            ('batch_schedule', ('fixed', 'warm', 'grow')),
            ('average', ('raw', 'ema', 'lawa', 'tail_ema', 'tail_lawa')),
            ('graph', ('eager', 'compute', 'optim', 'full')),
        ):
            if getattr(self, name) not in allowed:
                raise ValueError(f'Unknown {name}: {getattr(self, name)!r}')
        if not .02 <= self.wsd_start < (.8 if self.schedule == 'wsd_early' else 1.):
            raise ValueError('wsd_start must be at least .02 and precede the decay end')
        if self.variant.startswith('attnres_') and (
            self.recompute or self.x0 or self.unet or self.v1 or self.value_embedding or self.completep
        ):
            raise ValueError('AttnRes does not implement recompute, x0, U-Net, V1, value embedding or CompleteP')
        if self.variant == 'ngpt' and self.cce:
            raise ValueError('nGPT readout gain requires materialized CE')
        if self.variant == 'looped_moe' and self.layers % 2:
            raise ValueError('Looped MoE requires even effective depth')
        sites = tuple(layer_sites(self))
        if self.v1 and sum(window is not None for _, window in sites) < 2:
            raise ValueError('V1 requires at least two attention sites')
        if (self.canon or self.value_embedding) and all(window is None for _, window in sites):
            raise ValueError('Canon and value embedding require an attention site')
        if self.projection_precision not in ('baseline', 'int8', 'int8_dw'):
            raise ValueError(f'Unknown projection precision {self.projection_precision!r}')
        if self.projection_precision != 'baseline' and self.variant != 'dense':
            raise ValueError('Block INT8 projections require the dense model variant')


def layer_sites(preset):
    """Effective layer order as (physical block, attention window or None for a scan)."""
    physical = preset.layers // 2 if preset.variant == 'looped_moe' else preset.layers
    recurrent = set()
    if preset.variant in ('selective_ssm', 'deltanet'):
        recurrent = set(range(6, preset.layers, 8)) or {preset.layers - 1}
    for i in range(preset.layers):
        yield i % physical, None if i in recurrent else preset.local if i % 4 != 3 else 0


PRESETS = {model.name: model for model in (
    Preset('d157', 20, 768, 12, 2048),
    Preset('d329', 24, 1024, 16, 2816),
    Preset('d581', 28, 1280, 20, 3456),
    Preset('d937', 32, 1536, 24, 4096),
    Preset('xl', 48, 1600, 25, 6400, microbatch=1, accum=8, lr=2e-4, ffn='gelu', recompute=True),
    Preset('2p7b', 32, 2560, 32, 10240, microbatch=1, accum=8, lr=1.5e-4, ffn='gelu', recompute=True),
)}


def matches_architecture(preset, name):
    if name not in PRESETS:
        return False
    reference = PRESETS[name]
    return all(getattr(preset, field) == getattr(reference, field)
               for field in ('name', 'layers', 'width', 'heads', 'n_kv', 'ff', 'vocab', 'seq', 'variant'))


def get_preset(name='xl', *, tiny=False):
    model = PRESETS[name]
    if tiny:
        return replace(model, layers=4, width=32, heads=16, ff=48, vocab=41, seq=9, microbatch=2, accum=2,
                       peer_side=4, recompute=False)
    return model


@dataclass(frozen=True)
class Recipe:
    tier: str
    changes: dict
    gpu_required: bool = False


RECIPES = {
    'b0': Recipe('p0', {}),
    'v1': Recipe('p0', {'v1': .1}),
    'v1_half': Recipe('p0', {'v1': .5}),
    'value_embedding': Recipe('p0', {'value_embedding': True}),
    'x0': Recipe('p0', {'x0': True}),
    'unet': Recipe('p0', {'unet': True}),
    'qk': Recipe('p0', {'qk': True}),
    'cap30': Recipe('p0', {'cap': 30.}),
    'rfast': Recipe('p0', {'ffn': 'relu2', 'ff': 2816}),
    'rmatch': Recipe('p0', {'ffn': 'relu2', 'ff': 4224}),
    'relu4096': Recipe('p0', {'ffn': 'relu2', 'ff': 4096}),
    'zero_residual': Recipe('p0', {'init': 'zero_residual'}),
    'small_residual': Recipe('p0', {'init': 'small_residual'}),
    'zero_head': Recipe('p0', {'init': 'zero_head'}),
    'local1024': Recipe('p0', {'local': 1024}),
    'local512': Recipe('p0', {'local': 512}),
    'gqa8': Recipe('p0', {'kv_heads': 8}),
    'gqa4': Recipe('p0', {'kv_heads': 4}),
    'doc': Recipe('p0', {'doc': True}),
    'canon4': Recipe('p0', {'canon': 4}),
    'canon_bypass': Recipe('p0', {'canon': 4, 'canon_bypass': .01}),
    'mtp': Recipe('p0', {'mtp': .1}),
    'mtp0': Recipe('p0', {'mtp_head': True}),
    'mtp005': Recipe('p0', {'mtp': .05}),
    'mtp020': Recipe('p0', {'mtp': .2}),
    'cosine': Recipe('p1', {'schedule': 'cosine'}),
    'wsd_end': Recipe('p1', {'schedule': 'wsd_end'}),
    'wsd_early': Recipe('p1', {'schedule': 'wsd_early'}),
    'batch_warm': Recipe('p1', {'batch_schedule': 'warm'}),
    'batch_grow': Recipe('p1', {'batch_schedule': 'grow'}),
    'microbatch4': Recipe('p1', {'microbatch': 4, 'accum': 2}),
    'ema': Recipe('p1', {'average': 'ema'}),
    'lawa': Recipe('p1', {'average': 'lawa'}),
    'tail_ema': Recipe('tail', {'average': 'tail_ema'}),
    'tail_lawa': Recipe('tail', {'average': 'tail_lawa'}),
    'muon': Recipe('p1', {'optimizer': 'muon'}),
    'polar3': Recipe('p1', {'optimizer': 'polar3'}),
    'polar4': Recipe('p1', {'optimizer': 'polar4'}),
    'polar5': Recipe('p1', {'optimizer': 'polar5'}),
    'cautious_update': Recipe('p1', {'cautious': True}),
    'cwd': Recipe('p1', {'cwd': True}),
    'mup_width': Recipe('p1', {'mup': True}),
    'completep_depth': Recipe('p1', {'completep': True}),
    'cce': Recipe('p1', {'cce': True}),
    'recompute': Recipe('p1', {'recompute': True}),
    'sharded': Recipe('p1', {'sharded': True}),
    'no_overlap': Recipe('p1', {'overlap': False}),
    'graph_compute': Recipe('p1', {'graph': 'compute'}, True),
    'graph_optim': Recipe('p1', {'graph': 'optim'}, True),
    'graph_full': Recipe('p1', {'graph': 'full'}, True),
    # Opt in by ID or tier; leave the default p0,p1,p2 matrix unchanged.
    'jetfire': Recipe('int8', {'projection_precision': 'int8'}),
    'jetfire_int8_dw': Recipe('int8', {'projection_precision': 'int8_dw'}),
    'cola': Recipe('p2', {'variant': 'cola'}),
    'attnres_full': Recipe('p2', {'variant': 'attnres_full'}),
    'attnres_block': Recipe('p2', {'variant': 'attnres_block'}),
    'moe': Recipe('p2', {'variant': 'moe'}),
    'looped_moe': Recipe('p2', {'variant': 'looped_moe'}),
    'ngpt': Recipe('p2', {'variant': 'ngpt'}),
    'engram': Recipe('p2', {'variant': 'engram'}),
    'peer': Recipe('p2', {'variant': 'peer'}),
    'selective_ssm': Recipe('p2', {'variant': 'selective_ssm'}),
    'deltanet': Recipe('p2', {'variant': 'deltanet'}),
    'ipc_sum': Recipe('p2', {}, True),
}


def get_recipe(recipe_id, *, tiny=False, width=None, depth=None, lr_scale=1.):
    recipe = RECIPES[recipe_id]
    p = get_preset('d329', tiny=tiny)
    changes = dict(recipe.changes)
    if tiny:
        if 'ff' in changes:
            changes['ff'] = round(changes['ff'] * p.ff / PRESETS['d329'].ff)
        if 'local' in changes:
            changes['local'] = 5 if recipe_id == 'local1024' else 3
        if recipe_id == 'microbatch4':
            changes['accum'] = 1
    if recipe_id == 'mup_width':
        widths = (16, 24, 32) if tiny else (512, 768, 1024)
        if width is None:
            width = widths[-1]
        if width not in widths or depth is not None:
            raise ValueError(f'Width experiment requires one of {widths} at fixed depth')
        changes.update(width=width, heads=width // p.head_dim, ff=p.ff * width // p.width)
    elif recipe_id == 'completep_depth':
        depths = (2, 4, 6) if tiny else (12, 24, 36, 48)
        if depth is None:
            depth = depths[-1]
        if width is not None or depth not in depths:
            raise ValueError(f'Depth experiment requires one of {depths} at fixed width')
        changes['layers'] = depth
    elif width is not None or depth is not None:
        raise ValueError('Width and depth deltas apply only to their named experiments')
    if lr_scale not in (.5, 1., 2.):
        raise ValueError('LR comparison requires 0.5, 1, or 2')
    return replace(p, name=recipe_id, lr=p.lr * lr_scale, **changes)
