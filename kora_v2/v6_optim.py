"""Adaptive five-step Muon and AdamW, with the arena learning rates."""
import math
import re
import torch

def param_groups(m):
    groups = {'matrix': [], 'nodecay': [], 'values': [], 'keys': []}
    for name, p in m.named_parameters():
        if name.startswith('memory.tables.') or name.endswith('.values.weight'):
            key = 'values'
        elif name.endswith(('.k1', '.k2', '.u')):
            key = 'keys'
        elif p.ndim <= 1 or name == 'emb.weight':
            key = 'nodecay'
        else:
            key = 'matrix'
        groups[key].append(p)
    return [dict(group=key, params=ps, lr=ADAM_PEAK*mult, mult=mult, weight_decay=wd)
            for (key, ps), mult, wd in zip(groups.items(), (1, 1, 5, 2), (.03, 0., 0., 0.)) if ps]


HIDDEN = re.compile(r'(?:layers\.\d+\.(?:q|kv|out|up|down)|delta\.(?:qkv|out)|reverse\.\d+\.q)\.weight')
MUON_PEAK = .02
ADAM_PEAK = 4e-4
MUON_MOMENTUM = .95
FAST_QUINTIC = (3.4445, -4.7750, 2.0315)
REFINE_QUINTIC = (15./8., -5./4., 3./8.)


def muon_multiplier(rows, cols, peak=MUON_PEAK):
    # A shared schedule fraction. The peak is defined before the tall-matrix correction.
    # peak=None selects the alternative 0.2*sqrt(max(R,C)) Adam RMS reference.
    base = .2*math.sqrt(cols) if peak is None else peak/ADAM_PEAK
    return base*math.sqrt(max(1., rows/cols))


def polar5(g, dtype=None, *, classic=False):
    """Five quintic iterations on the short side. Supports [R,C] or [N,R,C]."""
    if g.ndim not in (2, 3) or min(g.shape[-2:]) == 0:
        raise ValueError('expected nonempty matrices')
    rows, cols = g.shape[-2:]
    dtype = dtype or (torch.bfloat16 if g.is_cuda else torch.float32)
    with torch.autocast(g.device.type, enabled=False):
        x = g.float().reshape(-1, rows, cols)
        # Normalize separately, including on batched updates. A zero matrix stays zero.
        x = (x / x.norm(dim=(-2, -1), keepdim=True).clamp_min(1e-7)).to(dtype)
        if rows > cols:
            x = x.mT
        # The first three polynomials expand small singular values. The final
        # two interpolate toward a quintic with a fixed point at one.
        for i in range(5):
            a, b, c = FAST_QUINTIC
            gram = torch.bmm(x, x.mT)
            if i == 0 and not classic:
                # ||X||_2 <= ||(XX^T)^2||_F^(1/4). Reuse the square already
                # required by the quintic. This tighter bound costs no extra GEMM.
                square = torch.bmm(gram, gram)
                scale = .97*square.float().norm(dim=(-2, -1), keepdim=True).clamp_min(1e-12).pow(-.25)
                s2 = scale.square()
                x = (x.float()*scale).to(dtype)
                correction = (gram.float()*(b*s2)+square.float()*(c*s2.square())).to(dtype)
            elif i >= 3 and not classic:
                # RMS singular-value energy (trace / short side) is already
                # available. Low-energy updates need more expansion of small modes.
                energy = gram.diagonal(dim1=-2, dim2=-1).float().mean(-1)[:, None, None]
                expansion = ((.80-energy)/.30).clamp(0., 1.)
                a0, a1, a2 = [ref+(fast-ref)*expansion
                              for fast, ref in zip(FAST_QUINTIC, REFINE_QUINTIC)]
                square = torch.bmm(gram, gram)
                correction = (gram.float()*a1 + square.float()*a2).to(dtype)
                x = (x.float()*a0 + torch.bmm(correction, x).float()).to(dtype)
                continue
            else:
                correction = torch.baddbmm(gram, gram, gram, beta=b, alpha=c)
            x = torch.baddbmm(x, correction, x, beta=a)
        return (x.mT if rows > cols else x).reshape_as(g)


def muon_flops(m):
    """Optimizer-only matrix work per update, separate from model forward accounting."""
    if not m.use_muon:
        return 0
    work = 0
    for name, p in m.named_parameters():
        if HIDDEN.fullmatch(name):
            r, s = sorted(p.shape)
            work += 5*(4*r*r*s+2*r**3)
    return work


class Muon(torch.optim.Optimizer):
    """Nesterov EMA, shape-batched polar updates and decoupled weight decay."""
    def __init__(self, groups):
        super().__init__(groups, dict(momentum=MUON_MOMENTUM, weight_decay=.03))

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            params = [p for p in group['params'] if p.grad is not None]
            if not params:
                continue
            grads = [p.grad for p in params]
            buffers = []
            for p in params:
                st = self.state[p]
                if not st:
                    st['momentum_buffer'] = torch.zeros_like(p)
                    st['step'] = 0
                st['step'] += 1
                buffers.append(st['momentum_buffer'])
            mu, lr = group['momentum'], group['lr']
            torch._foreach_lerp_(buffers, grads, 1.-mu)
            lookahead = torch.stack(grads).lerp_(torch.stack(buffers), mu)
            update = polar5(lookahead).float()
            torch._foreach_mul_(params, 1.-lr*group['weight_decay'])
            torch._foreach_add_(params, list(update.unbind()), alpha=-lr)


def partition(m, peak=MUON_PEAK):
    adam = param_groups(m)
    if not m.use_muon:
        return adam, []
    hidden = {}
    identities = set()
    for name, p in m.named_parameters():
        if HIDDEN.fullmatch(name):
            if p.ndim != 2:
                raise ValueError(name)
            hidden.setdefault(tuple(p.shape), []).append(p)
            identities.add(id(p))
    for group in adam:
        group['params'] = [p for p in group['params'] if id(p) not in identities]
    muon = []
    for shape, params in sorted(hidden.items()):
        mult = muon_multiplier(*shape, peak=peak)
        muon.append(dict(group='muon', shape=shape, params=params, lr=ADAM_PEAK*mult, mult=mult,
                         weight_decay=.03, momentum=MUON_MOMENTUM))
    return [g for g in adam if g['params']], muon


class HybridOptimizer:
    def __init__(self, adam, muon, dev):
        self.adamw = torch.optim.AdamW(adam, betas=(.9,.95), fused=dev.type == 'cuda')
        self.muon = Muon(muon)
        self.param_groups = self.adamw.param_groups + self.muon.param_groups

    def step(self):
        self.muon.step()
        self.adamw.step()

    def zero_grad(self, set_to_none=True):
        self.muon.zero_grad(set_to_none=set_to_none)
        self.adamw.zero_grad(set_to_none=set_to_none)

    def state_dict(self):
        return dict(adamw=self.adamw.state_dict(), muon=self.muon.state_dict())

    def load_state_dict(self, state):
        self.adamw.load_state_dict(state['adamw'])
        self.muon.load_state_dict(state['muon'])
        self.param_groups = self.adamw.param_groups + self.muon.param_groups


def optimizer(m, dev, peak=MUON_PEAK):
    adam, muon = partition(m, peak)
    if muon:
        return HybridOptimizer(adam, muon, dev)
    return torch.optim.AdamW(adam,betas=(.9,.95),fused=dev.type=='cuda')
