"""Optimisers (BatchedMuon + AdamW HybridOpt), LR schedules (WSD / cosine), gradient clipping, and EMA."""
from collections import defaultdict
import inspect
import math

import torch
import torch.distributed as dist

from eventpfn import model as Mo


def lr_factor(step, total, warm, floor=0.01, sched="wsd", wsd_decay_frac=0.20):
    """LR multiplier at `step` of `total`:
      - 'wsd': linear warmup over `warm` steps, constant 1.0, then 1 - sqrt(t) decay over the last `wsd_decay_frac`.
      - 'cosine': linear warmup over `warm` steps, cosine decay to `floor`."""
    warm = max(1, int(warm))
    total = max(1, int(total))
    if sched == "wsd":
        if step < warm:
            return (step + 1) / warm
        decay_frac = min(max(float(wsd_decay_frac), 1e-6), 1.0)
        decay_steps = max(1, int(round(total * decay_frac)))
        decay_start = max(warm, total - decay_steps)
        if step < decay_start:
            return 1.0
        t = min(1.0, max(0.0, (step - decay_start) / max(1, total - decay_start)))
        return floor + (1.0 - floor) * (1.0 - math.sqrt(t))
    return min(1.0, (step + 1) / warm) * max(0.5 * (1 + math.cos(math.pi * min(step / total, 1.0))), floor)


def ema_decay_at(step, total, warm, base_decay, sched="wsd", wsd_decay_frac=0.20, cooldown_decay=0.985):
    """Lowers EMA decay smoothly during WSD cooldown so EMA tracks the final LR decay."""
    if sched != "wsd":
        return float(base_decay)
    total = max(1, int(total))
    warm = max(1, int(warm))
    decay_frac = min(max(float(wsd_decay_frac), 1e-6), 1.0)
    decay_steps = max(1, int(round(total * decay_frac)))
    decay_start = max(warm, total - decay_steps)
    if step < decay_start:
        return float(base_decay)
    t = min(1.0, max(0.0, (step - decay_start) / max(1, total - decay_start)))
    target = min(float(base_decay), float(cooldown_decay))
    return target + 0.5 * (float(base_decay) - target) * (1.0 + math.cos(math.pi * t))


def sync_edges(net, edges):
    """Sync persistent bin edges onto v2 networks and verify head.edges matches."""
    if hasattr(net, "set_edges"):
        net.set_edges(edges)
        if hasattr(net, "head") and hasattr(net.head, "edges"):
            e = torch.as_tensor(edges, dtype=net.head.edges.dtype, device=net.head.edges.device)
            assert torch.allclose(net.head.edges, e), (
                f"net.head.edges out of sync with edges (max diff {(net.head.edges - e).abs().max().item():.3e})"
            )


class HybridOpt:
    """Combines Muon (2D hidden weight matrices) with 2-group AdamW (norms, biases, embeddings, heads, scalars)."""

    def __init__(self, muon_opt, adam_opt, muon_lr, adam_lr):
        self.muon = muon_opt
        self.adam = adam_opt
        self.muon_lr = float(muon_lr)
        self.adam_lr = float(adam_lr)
        for g in (self.muon.param_groups if self.muon is not None else ()):
            g["base_lr"] = self.muon_lr
        for g in self.adam.param_groups:
            g["base_lr"] = self.adam_lr

    @property
    def param_groups(self):
        return (list(self.muon.param_groups) if self.muon is not None else []) + list(self.adam.param_groups)

    def set_lr_scale(self, scale):
        sc = float(scale)
        if self.muon is not None:
            for g in self.muon.param_groups:
                g["lr"] = g.get("base_lr", self.muon_lr) * sc
        for g in self.adam.param_groups:
            g["lr"] = g.get("base_lr", self.adam_lr) * sc

    def zero_grad(self, set_to_none=True):
        if self.muon is not None:
            self.muon.zero_grad(set_to_none=set_to_none)
        self.adam.zero_grad(set_to_none=set_to_none)

    def step(self, closure=None):
        if self.muon is not None:
            self.muon.step()
        return self.adam.step(closure) if closure is not None else self.adam.step()

    def state_dict(self):
        return {
            "hybrid": True,
            "muon": self.muon.state_dict() if self.muon is not None else None,
            "adam": self.adam.state_dict(),
            "muon_lr": self.muon_lr,
            "adam_lr": self.adam_lr,
        }

    def load_state_dict(self, sd):
        if self.muon is not None and sd.get("muon") is not None:
            self.muon.load_state_dict(sd["muon"])
        self.adam.load_state_dict(sd["adam"])
        for g in (self.muon.param_groups if self.muon is not None else ()):
            g["base_lr"] = self.muon_lr
        for g in self.adam.param_groups:
            g["base_lr"] = self.adam_lr


def _ns5_baddbmm(X_bf16, steps=5, eps=1e-7, ns_coefficients=(3.4445, -4.7750, 2.0315)):
    """Batched quintic Newton-Schulz orthogonalisation for X_bf16 of shape (G, r, c) with r <= c."""
    a, b, c = ns_coefficients
    X = X_bf16 / X_bf16.norm(dim=(-2, -1), keepdim=True).clamp(min=eps)
    for _ in range(steps):
        A = torch.bmm(X, X.transpose(-2, -1))
        B = torch.baddbmm(A, A, A, beta=b, alpha=c)
        X = torch.baddbmm(X, B, X, beta=a)
    return X


class BatchedMuon:
    """Shape-batched Muon optimiser with optional 1/W DDP Newton-Schulz sharding.

    Uses the same state_dict schema as torch.optim.Muon (`state[idx]['momentum_buffer']`)."""

    def __init__(self, params, lr=0.02, weight_decay=0.01, momentum=0.95, nesterov=True, ns_steps=5,
                 ns_coefficients=(3.4445, -4.7750, 2.0315), eps=1e-7, adjust_lr_fn="original", ddp_shard=True):
        params = list(params)
        self.param_groups = [{
            "params": params,
            "lr": float(lr),
            "weight_decay": float(weight_decay),
            "momentum": float(momentum),
            "nesterov": bool(nesterov),
            "ns_steps": int(ns_steps),
            "ns_coefficients": tuple(ns_coefficients),
            "eps": float(eps),
            "adjust_lr_fn": adjust_lr_fn,
        }]
        self.state = {p: {} for p in params}
        self.ddp_shard = bool(ddp_shard)
        self._cache_key = None
        self._cache = None

    def zero_grad(self, set_to_none=True):
        for g in self.param_groups:
            for p in g["params"]:
                if p.grad is not None:
                    if set_to_none:
                        p.grad = None
                    else:
                        p.grad.zero_()

    def _build_plan(self, params, world, rank):
        all_by_shape = defaultdict(list)
        for idx, p in enumerate(params):
            r, c = p.shape
            all_by_shape[(min(r, c), max(r, c))].append((idx, r > c))
        shard_assign = [[] for _ in range(world)]
        my_shape_groups = defaultdict(list)
        for key in sorted(all_by_shape):
            for k_pos, (idx, tr) in enumerate(all_by_shape[key]):
                owner = k_pos % world
                shard_assign[owner].append(idx)
                if owner == rank:
                    my_shape_groups[key].append((idx, tr))
        shard_offsets = []
        max_elems = 0
        for owner in range(world):
            off = 0
            offs = []
            for idx in shard_assign[owner]:
                n = params[idx].numel()
                offs.append((idx, off, n))
                off += n
            shard_offsets.append(offs)
            max_elems = max(max_elems, off)
        return dict(
            all_by_shape=list(all_by_shape.items()),
            my_shape_groups=list(my_shape_groups.items()),
            shard_offsets=shard_offsets,
            max_elems=max_elems,
        )

    def _adj_lr(self, lr, fn, shape):
        r, c = shape
        if fn == "match_rms_adamw":
            return lr * 0.2 * math.sqrt(max(r, c))
        return lr * math.sqrt(max(1.0, r / c))

    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        with torch.no_grad():
            for group in self.param_groups:
                lr = float(group["lr"])
                wd = float(group["weight_decay"])
                mom = float(group["momentum"])
                nesterov = bool(group["nesterov"])
                ns_steps = int(group["ns_steps"])
                ns_coef = group["ns_coefficients"]
                eps = float(group["eps"])
                adj_fn = group["adjust_lr_fn"]

                params = [p for p in group["params"] if p.grad is not None]
                if not params:
                    continue
                grads = [p.grad for p in params]
                bufs = []
                for p in params:
                    st = self.state.setdefault(p, {})
                    buf = st.get("momentum_buffer")
                    if buf is None:
                        buf = st["momentum_buffer"] = torch.zeros_like(p)
                    elif buf.device != p.device or buf.dtype != p.dtype:
                        buf = st["momentum_buffer"] = buf.to(device=p.device, dtype=p.dtype)
                    bufs.append(buf)

                torch._foreach_lerp_(bufs, grads, 1.0 - mom)
                updates = torch._foreach_lerp(grads, bufs, mom) if nesterov else bufs

                if wd != 0.0:
                    torch._foreach_mul_(params, 1.0 - lr * wd)

                use_ddp = (
                    self.ddp_shard and params[0].is_cuda
                    and dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1
                )
                W = dist.get_world_size() if use_ddp else 1
                rk = dist.get_rank() if use_ddp else 0
                ckey = (tuple(id(p) for p in params), W, rk)
                if self._cache_key != ckey:
                    self._cache = self._build_plan(params, W, rk)
                    self._cache_key = ckey
                plan = self._cache

                orth_bf16 = {}
                groups_to_run = plan["my_shape_groups"] if use_ddp else plan["all_by_shape"]
                for _, lst in groups_to_run:
                    mats = [(updates[i].T if tr else updates[i]).bfloat16() for i, tr in lst]
                    stacked = torch.stack(mats, dim=0)
                    orth = _ns5_baddbmm(stacked, steps=ns_steps, eps=eps, ns_coefficients=ns_coef)
                    for k_i, (idx, tr) in enumerate(lst):
                        orth_bf16[idx] = orth[k_i].T if tr else orth[k_i]

                if use_ddp:
                    dev = params[0].device
                    me = plan["max_elems"]
                    my_buf = torch.empty(me, dtype=torch.bfloat16, device=dev)
                    for idx, off, n in plan["shard_offsets"][rk]:
                        my_buf[off:off + n].copy_(orth_bf16[idx].reshape(-1))
                    all_buf = torch.empty((W, me), dtype=torch.bfloat16, device=dev)
                    dist.all_gather_into_tensor(all_buf, my_buf)
                    orth_final = [None] * len(params)
                    for owner in range(W):
                        row = all_buf[owner]
                        for idx, off, n in plan["shard_offsets"][owner]:
                            orth_final[idx] = row[off:off + n].view(params[idx].shape).to(params[idx].dtype)
                else:
                    orth_final = [orth_bf16[i].to(params[i].dtype) for i in range(len(params))]

                by_sc = defaultdict(list)
                for idx, p in enumerate(params):
                    by_sc[self._adj_lr(lr, adj_fn, p.shape)].append(idx)
                for sc, idxs in by_sc.items():
                    torch._foreach_add_([params[i] for i in idxs], [orth_final[i] for i in idxs], alpha=-sc)
        return loss

    def state_dict(self):
        p2i = {}
        idx = 0
        packed_groups = []
        for g in self.param_groups:
            pg = {k: v for k, v in g.items() if k != "params"}
            p_ids = []
            for p in g["params"]:
                if id(p) not in p2i:
                    p2i[id(p)] = idx
                    idx += 1
                p_ids.append(p2i[id(p)])
            pg["params"] = p_ids
            packed_groups.append(pg)
        packed_state = {}
        for g in self.param_groups:
            for p in g["params"]:
                st = self.state.get(p)
                if st:
                    packed_state[p2i[id(p)]] = {
                        k: (v.detach().clone() if hasattr(v, "detach") else v) for k, v in st.items()
                    }
        return {"state": packed_state, "param_groups": packed_groups}

    def load_state_dict(self, sd):
        saved_groups = sd.get("param_groups", [])
        saved_state = sd.get("state", {})
        if len(saved_groups) != len(self.param_groups):
            raise ValueError(f"BatchedMuon: expected {len(self.param_groups)} param groups, got {len(saved_groups)}")
        for cur_g, sav_g in zip(self.param_groups, saved_groups):
            if len(cur_g["params"]) != len(sav_g["params"]):
                raise ValueError(f"BatchedMuon: param count mismatch {len(cur_g['params'])} vs {len(sav_g['params'])}")
            for k in ("lr", "weight_decay", "momentum", "nesterov", "ns_steps", "ns_coefficients", "eps", "adjust_lr_fn"):
                if k in sav_g and sav_g[k] is not None:
                    cur_g[k] = sav_g[k]
            for p, pid in zip(cur_g["params"], sav_g["params"]):
                st = saved_state.get(pid) or saved_state.get(str(pid)) or {}
                buf = st.get("momentum_buffer")
                if buf is not None:
                    self.state[p] = {"momentum_buffer": buf.to(device=p.device, dtype=p.dtype).clone()}
                else:
                    self.state[p] = {}


def make_optimizer(core, dev, lr=3e-4, opt_name="muon", muon_lr=0.02, wd=0.01, batched_muon=True, ddp_shard=True):
    """Build Muon + AdamW HybridOpt (default for EventPFN-V2) or 2-group AdamW."""
    opt_name = str(opt_name or "muon").lower()
    use_fused = dev.type == "cuda"
    if opt_name == "adamw":
        opt = torch.optim.AdamW(Mo.param_groups(core, wd=wd), lr=float(lr), betas=(0.9, 0.95), fused=use_fused)
        for g in opt.param_groups:
            g["base_lr"] = float(lr)
        return opt
    if opt_name == "muon":
        muon_params, adam_groups = Mo.muon_param_groups(core, wd=wd)
        muon_opt = None
        if muon_params:
            if batched_muon:
                muon_opt = BatchedMuon(
                    muon_params, lr=float(muon_lr), momentum=0.95, nesterov=True, ns_steps=5,
                    weight_decay=float(wd), adjust_lr_fn="original", ddp_shard=ddp_shard,
                )
            else:
                if not hasattr(torch.optim, "Muon"):
                    raise RuntimeError("torch.optim.Muon is unavailable in this PyTorch version")
                mkw = dict(lr=float(muon_lr), momentum=0.95, nesterov=True, ns_steps=5, weight_decay=float(wd))
                if "adjust_lr_fn" in inspect.signature(torch.optim.Muon.__init__).parameters:
                    mkw["adjust_lr_fn"] = "original"
                muon_opt = torch.optim.Muon(muon_params, **mkw)
        adam_opt = torch.optim.AdamW(adam_groups, lr=float(lr), betas=(0.9, 0.95), fused=use_fused)
        return HybridOpt(muon_opt, adam_opt, muon_lr=float(muon_lr), adam_lr=float(lr))
    raise ValueError(f"unknown optimiser {opt_name!r} (expected 'muon' or 'adamw')")


def set_opt_lr(opt, base_lr, scale):
    if hasattr(opt, "set_lr_scale"):
        opt.set_lr_scale(scale)
    else:
        sc = float(scale)
        for g in opt.param_groups:
            g["lr"] = g.get("base_lr", float(base_lr)) * sc


def clip_grad_norm(opt, core, max_norm=1.0):
    """Decoupled gradient-norm clipping for HybridOpt (clips Muon and AdamW parameters separately)."""
    if isinstance(opt, HybridOpt) and opt.muon is not None:
        muon_params = [p for g in opt.muon.param_groups for p in g["params"]]
        adam_params = [p for g in opt.adam.param_groups for p in g["params"]]
        gn_m = torch.nn.utils.clip_grad_norm_(muon_params, max_norm) if muon_params else torch.zeros(())
        gn_a = torch.nn.utils.clip_grad_norm_(adam_params, max_norm) if adam_params else torch.zeros(())
        dev = gn_a.device if adam_params else gn_m.device
        return torch.hypot(gn_m.to(dev).float(), gn_a.to(dev).float())
    return torch.nn.utils.clip_grad_norm_(core.parameters(), max_norm)


_EMA_CONST_BUFFERS = frozenset({"edges", "bin_a", "bin_b", "bin_w"})


def _is_ema_const_buf(name):
    return name.rsplit(".", 1)[-1] in _EMA_CONST_BUFFERS


class EMA:
    """Exponential moving average of model weights (decay = min(d, (1 + n) / (10 + n)))."""

    def __init__(self, net, decay=0.9995):
        self.decay, self.n = float(decay), 0
        self.sd = {
            k: v.detach().clone().float() if v.is_floating_point() else v.detach().clone()
            for k, v in net.state_dict().items()
        }
        self._cached_net_id = None
        self._es_same = self._vs_same = self._es_cast = self._vs_cast = self._other = None
        self._bind(net)

    def _bind(self, net):
        cur = net.state_dict()
        es_same, vs_same, es_cast, vs_cast, other = [], [], [], [], []
        for k, e in self.sd.items():
            v = cur[k]
            if e.is_floating_point():
                if _is_ema_const_buf(k):
                    continue
                if v.dtype == e.dtype:
                    es_same.append(e)
                    vs_same.append(v)
                else:
                    es_cast.append(e)
                    vs_cast.append(v)
            else:
                other.append((e, v))
        self._cached_net_id = id(net)
        self._es_same, self._vs_same = es_same, vs_same
        self._es_cast, self._vs_cast = es_cast, vs_cast
        self._other = other

    def update(self, net, decay=None):
        d_base = self.decay if decay is None else float(decay)
        d = min(d_base, (1 + self.n) / (10 + self.n))
        if id(net) != self._cached_net_id:
            self._bind(net)
        with torch.no_grad():
            if self._es_same:
                torch._foreach_lerp_(self._es_same, self._vs_same, 1.0 - d)
            if self._es_cast:
                torch._foreach_lerp_(self._es_cast, [v.detach().float() for v in self._vs_cast], 1.0 - d)
            for e, v in self._other:
                e.copy_(v)
        self.n += 1

    def state_dict(self):
        return dict(decay=self.decay, n=self.n, sd=self.sd)

    def load_state_dict(self, st):
        self.decay, self.n = st["decay"], st["n"]
        for k, v in st["sd"].items():
            self.sd[k].copy_(v)
