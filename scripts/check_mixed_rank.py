"""Mixed-rank NaRA (FLowRA): one shared hypernetwork sized by the largest rank,
every layer and fused slice reading its leading r x r block.

Checks the training-state spec rebuild, the bypass DoRA epilogue, the weight-patch
route and the fixed-sigma bake against fp64 references, on a fused weight whose
two slices carry different ranks (no ComfyUI runtime).
"""

import contextlib
import importlib.util
import json
import pathlib
import sys

import torch
import torch.nn.functional as F
from torch import nn

PLUGIN = pathlib.Path(__file__).resolve().parent.parent / "nara.py"
OUT, IN = 64, 48
RANKS = (3, 8)
OFFS = ((0, 0, 24), (0, 24, 40))
EPS = torch.finfo(torch.float64).eps


def load_plugin():
    spec = importlib.util.spec_from_file_location("moss_nara_plugin", PLUGIN)
    mod = importlib.util.module_from_spec(spec)
    stubs = {}
    for name in (
        "comfy",
        "comfy.model_management",
        "comfy.model_prefetch",
        "comfy.ops",
        "comfy.weight_adapter",
        "comfy.weight_adapter.base",
    ):
        stubs[name] = type(sys)(name)
    stubs["comfy.weight_adapter.base"].WeightAdapterBase = type("Base", (), {})
    stubs["comfy.model_prefetch"].pause_malloc_graph = contextlib.nullcontext
    stubs["comfy.model_management"].get_torch_device = lambda: torch.device("cpu")
    for name in ("model_management", "model_prefetch", "ops", "weight_adapter"):
        setattr(stubs["comfy"], name, stubs[f"comfy.{name}"])
    stubs["comfy.weight_adapter"].base = stubs["comfy.weight_adapter.base"]

    def cast_bias_weight(module, dtype=None, device=None, **kwargs):
        w = module.weight if dtype is None else module.weight.to(dtype)
        b = None if module.bias is None else module.bias.to(dtype)
        return w, b, None

    stubs["comfy.ops"].cast_bias_weight = cast_bias_weight
    stubs["comfy.ops"].uncast_bias_weight = lambda module, w, b, s: None
    saved = {k: sys.modules.get(k) for k in stubs}
    sys.modules.update(stubs)
    try:
        spec.loader.exec_module(mod)
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v
    return mod


def problem():
    gen = torch.Generator().manual_seed(1234)
    w = torch.randn(OUT, IN, generator=gen) * 0.05
    b = torch.randn(OUT, generator=gen) * 0.05
    x = torch.randn(5, IN, generator=gen)
    factors = []
    for off, r in zip(OFFS, RANKS):
        ts = {
            "lora_up.weight": torch.randn(off[2], r, generator=gen) * 0.1,
            "lora_down.weight": torch.randn(r, IN, generator=gen) * 0.1,
            "alpha": torch.tensor(float(r) * 1.5),
            "dora_scale": torch.rand(off[2], generator=gen) + 0.5,
        }
        factors.append((off, float(r) * 1.5, ts))
    parts = [(off, alpha, ts, ts["dora_scale"], {}) for off, alpha, ts in factors]
    return w, b, x, parts


class Module(nn.Module):
    def __init__(self, w, b):
        super().__init__()
        self.weight = nn.Parameter(w)
        self.bias = nn.Parameter(b)


def ref_doRA(w, b, x, parts, core, m):
    """The bypass epilogue in fp64: y + m((r-1)(y-b) + r dW x) per output slice."""
    w, b, x, core = w.double(), b.double(), x.double(), core.double()
    y = x @ w.T + b
    for off, alpha, ts, ds, _ in parts:
        scale = alpha / ts["lora_down.weight"].shape[0]
        dw = nara.part_delta("lora", {k: v.double() for k, v in ts.items()}, core, scale, torch.float64)
        sl = slice(None) if off is None else slice(off[1], off[1] + off[2])
        ys = y[:, sl]
        r = ds.double() / ((w[sl] + dw).norm(dim=1) + EPS)
        y[:, sl] = ys + m * ((r - 1) * (ys - b[sl]) + r * (x @ dw.T))
    return y


def ref_doRA_in(w, b, x, parts, core, m):
    """The input-axis epilogue in fp64: W' = (1-m)W + m(W + dW) diag(c)."""
    w, b, x, core = w.double(), b.double(), x.double(), core.double()
    y = x @ w.T + b
    out = y.clone()
    for off, alpha, ts, ds, _ in parts:
        scale = alpha / ts["lora_down.weight"].shape[0]
        dw = nara.part_delta("lora", {k: v.double() for k, v in ts.items()}, core, scale, torch.float64)
        sl = slice(None) if off is None else slice(off[1], off[1] + off[2])
        c = ds.double() / ((w[sl] + dw).norm(dim=0) + EPS)
        xc = x * c
        out[:, sl] = y[:, sl] + m * (xc @ w[sl].T + b[sl] + xc @ dw.T - y[:, sl])
    return out


def ref_patch(w, parts, core, m):
    """The weight-patch result in fp64: W + m((r-1)W + r dW) per row slice."""
    w, core = w.double(), core.double()
    out = w.clone()
    for off, alpha, ts, ds, _ in parts:
        scale = alpha / ts["lora_down.weight"].shape[0]
        dw = nara.part_delta("lora", {k: v.double() for k, v in ts.items()}, core, scale, torch.float64)
        wp = w if off is None else w.narrow(0, off[1], off[2])
        r = ds.double() / ((wp + dw).norm(dim=1) + EPS)
        target = out if off is None else out.narrow(0, off[1], off[2])
        target.copy_(wp + m * ((r - 1).unsqueeze(1) * wp + r.unsqueeze(1) * dw))
    return out


def main():
    global nara
    nara = load_plugin()
    w, b, x, parts = problem()
    m = 0.7

    hyper = nara.NaraHyper(8, hidden1=8, hidden2=8, embed_dim=8)
    with torch.no_grad():
        for p in hyper.parameters():
            p.normal_(std=0.01)
    nara.set_sigma(0.37)
    core = nara._core(hyper, 0.37)
    assert core.shape == (8, 8), core.shape

    spec = json.dumps(
        {
            "dim": 32,
            "algo_kwargs": {"nara_hidden1": 8, "nara_hidden2": 8, "nara_embed_dim": 8},
            "ranks": {"a": 8, "b": 3, "c": 0},
        }
    )
    rebuilt = nara.hyper_from(hyper.state_dict(), {"kohakumoss_spec": spec})
    assert rebuilt.dim == 8, rebuilt.dim
    print("spec rebuild: nominal dim 32, ranks {8, 3} -> hyper dim 8")

    adapter = nara.NaraAdapter({"k"}, parts, hyper, "lora", 0.5)
    assert adapter.rank == 8, adapter.rank
    module = Module(w.clone(), b.clone())
    y = adapter._dora_out(lambda xx, *a, **k: F.linear(xx, module.weight, module.bias), x, module, core, m, (), {})
    want = ref_doRA(w, b, x, parts, core, m)
    rel = (y.double() - want).abs().max().item() / want.abs().max().item()
    print(f"bypass DoRA fused ranks {RANKS}: rel={rel:.3e}")
    assert rel < 2e-4, rel

    patch = nara.NaraWeightAdapter.from_parts({"k"}, parts, hyper, "lora", 0.5)
    got = patch.calculate_weight(w.clone(), "w", m, 1.0, None, None)
    want_w = ref_patch(w, parts, core, m)
    rel = (got.double() - want_w).abs().max().item() / want_w.abs().max().item()
    print(f"weight patch fused ranks {RANKS}: rel={rel:.3e}")
    assert rel < 2e-4, rel

    rebuilt_patch = type(patch)(patch.loaded_keys, patch.weights)
    again = rebuilt_patch.calculate_weight(w.clone(), "w", m, 1.0, None, None)
    assert torch.equal(got, again), "rebuilt adapter differs"

    for off, alpha, ts, ds, _ in parts:
        r = ts["lora_down.weight"].shape[0]
        baked = nara.bake_tensors("lora", ts, core)
        ref_up = ts["lora_up.weight"].double() @ core.double()[:r, :r].T
        rel = (baked["lora_up.weight"].double() - ref_up).abs().max().item() / ref_up.abs().max().item()
        assert baked["lora_up.weight"].shape == ts["lora_up.weight"].shape
        print(f"bake rank {r}: rel={rel:.3e}")
        assert rel < 1e-5, rel

    ds_in = torch.rand(IN, generator=torch.Generator().manual_seed(21)) + 0.5
    parts_in = [
        (off, alpha, {**ts, "dora_scale": ds_in}, ds_in, {})
        for off, alpha, ts, _, _ in parts
    ]
    adapter_in = nara.NaraAdapter({"k"}, parts_in, hyper, "lora", 0.5)
    assert not adapter_in.wd_on_out
    y = adapter_in._dora_in(
        lambda xx, *a, **k: F.linear(xx, module.weight, module.bias),
        x, module, core, m, (), {},
    )
    want = ref_doRA_in(w, b, x, parts_in, core, m)
    rel = (y.double() - want).abs().max().item() / want.abs().max().item()
    print(f"bypass DoRA input axis fused ranks {RANKS}: rel={rel:.3e}")
    assert rel < 2e-4, rel

    plain = nara.NaraAdapter({"k"}, parts, None, "lora", 0.5)
    plain._module = module
    y = plain._dora_out(
        lambda xx, *a, **k: F.linear(xx, module.weight, module.bias),
        x, module, plain._core_at(plain.rank), m, (), {},
    )
    want = ref_doRA(w, b, x, parts, torch.eye(8), m)
    rel = (y.double() - want).abs().max().item() / want.abs().max().item()
    print(f"no-hyper identity fused ranks {RANKS}: rel={rel:.3e}")
    assert rel < 2e-4, rel

    print("OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())