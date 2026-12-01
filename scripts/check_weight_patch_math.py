"""Does the weight-patch route reproduce the bypass hook's epilogue?

`NaraWeightAdapter` folds the same arithmetic into the weight so a quantized base
keeps its fused kernel:

    output axis:  W' = W + m ((r - 1) W + r dW)
    input axis:   W' = (1 - m) W + m (W + dW) diag(c)

r / c = mag / ||W + dW||, dW the raw delta at the live sigma. The reference here is
`NaraAdapter`'s epilogue transcribed in fp64, so the comparison isolates the
weight-domain algebra from rounding. Also checks the rebuild contract comfy's
prefetch relies on: `type(adapter)(loaded_keys, weights)`.
"""

import importlib.util
import pathlib
import sys

import torch

PLUGIN = "D:/comfyui/ComfyUI/custom_nodes/comfyui-moss-nara/nara.py"
# The plugin imports `comfy.*`: make it resolvable whatever the working directory.
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))
spec = importlib.util.spec_from_file_location("moss_nara_plugin", PLUGIN)
nara = importlib.util.module_from_spec(spec)
spec.loader.exec_module(nara)

EPS = torch.finfo(torch.float64).eps


def reference(W, x, ts, ds, variant, core, m, out_axis):
    """The bypass hook's output in fp64: base + m((r-1) base + r dW x)."""
    W, x, core = W.double(), x.double(), core.double()
    dW = nara.part_delta(variant, {k: v.double() for k, v in ts.items()}, core, 1.0, torch.float64)
    y = W @ x.T
    if ds is None:
        return y + m * (dW @ x.T)
    if out_axis:
        r = ds.double() / ((W + dW).norm(dim=1) + EPS)
        return y + m * ((r.unsqueeze(1) - 1) * y + r.unsqueeze(1) * (dW @ x.T))
    c = ds.double() / ((W + dW).norm(dim=0) + EPS)
    xc = x * c
    return y + m * ((W @ xc.T) + (dW @ xc.T) - y)


def case(variant, hyper, dora, out_axis, rank, dim=(64, 48)):
    out_f, in_f = dim
    gen = torch.Generator().manual_seed(1234)
    W = torch.randn(out_f, in_f, generator=gen) * 0.05
    x = torch.randn(5, in_f, generator=gen)
    if variant == "lora":
        ts = {"lora_up.weight": torch.randn(out_f, rank, generator=gen) * 0.1,
              "lora_down.weight": torch.randn(rank, in_f, generator=gen) * 0.1}
    elif variant == "loha":
        ts = {"hada_w1_a": torch.randn(out_f, rank, generator=gen) * 0.1,
              "hada_w1_b": torch.randn(rank, in_f, generator=gen) * 0.1,
              "hada_w2_a": torch.randn(out_f, rank, generator=gen) * 0.1,
              "hada_w2_b": torch.randn(rank, in_f, generator=gen) * 0.1}
    else:
        ts = {"lokr_w1_a": torch.randn(8, 2, generator=gen) * 0.1,
              "lokr_w1_b": torch.randn(2, 6, generator=gen) * 0.1,
              "lokr_w2_a": torch.randn(8, rank, generator=gen) * 0.1,
              "lokr_w2_b": torch.randn(rank, 8, generator=gen) * 0.1}
    ds = (torch.rand(out_f if out_axis else in_f, generator=gen) + 0.5) if dora else None
    parts = [(None, float(rank), ts, ds, {})]

    hyper_net = None
    if hyper:
        torch.manual_seed(7)
        hyper_net = nara.NaraHyper(rank, hidden1=8, hidden2=8, embed_dim=8)
        for p in hyper_net.parameters():
            torch.nn.init.normal_(p, std=0.01)
    sigma = 0.37
    nara.set_sigma(sigma)
    core = nara._core(hyper_net, sigma) if hyper_net is not None else torch.eye(rank)

    m = 0.8
    adapter = nara.NaraWeightAdapter.from_parts({"x"}, parts, hyper_net, variant, 0.5)
    Wp = adapter.calculate_weight(W.clone(), "w.key", m, 1.0, None, None)
    got = Wp.double() @ x.double().T
    want = reference(W, x, ts, ds, variant, core, m, out_axis)

    rebuilt = type(adapter)(adapter.loaded_keys, adapter.weights)
    Wp2 = rebuilt.calculate_weight(W.clone(), "w.key", m, 1.0, None, None)
    assert torch.equal(Wp, Wp2), "rebuilt adapter differs"

    err = (got - want).abs().max().item()
    rel = err / want.abs().max().item()
    print(f"{variant:4s} hyper={int(hyper)} dora={int(dora)} out={int(out_axis)}  "
          f"max_abs={err:.3e} rel={rel:.3e}")
    return rel


def main():
    worst = 0.0
    for variant, rank in (("lora", 8), ("loha", 8), ("lokr", 4)):
        for hyper in (False, True):
            cases = [(False, True), (True, True)] if variant == "lokr" else \
                    [(False, True), (True, True), (True, False)]
            for dora, out_axis in cases:
                worst = max(worst, case(variant, hyper, dora, out_axis, rank))
    print(f"worst rel={worst:.3e}")
    if worst > 1e-5:
        print("FAIL: the weight patch does not reproduce the bypass epilogue")
        return 1
    print("OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())