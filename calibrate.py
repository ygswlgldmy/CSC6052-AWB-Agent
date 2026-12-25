"""Generate Table 1 decisions from masked calibration images and a frozen Qwen model."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForImageTextToText

ADAPTER_SHA256 = "cf6ae51e5462a7cb4b4865b4f27a62e976f5f824e126d550612022ddaa8c35f1"
ARMS = ("both", "none", "image", "text", "base")
WHITE = 16383
BATCH = 10
ROUNDS = 30
# Use the original prompt verbatim. The controller interprets the letter as
# a perturbation in log illuminant space, not a literal gain instruction.
prompt = """A white balance has already been applied to this photograph.
Judge the overall remaining color cast. Naturally colored objects may be saturated.
Which direction should the red and blue gains move relative to green?
Return exactly one letter.
A: decrease red
B: decrease red and blue
C: decrease blue
D: increase red and decrease blue
E: increase red
F: increase red and blue
G: increase blue
H: decrease red and increase blue"""
angles = np.arange(8) * np.pi / 4
dirs = np.stack([np.cos(angles), np.sin(angles)], 1)


class LoRA(torch.nn.Module):
    def __init__(self, original):
        super().__init__()
        self.original = original
        self.down = torch.nn.Linear(
            original.in_features, 8, bias=False, device=original.weight.device
        )
        self.up = torch.nn.Linear(
            8, original.out_features, bias=False, device=original.weight.device
        )

    def forward(self, x):
        return self.original(x) + self.up(self.down(x.float())).to(x.dtype) * 2


def load_model(base_path, adapter):
    proc = AutoProcessor.from_pretrained(base_path, local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(
        base_path,
        local_files_only=True,
        dtype=torch.bfloat16,
        device_map={"": "cuda:0"},
        attn_implementation="sdpa",
    ).eval()
    ids = [proc.tokenizer.encode(c, add_special_tokens=False) for c in "ABCDEFGH"]
    if not all(len(i) == 1 for i in ids):
        raise ValueError("Expected single-token letters")
    tokens = [i[0] for i in ids]
    proc.tokenizer.padding_side = "left"
    model.requires_grad_(False)
    for name, layer in list(model.named_modules()):
        if (
            ".language_model.layers." in name
            and name.endswith((".q_proj", ".v_proj", ".o_proj"))
            and isinstance(layer, torch.nn.Linear)
        ):
            parent, key = name.rsplit(".", 1)
            setattr(model.get_submodule(parent), key, LoRA(layer))
    params = {name: p for name, p in model.named_parameters() if p.requires_grad}
    state = torch.load(adapter, map_location="cpu", weights_only=True)
    if not params or set(params) != set(state):
        raise ValueError("Adapter and model parameter keys differ")
    return proc, model, tokens, params, state


def observe(x, p, scale):
    current = np.log2(p[[0, 2]] / p[1])
    ratios = np.array([2 ** -current[0], 1, 1, 2 ** -current[1]])
    lo = np.log2(1024 / 4096) - np.log2(ratios).min()
    hi = np.log2(16383 / 4096) - np.log2(ratios).max()
    shift = min(max(0.0, lo), hi)
    codes = np.floor(4096 * ratios * 2**shift + 0.5) / 4096 / 2**shift
    gains = codes[[0, 1, 3]]
    valid = x.min(2) > 0
    s = x[valid][:: max(1, (int(valid.sum()) + 11999) // 12000)] / WHITE * gains
    lum = s.mean(1)
    bright = np.quantile(lum, 0.8)
    floor = max(float(np.quantile(lum, 0.99)) * 0.03, 1e-7)
    keep = (lum >= floor) & (s.min(1) >= floor * 0.1)
    ratios = np.log2(s[keep][:, [0, 2]] / s[keep][:, 1:2])
    lines = ["Current-image statistics in linear RGB. Pair order is log2(R/G), log2(B/G)."]
    for name, values in [
        ("usable pixels", ratios),
        ("brightest 20% of pixels", ratios[lum[keep] >= bright]),
    ]:
        if len(values) < 16:
            lines.append(f"{name}: insufficient usable pixels")
            continue
        center = np.median(values, axis=0)
        spread = np.median(np.abs(values - center), axis=0)
        lines.append(
            f"{name}: median ({center[0]:+.3f}, {center[1]:+.3f}); MAD ({spread[0]:.3f}, {spread[1]:.3f}); n={len(values)}"
        )
    lines.append(f"Usable fraction: {keep.mean():.3f}.")
    z = np.clip(x * gains * scale, 0, 1)
    z = np.where(z <= 0.0031308, 12.92 * z, 1.055 * z ** (1 / 2.4) - 0.055)
    z[~valid] = 0
    image = Image.fromarray(np.rint(z * 255).astype("uint8"))
    image.thumbnail((384, 384), Image.Resampling.LANCZOS)
    return image, prompt + "\n\n" + "\n".join(lines)


def classify(proc, model, tokens, messages):
    inputs = proc.apply_chat_template(
        messages,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        padding=True,
        add_generation_prompt=True,
        enable_thinking=False,
    ).to("cuda")
    with torch.inference_mode():
        logits = model(**inputs, use_cache=False, logits_to_keep=1).logits[:, -1].float()[:, tokens]
        if not torch.isfinite(logits).all():
            raise ValueError("Non-finite model logits")
        return logits.argmax(-1).tolist()


def prepare(data, ident):
    raw = np.load(data / f"{ident}.npy", allow_pickle=False)
    if raw.shape != (256, 384, 3) or raw.dtype != np.uint16:
        raise ValueError("Invalid preview")
    pix = raw[raw.max(2) > 0]
    g = pix.mean(0)
    g = g / np.linalg.norm(g)
    scale = 1 / np.percentile((pix * g[1] / g).max(1), 99.95)
    x = raw.astype("f")
    m = x[(x.min(2) > 0) & (x.max(2) < 0.99 * WHITE)].mean(0)
    return x, np.log(m[[0, 2]] / m[1]), scale


def render(inputs, offset):
    return [
        observe(x, np.exp([uv[0] + offset[0], 0.0, uv[1] + offset[1]]), scale)
        for x, uv, scale in inputs
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="Directory produced by prepare.py")
    parser.add_argument("output", type=Path, help="Directory for fresh per-arm JSON files")
    parser.add_argument("--model", type=Path, required=True, help="Local Qwen3.5-4B snapshot")
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    args = parser.parse_args()
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        parser.error("Use a CUDA device with bfloat16 support")
    if len(args.arms) != len(set(args.arms)):
        parser.error("Specify each arm only once")
    args.output.mkdir(exist_ok=True, parents=True)
    for arm in args.arms:
        if (args.output / f"{arm}.json").exists():
            parser.error(f"Existing {arm}.json. Choose a new output directory or different arms.")
    cfg = json.loads((args.data / "config.json").read_text(encoding="utf8"))
    ids0 = cfg["calibration_sony"]
    if len(ids0) != 30 or len(set(ids0)) != 30 or not set(ids0) <= set(range(371, 701)):
        raise ValueError("Expected 30 distinct Sony IDs")
    adapter = Path(__file__).with_name("adapter.pt")
    if hashlib.sha256(adapter.read_bytes()).hexdigest() != ADAPTER_SHA256:
        raise ValueError("LoRA checkpoint SHA-256 mismatch")
    torch.manual_seed(6052)
    axes = np.asarray(cfg["axes"])
    images = [prepare(args.data, ident) for ident in ids0]
    initial = render(images, np.zeros(2))
    proc, model, tokens, params, state = load_model(args.model, adapter)
    print("GPU", torch.cuda.get_device_name(), flush=True)
    for arm in args.arms:
        path = args.output / f"{arm}.json"
        with torch.no_grad():
            for name, p in params.items():
                if arm == "base":
                    p.zero_()
                else:
                    p.copy_(state[name])
        theta = np.zeros(2)
        prev = None
        step = cfg["initial_step"]
        trace = []
        torch.cuda.synchronize()
        start = time.monotonic()
        for i in range(ROUNDS):
            current = render(images, theta @ axes)
            messages = []
            for a, b in zip(initial, current):
                im = (b if arm in ("both", "image", "base") else a)[0]
                text = (b if arm in ("both", "text", "base") else a)[1]
                messages.append(
                    [
                        dict(
                            role="user",
                            content=[dict(type="image", image=im), dict(type="text", text=text)],
                        )
                    ]
                )
            votes = []
            for j in range(0, len(messages), BATCH):
                votes.extend(classify(proc, model, tokens, messages[j : j + BATCH]))
            if len(votes) != 30:
                raise ValueError("Incomplete vote vector")
            direction = -dirs[votes].mean(0)
            if prev is not None and direction @ prev < 0:
                step *= 0.5
            theta = np.clip(
                theta + np.log(2) * step * direction @ np.linalg.inv(axes), *cfg["bounds"]
            )
            prev = direction
            elapsed = time.monotonic() - start
            trace.append(dict(votes=votes, step=step, theta=theta.tolist(), seconds=elapsed))
            print(arm, i + 1, theta, round(elapsed, 2), flush=True)
        with path.open("x", encoding="utf8") as f:
            json.dump(dict(arm=arm, ids=ids0, trace=trace), f)


if __name__ == "__main__":
    main()
