"""TextDiffuser-2 text inpainting (Test Set 2): pinned download + headless sampler, no gradio, no fork.

Weights: JingyeChen22/textdiffuser2-full-ft-inpainting (UNet + CLIP text encoder with 2175 added tokens), the
VAE / tokenizer / DDPM scheduler come from stable-diffusion-v1-5 (exactly what the official TD-2 inpainting demo
loads). Both repos are pinned to a commit.

Why stock diffusers works (no `diffusers_td2` fork): the fork's only change to UNet2DConditionModel is a 9-channel
conv_in and `sample = torch.cat([sample, feature_mask, masked_feature], dim=1)` at the start of forward
(fork commit d9f9626, src/diffusers/models/unet_2d_condition.py). We load the UNet with `in_channels=9` (the weights
ARE 9-channel; the shipped config says 4) and do that concat ourselves = the same channel order as SD inpainting.
Loading is strict: any missing / unexpected / mismatched key raises.

Prompt format (from the demo): caption + ' <|endoftext|><|startoftext|>' + ' l{x0} t{y0} r{x1} b{y1} [c] [h] [a] [r] <|endoftext|>'
with box coordinates on a 128 grid (pixel // 4 on 512x512) and one token per character (printable ASCII only).
"""

from __future__ import annotations

import math
import os
import string
from pathlib import Path

TD2_REPO = "JingyeChen22/textdiffuser2-full-ft-inpainting"
TD2_REVISION = "44ba2e12ef20b8959f942d2d42d0138e4491c46a"  # HF commit, lastModified 2023-12-23
SD_REPO = "stable-diffusion-v1-5/stable-diffusion-v1-5"
SD_REVISION = "451f4fe16113bff5a5d2269ed5ad43b0592e9a14"   # HF commit, lastModified 2024-09-07
TD2_FILES = ["unet/config.json", "unet/diffusion_pytorch_model.bin",
             "text_encoder/config.json", "text_encoder/pytorch_model.bin"]          # ~3.9 GB (fp32 .bin)
SD_FILES = ["vae/config.json", "vae/diffusion_pytorch_model.fp16.safetensors", "scheduler/scheduler_config.json",
            "tokenizer/merges.txt", "tokenizer/special_tokens_map.json", "tokenizer/tokenizer_config.json",
            "tokenizer/vocab.json"]
KAGGLE_INPUT = Path("/kaggle/input")

ALPHABET = string.digits + string.ascii_lowercase + string.ascii_uppercase + string.punctuation + " "
N_COORD = 520           # tokens l0..l519, t.., r.., b.. were added (only 0..127 are used on 512 px)
VOCAB = 49408 + 4 * N_COORD + len(ALPHABET)   # 51583 = text_encoder/config.json vocab_size
GRID = 4                # 512 px -> 128 coordinate grid
CAPTION = "a scanned thermal paper receipt with black printed text"


def is_complete(d: Path) -> bool:
    d = Path(d)
    return all((d / "td2" / f).is_file() for f in TD2_FILES) and all((d / "sd15" / f).is_file() for f in SD_FILES)


def resolve_model(model: str = "auto", cache: str = "/tmp/td2_model") -> tuple[Path, str]:
    """-> (dir holding td2/ and sd15/, where it came from). model: auto | input | download | <dir>."""
    if model not in ("auto", "input", "download"):
        if not is_complete(Path(model)):
            raise FileNotFoundError(f"{model} lacks td2/{TD2_FILES} + sd15/{SD_FILES}")
        return Path(model), "dir"
    if model in ("auto", "input") and KAGGLE_INPUT.is_dir():
        for cfg in sorted(KAGGLE_INPUT.rglob("td2/unet/config.json")):
            if is_complete(cfg.parents[2]):
                return cfg.parents[2], "kaggle-input"
        if model == "input":
            raise FileNotFoundError("no complete TD-2 copy (td2/ + sd15/) under /kaggle/input")
    if is_complete(Path(cache)):
        return Path(cache), "cache"
    from huggingface_hub import snapshot_download
    snapshot_download(TD2_REPO, revision=TD2_REVISION, allow_patterns=TD2_FILES, local_dir=f"{cache}/td2")
    snapshot_download(SD_REPO, revision=SD_REVISION, allow_patterns=SD_FILES, local_dir=f"{cache}/sd15")
    if not is_complete(Path(cache)):
        raise RuntimeError(f"download incomplete in {cache}")
    return Path(cache), f"hf:{TD2_REPO}@{TD2_REVISION[:7]} + {SD_REPO}@{SD_REVISION[:7]}"


def build_tokenizer(sd_dir: Path):
    from transformers import CLIPTokenizer
    tok = CLIPTokenizer.from_pretrained(str(Path(sd_dir) / "tokenizer"))
    for i in range(N_COORD):  # same order as the demo -> same token ids as in training
        for p in "ltrb":
            tok.add_tokens([f"{p}{i}"])
    for c in ALPHABET:
        tok.add_tokens([f"[{c}]"])
    if len(tok) != VOCAB:
        raise RuntimeError(f"tokenizer has {len(tok)} tokens, expected {VOCAB}")
    return tok


def load(model_dir: Path, device: str = "cuda"):
    import torch
    from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel
    from diffusers.utils import logging as dlog
    from transformers import CLIPTextModel
    dlog.set_verbosity_error()
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    model_dir = Path(model_dir)
    dt = torch.float16 if device == "cuda" else torch.float32
    unet, info = UNet2DConditionModel.from_pretrained(
        str(model_dir / "td2"), subfolder="unet", in_channels=9, use_safetensors=False, torch_dtype=dt,
        low_cpu_mem_usage=False, output_loading_info=True)
    bad = {k: v for k, v in info.items() if v}
    if bad or unet.conv_in.weight.shape[1] != 9:
        raise RuntimeError(f"TD-2 UNet did not load cleanly: {bad}, conv_in {tuple(unet.conv_in.weight.shape)}")
    te = CLIPTextModel.from_pretrained(str(model_dir / "td2"), subfolder="text_encoder", torch_dtype=dt)
    if te.config.vocab_size != VOCAB:
        raise RuntimeError(f"text encoder vocab {te.config.vocab_size} != {VOCAB}")
    vae = AutoencoderKL.from_pretrained(str(model_dir / "sd15"), subfolder="vae", variant="fp16", torch_dtype=dt)
    m = {"unet": unet.to(device).eval(), "text_encoder": te.to(device).eval(), "vae": vae.to(device).eval(),
         "tokenizer": build_tokenizer(model_dir / "sd15"),
         "scheduler_dir": str(model_dir / "sd15"), "device": device, "dtype": dt}
    m["scheduler_cls"] = DDPMScheduler
    return m


def unsupported_chars(text: str) -> list[str]:
    return sorted({c for c in text if c not in ALPHABET})


def quantize_box(box, size: int = 512):
    """Pixel box -> (l, t, r, b) on the 128 grid, grown outwards so the edit rectangle covers the whole box."""
    x0, y0, x1, y1 = box
    lim = size // GRID - 1
    return (max(0, int(x0) // GRID), max(0, int(y0) // GRID),
            min(lim, math.ceil(int(x1) / GRID)), min(lim, math.ceil(int(y1) / GRID)))


def edit_mask(qbox, size: int = 512):
    """{0,1} uint8 mask TD-2 is asked to repaint (exactly the rectangle encoded in the prompt)."""
    import numpy as np
    l, t, r, b = qbox
    m = np.zeros((size, size), dtype=np.uint8)
    m[t * GRID:min(size, b * GRID + 1), l * GRID:min(size, r * GRID + 1)] = 1  # PIL rectangle is inclusive
    return m


def prompt_ids(tok, qbox, text: str, caption: str = CAPTION) -> list[int]:
    l, t, r, b = qbox
    chars = " ".join(f"[{c}]" for c in text)
    ids = tok.encode(f"{caption} <|endoftext|><|startoftext|> l{l} t{t} r{r} b{b} {chars} <|endoftext|>")
    if len(ids) > 77:  # the demo silently truncates (= drops characters); we refuse instead
        raise ValueError(f"prompt is {len(ids)} tokens > 77 (text too long: {len(text)} chars)")
    return ids + [tok.pad_token_id] * (77 - len(ids))


def inpaint(m, rgb, box, text: str, seed: int, steps: int = 20, guidance: float = 2.5, caption: str = CAPTION):
    """rgb uint8 512x512x3, box = pixel [x0,y0,x1,y1] -> (raw TD-2 output uint8 512x512x3 = full VAE decode,
    edit mask {0,1} actually repainted)."""
    import numpy as np
    import torch
    import torch.nn.functional as F
    h, w = rgb.shape[:2]
    assert (h, w) == (512, 512), "TD-2 inpainting runs at 512x512"
    dev, dt = m["device"], m["dtype"]
    qbox = quantize_box(box)
    mask = edit_mask(qbox)
    ids = prompt_ids(m["tokenizer"], qbox, text, caption)
    g = torch.Generator(device=dev).manual_seed(int(seed) % (2 ** 63))
    with torch.no_grad():
        cond = m["text_encoder"](torch.tensor([ids], device=dev))[0]
        unc = m["text_encoder"](torch.tensor([[m["tokenizer"].pad_token_id] * 77], device=dev))[0]
        img = torch.from_numpy(rgb).to(dev).permute(2, 0, 1)[None].to(dt) / 127.5 - 1.0
        mk = torch.from_numpy(mask).to(dev)[None, None].to(dt)
        vae = m["vae"]
        masked = vae.encode(img * (1 - mk)).latent_dist.sample(generator=g) * vae.config.scaling_factor
        fmask = F.interpolate(mk, size=(64, 64), mode="nearest")
        sched = m["scheduler_cls"].from_pretrained(m["scheduler_dir"], subfolder="scheduler")
        sched.set_timesteps(steps)
        x = torch.randn((1, 4, 64, 64), generator=g, device=dev, dtype=dt)
        ctx = torch.cat([unc, cond])
        extra = torch.cat([fmask, masked], dim=1).repeat(2, 1, 1, 1)
        for t in sched.timesteps:
            inp = torch.cat([x.repeat(2, 1, 1, 1), extra], dim=1)
            eps_u, eps_c = m["unet"](inp, t, encoder_hidden_states=ctx).sample.chunk(2)
            x = sched.step(eps_u + guidance * (eps_c - eps_u), t, x, generator=g).prev_sample
        out = vae.decode(x / vae.config.scaling_factor).sample
    out = ((out[0].float().clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 0).cpu().numpy()
    return out, mask
