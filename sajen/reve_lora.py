"""Load and verify the paper's frozen REVE adapter without training code."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import torch
from safetensors.torch import load
from torch import nn
from torch.nn import functional as F

DEFAULT = Path(__file__).resolve().parents[1] / "weights" / "reve_lora_seed42_step5000.json"
BASE = ("brain-bzh/reve-base", "dc2a075c287bb2f6c04ee5875bd79535a0f7dba6")
POSITIONS = ("brain-bzh/reve-positions", "befa5b57a455b77cf302daf610c2e9ed8140bace")
MODULES = tuple(f"transformer.layers.{i}.0.{name}" for i in range(22)
                for name in ("to_qkv", "to_out"))


def verify(manifest=DEFAULT):
    manifest = Path(manifest)
    meta = json.loads(manifest.read_text(encoding="utf-8"))
    if tuple(meta["base"]) != BASE or tuple(meta["positions"]) != POSITIONS or (
        meta["rank"], meta["alpha"], meta["seed"], meta["step"]
    ) != (4, 8, 42, 5000):
        raise ValueError("Unexpected adapter provenance or configuration")
    blob = manifest.with_suffix(".safetensors").read_bytes()
    if hashlib.sha256(blob).hexdigest() != meta["sha256"]:
        raise ValueError("Adapter SHA-256 mismatch")
    tensors = load(blob)
    if set(tensors) != {f"{path}.{suffix}" for path in MODULES for suffix in ("a", "b")}:
        raise ValueError("Unexpected adapter tensor keys")
    for key, tensor in tensors.items():
        rank_axis = 0 if key.endswith(".a") else 1
        if (tensor.ndim != 2 or tensor.shape[rank_axis] != meta["rank"]
                or not tensor.is_floating_point() or not torch.isfinite(tensor).all()):
            raise ValueError(f"Invalid adapter matrix: {key}")
    return meta, tensors


class FrozenLoRA(nn.Module):
    def __init__(self, base, a, b, scale):
        super().__init__()
        self.base = base
        self.register_buffer("a", a.to(base.weight))
        self.register_buffer("b", b.to(base.weight))
        self.scale = scale

    def forward(self, x):
        return self.base(x) + F.linear(F.linear(x, self.a), self.b) * self.scale


def load_reve(manifest=DEFAULT, *, cache_dir=None, local_files_only=False, adapted=True):
    """Return (encoder, position_bank) from the pinned upstream revisions."""
    os.environ.setdefault("USE_TF", "0")
    os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
    from transformers import AutoModel

    meta, state = verify(manifest) if adapted else (None, None)
    opts = dict(cache_dir=cache_dir, trust_remote_code=True, local_files_only=local_files_only)
    encoder = AutoModel.from_pretrained(BASE[0], revision=BASE[1], **opts)
    positions = AutoModel.from_pretrained(POSITIONS[0], revision=POSITIONS[1], **opts)
    if adapted:
        for path in MODULES:
            module = encoder.get_submodule(path)
            a, b = state[path+".a"], state[path+".b"]
            if a.shape != (meta["rank"], module.in_features) or b.shape != (module.out_features, meta["rank"]):
                raise ValueError(f"Adapter shape does not match base: {path}")
            parent, name = path.rsplit(".", 1)
            setattr(encoder.get_submodule(parent), name, FrozenLoRA(module, a, b, meta["alpha"]/meta["rank"]))
    return encoder.eval().requires_grad_(False), positions.eval().requires_grad_(False)


@torch.inference_mode()
def ordered_tokens(encoder, positions, trials, channels):
    """Extract ordered tokens from preprocessed [trials, channels, samples] input."""
    if trials.ndim != 3 or len(channels) != trials.shape[1] or trials.shape[-1] != 600:
        raise ValueError("Expected [trials, channels, 600] and one name per channel")
    trials = trials.to(next(encoder.parameters()))
    coords = positions(list(channels)).to(trials)
    if coords.shape[0] != len(channels):
        raise ValueError("At least one channel has no position in the pinned bank")
    patches = trials.unfold(2, encoder.patch_size, encoder.patch_size-encoder.overlap_size)
    coords = encoder.fourier4d.add_time_patch(coords.expand(len(trials), -1, -1), patches.shape[2])
    sequence = encoder.to_patch_embedding(patches).flatten(1, 2)
    sequence = sequence + encoder.ln(encoder.fourier4d(coords) + encoder.mlp4d(coords))
    for attention, feedforward in encoder.transformer.layers:
        sequence = sequence + attention(sequence)
        sequence = sequence + feedforward(sequence)
    return encoder.final_layer(sequence)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT)
    args = parser.parse_args()
    meta, tensors = verify(args.manifest)
    print(f"Verified seed {meta['seed']}, step {meta['step']}: {len(tensors)} tensors, SHA-256 {meta['sha256']}")
