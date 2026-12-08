"""Encode prepared, anonymous ECG directories using the public backbones."""
import argparse
import importlib.util
import json
import math
import re
import warnings
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn

from morphology import extract_one
from prepare import LEADS, read_measurements


def echo_dir(weights):
    return weights / "IntroECG" / "7-EchoNext Minimodel"


def load_echo(weights):
    folder = echo_dir(weights)
    code = folder / "cradlenet" / "models" / "resnet1d_tabular.py"
    spec = importlib.util.spec_from_file_location("echonext_upstream", code)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model = module.ResNet1dWithTabular(7, filter_size=16, num_classes=12)
    checkpoint = folder / "models" / "echonext_multilabel_minimodel" / "weights.pt"
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True)["model"])
    return model.eval()


def load_pulse(weights):
    from safetensors import safe_open
    from transformers import CLIPImageProcessor, CLIPVisionConfig, CLIPVisionModel

    folder = weights / "PULSE-7B"
    config = json.loads((folder / "config.json").read_text())
    if (config["mm_vision_select_layer"] != -2
            or config["mm_vision_tower"].split("/")[-1] != "clip-vit-large-patch14-336"):
        raise ValueError("Expected the PULSE-7B CLIP ViT-L/14-336 vision tower.")
    architecture = CLIPVisionConfig(hidden_size=1024, intermediate_size=4096, num_hidden_layers=24,
                                    num_attention_heads=16, image_size=336, patch_size=14,
                                    projection_dim=768, hidden_act="quick_gelu")
    backbone = CLIPVisionModel(architecture)
    prefix = "model.vision_tower.vision_tower."
    with safe_open(folder / "model-00003-of-00003.safetensors", framework="pt", device="cpu") as shard:
        state = {k[len(prefix):]: shard.get_tensor(k) for k in shard.keys() if k.startswith(prefix)}
    missing, unexpected = backbone.load_state_dict(state, strict=False)
    if set(missing) - {"vision_model.embeddings.position_ids"} or unexpected:
        raise ValueError("PULSE vision tensors do not match the configuration.")
    processor = CLIPImageProcessor(size={"shortest_edge": 336}, crop_size={"height": 336, "width": 336},
                                   image_mean=[.48145466, .4578275, .40821073],
                                   image_std=[.26862954, .26130258, .27577711])
    return backbone.eval(), processor, config["image_grid_pinpoints"]


def image_views(image, processor, grids):
    def score(size):
        scale = min(size[0] / image.width, size[1] / image.height)
        used = min(int(image.width * scale) * int(image.height * scale), image.width * image.height)
        return used, -(size[0] * size[1] - used)

    width, height = max(grids, key=score)
    ratio = min(width / image.width, height / image.height)
    resized = image.resize((min(width, math.ceil(image.width * ratio)),
                            min(height, math.ceil(image.height * ratio))))
    canvas = Image.new("RGB", (width, height))
    canvas.paste(resized, ((width - resized.width) // 2, (height - resized.height) // 2))
    edge = processor.crop_size["height"]
    patches = [canvas.crop((x, y, x + edge, y + edge))
               for y in range(0, height, edge) for x in range(0, width, edge)]
    global_size = processor.size["shortest_edge"]
    views = [image.resize((global_size, global_size)), *patches]
    return processor.preprocess(views, return_tensors="pt")["pixel_values"]


def pooled_views(tokens):
    views = tokens[:, 1:].float().mean(1)
    return (views[0] + views[1:].mean(0)) / 2


def printed_block(fields):
    bounds = {"heart_rate_bpm": (25, 250), "pr_ms": (40, 500), "qrs_ms": (25, 300),
              "qt_ms": (150, 750), "qtc_ms": (180, 850), "rv5_mv": (0, 10), "sv1_mv": (0, 10)}
    features = [fields[k] if lo <= fields[k] <= hi else np.nan for k, (lo, hi) in bounds.items()]
    for k in ("p_axis_deg", "qrs_axis_deg", "t_axis_deg"):
        angle = np.deg2rad(fields[k]) if abs(fields[k]) <= 180 else np.nan
        features.extend([np.sin(angle), np.cos(angle)])
    features.append(features[5] + features[6])
    # Both printed-measurement blocks can be populated from the same reviewed row.
    return np.array(features + [features[i] for i in (0, 1, 2, 3, 4, 5, 6, 9, 10)], dtype="f4")


def beat_blocks(wave, mask, marks):
    phase = np.linspace(-.36, .62, 96)
    template = np.full((12, 96), np.nan)
    for i, row in enumerate(wave):
        peaks = marks[i][marks[i] >= 0]
        if len(peaks) < 2:
            continue
        rr = np.median(np.diff(peaks))
        beats = []
        for anchor in peaks:
            pos = anchor + phase * rr
            safe = np.clip(pos, 0, len(row) - 1)
            seen = (pos == safe) & mask[i, np.floor(safe).astype(int)] & mask[i, np.ceil(safe).astype(int)]
            if seen.mean() < .35:
                continue
            vals = np.where(seen, np.interp(safe, np.arange(len(row)), row), np.nan)
            base = seen & (phase > -.28) & (phase < -.15)
            beats.append(vals - np.nanmedian(vals[base] if base.any() else vals))
        if beats:
            template[i] = np.nanmedian(beats, axis=0)
    scale = max(np.nanpercentile(np.abs(template), 95), 1e-6)
    shape = np.clip(template / scale, -5, 5)
    compact = np.nanmean(shape.reshape(12, 48, 2), axis=-1).ravel()
    features = []
    for lo, hi in [(-.34, -.08), (-.075, .075), (.08, .18), (.18, .48)]:
        section = shape[:, (phase >= lo) & (phase < hi)]
        features.extend(fn(section, axis=1) for fn in (np.nanmin, np.nanmax, np.nanmean))
    return compact.astype("f4"), np.concatenate(features).astype("f4")


def safe_id(value):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", value):
        raise ValueError("Use a non-identifying record_id made of letters, digits, underscores or hyphens.")
    return value


@torch.inference_mode()
def encode_record(folder, echo, vision, processor, grids, params, device):
    with np.load(folder / "signal.npz", allow_pickle=False) as sig:
        rid = safe_id(str(sig["record_id"].item()))
        if tuple(sig["leads"]) != LEADS:
            raise ValueError("Unexpected lead order.")
        raw, mask, marks = sig["wave_mv"], sig["observed"], sig["r_peak_index"]
    if (raw.shape != (12, 625) or mask.shape != raw.shape or mask.dtype != bool
            or marks.shape != (12, 3) or not mask.any(1).all() or not np.isfinite(raw[mask]).all()):
        raise ValueError("Expected a valid 12 × 625 waveform, observed mask and beat indices.")
    geometry = json.loads((folder / "windows.json").read_text())
    if geometry["record_id"] != rid or [r["lead"] for r in geometry["windows"]] != list(LEADS):
        raise ValueError("Crop and waveform identifiers or lead order differ.")
    fields = read_measurements(folder, rid)
    centred = np.where(mask, raw, np.nan)
    centred -= np.nanmedian(centred, axis=1, keepdims=True)
    abs_values = np.abs(centred[mask])
    ref = max(np.quantile(abs_values, .95), abs_values.max() / 3.9, 1e-8)
    wave = centred / ref
    lo, hi, mu, sd = (np.asarray(params[k], "f4")[:, None] for k in ("lowerbound", "upperbound", "mean", "std"))
    counts = wave * (.5 * 1000 / 4.88)
    z = np.where(mask, (np.clip(counts, lo, hi) - mu) / sd, 0).astype("f4")
    signal = torch.from_numpy(z).unsqueeze(0).to(device)
    prefix = echo[0](signal)
    last = echo[1](prefix)
    pooled = torch.cat([last.mean(2), last.amax(2)], dim=1)
    concepts = echo[2](torch.cat([pooled, pooled.new_zeros(1, 7)], dim=1)).sigmoid()
    with Image.open(folder / "pulse_crops.png") as image:
        if image.size != (1600, 642):
            raise ValueError("Expected a 1600 × 642 original-crop sheet.")
        pixels = image_views(image.convert("RGB"), processor, grids)
    cache = []
    hook = vision.vision_model.encoder.layers[-2].mlp.fc2.register_forward_pre_hook(
        lambda module, inputs: cache.append(pooled_views(inputs[0])))
    try:
        output = vision(pixels.to(device), output_hidden_states=True)
    finally:
        hook.remove()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        template, amplitudes = beat_blocks(wave, mask, marks)
    blocks = dict(measurements=printed_block(fields), morphology=extract_one((wave, mask)),
                  template=template, amplitudes=amplitudes, prefix=prefix[0], echo=pooled[0],
                  concepts=concepts[0], pulse=pooled_views(output.hidden_states[-2]), adapter_input=cache[0])
    return rid, {k: v.cpu().numpy() if torch.is_tensor(v) else v for k, v in blocks.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--record", type=Path)
    source.add_argument("--records", type=Path, help="Parent of prepared record folders")
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    records = [args.record] if args.record else sorted(f.parent for f in args.records.glob("*/signal.npz"))
    if not records:
        parser.error("No prepared records were found.")
    if args.device == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    base = load_echo(args.weights).to(args.device).eval()
    prefix = nn.Sequential(base.conv1, base.bn1, base.relu, base.maxpool, base.layer1, base.layer2,
                           base.layer3, *list(base.layer4.children())[:-1]).eval()
    echo = (prefix, base.layer4[-1], base.output)
    bundle = echo_dir(args.weights) / "models" / "echonext_multilabel_minimodel"
    params = json.loads((bundle / "waveform_normalization_params.json").read_text())
    vision, processor, grids = load_pulse(args.weights)
    vision.to(args.device)
    args.out.mkdir(parents=True, exist_ok=True)
    seen = set()
    for folder in records:
        rid, blocks = encode_record(folder, echo, vision, processor, grids, params, args.device)
        if rid in seen:
            raise ValueError(f"Duplicate record_id: {rid}")
        seen.add(rid)
        path = args.out / f"{rid}.npz"
        tmp = path.with_suffix(".partial.npz")
        np.savez_compressed(tmp, record_id=rid, **blocks)
        tmp.replace(path)
    print(f"Encoded {len(records)} record(s).")


if __name__ == "__main__":
    main()
