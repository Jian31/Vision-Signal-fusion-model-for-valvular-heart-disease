"""Rebuild the ECG example from the waveform area of a de-identified PDF."""
import argparse
import json
import math
from pathlib import Path
from shutil import copyfile

import numpy as np
import pymupdf
from PIL import Image

from prepare import LEADS, SAMPLES, assemble_crops, draw_qc, read_measurements


EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "clean_ecg"
SOURCE_FILES = ("raw.pdf", "raw.png", "geometry.json", "structural.csv")


def sample_strokes(strokes, geometry, hz):
    """Read mV from the PDF pen strokes on the calibrated acquisition time grid."""
    left, top, right, bottom = geometry["box_pt"]
    x0, y0, x1, y1 = strokes.T
    inside = ((x0 >= left - .001) & (x1 <= right + .001)
              & (np.minimum(y0, y1) >= top) & (np.maximum(y0, y1) <= bottom))
    lines = strokes[inside]
    if not len(lines):
        raise ValueError(f"No waveform strokes in {geometry['lead']}.")
    lines = lines[np.argsort(lines[:, 0], kind="stable")]
    start, end = geometry["window_s"]
    ticks = np.arange(math.floor(start * hz) - 1, math.ceil(end * hz) + 2) / hz
    x = geometry["origin_x_pt"] + ticks * geometry["pt_per_s"]
    # Adjacent endpoints on the original device are quantised in PDF points.
    current = np.clip(np.searchsorted(lines[:, 0], x, side="right") - 1, 0, len(lines) - 1)
    following = np.minimum(current + 1, len(lines) - 1)
    tol = .075
    use_next = (x > lines[current, 2] + tol) & (np.abs(x - lines[following, 0]) <= tol)
    a, b, c, d = lines[np.where(use_next, following, current)].T
    seen = (x >= a - tol) & (x <= c + tol)
    y = b + (d - b) * np.clip((x - a) / (c - a), 0, 1)
    voltage = np.where(seen, (geometry["baseline_y_pt"] - y) / geometry["pt_per_mv"], np.nan)

    fractions = np.asarray(geometry["peak_fraction"])
    beat_grid = np.linspace(start, end, 250 * len(fractions) + 1)
    beat_wave = np.interp(beat_grid, ticks, voltage)
    time = np.linspace(start, end, SAMPLES)
    wave = np.interp(time, beat_grid, beat_wave).astype("f4")
    indices = np.rint(fractions * (SAMPLES - 1)).astype("int16")
    return wave, time.astype("f4"), np.pad(indices, (0, 3 - len(indices)), constant_values=-1)


def rebuild(source, output):
    layout = json.loads((source / "geometry.json").read_text(encoding="utf-8"))
    rid, leads, scale = layout["record_id"], layout["leads"], layout["pixels_per_point"]
    if [r["lead"] for r in leads] != list(LEADS):
        raise ValueError("Expected the 12 standard leads in order.")
    read_measurements(source, rid)
    with pymupdf.open(source / "raw.pdf") as doc:
        page = doc[0]
        segments = [item for path in page.get_cdrawings() if path["type"] == "s"
                    for item in path["items"] if item[0] == "l" and item[2][0] > item[1][0]]
        strokes = np.array([[*s[1], *s[2]] for s in segments], dtype=float)
        size = (round(page.rect.width * scale), round(page.rect.height * scale))
    with Image.open(source / "raw.png") as im:
        paper = im.convert("RGB")
    if paper.size != size:
        raise ValueError("The original page image and vector PDF have different geometry.")

    above = max(g["baseline_y_pt"] - g["box_pt"][1] for g in leads)
    below = max(g["box_pt"][3] - g["baseline_y_pt"] for g in leads)
    windows, waves, times, peaks, gains = [], [], [], [], []
    for g in leads:
        wave, time, marks = sample_strokes(strokes, g, layout["native_hz"])
        if not np.isfinite(wave).any():
            raise ValueError(f"No observed samples in {g['lead']}.")
        waves.append(wave)
        times.append(time)
        peaks.append(marks)
        gains.append(g["pt_per_mv"] * scale)
        xa, xb = (g["origin_x_pt"] + np.asarray(g["window_s"]) * g["pt_per_s"]) * scale
        l, r = math.floor(xa), math.ceil(xb) + 1
        base = g["baseline_y_pt"]
        crop = [l, math.floor(g["box_pt"][1] * scale), r, math.ceil(g["box_pt"][3] * scale)]
        qc = [l, max(0, math.floor((base - above) * scale)),
              r, min(paper.height, math.ceil((base + below) * scale))]
        windows.append(dict(lead=g["lead"], source_box=crop, qc_box=qc,
                            wave_x_px=[xa, xb], baseline_y=base * scale))

    output.mkdir(parents=True, exist_ok=True)
    if output.resolve() != source.resolve():
        for name in SOURCE_FILES:
            copyfile(source / name, output / name)
    assemble_crops(paper, windows).save(output / "pulse_crops.png")
    draw_qc(paper, windows, waves, gains, show_heading=False).save(output / "signal_qc.png")
    values = np.stack(waves)
    np.savez_compressed(output / "signal.npz", record_id=rid, leads=np.asarray(LEADS),
                        wave_mv=values, observed=np.isfinite(values), time_s=np.stack(times),
                        r_peak_index=np.stack(peaks))
    (output / "windows.json").write_text(json.dumps(dict(record_id=rid, windows=windows),
                                                    indent=2) + "\n", encoding="utf-8")
    print(f"{rid}: rebuilt the 12-lead signal and its matched image crops.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=EXAMPLE)
    rebuild(EXAMPLE, parser.parse_args().output)
