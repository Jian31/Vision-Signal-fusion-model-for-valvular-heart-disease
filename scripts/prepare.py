"""Trace an ECG with known lead boxes and calibration, then crop the same beats."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.signal import find_peaks


LEADS = ("I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6")
CELL_W, CELL_H, SAMPLES = 400, 214, 625
MEASUREMENTS = ("heart_rate_bpm", "pr_ms", "qrs_ms", "qt_ms", "qtc_ms",
                "p_axis_deg", "qrs_axis_deg", "t_axis_deg", "rv5_mv", "sv1_mv")


def read_measurements(folder, record_id):
    with (folder / "structural.csv").open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if set(reader.fieldnames or ()) != {"record_id", *MEASUREMENTS}:
            raise ValueError("Check the column names in structural.csv.")
        rows = list(reader)
    if len(rows) != 1 or rows[0]["record_id"] != record_id:
        raise ValueError("structural.csv must contain one row with the matching record_id.")
    values = {k: float(rows[0][k]) if rows[0][k].strip() else np.nan for k in MEASUREMENTS}
    if any(np.isinf(v) for v in values.values()):
        raise ValueError("Use an empty field for a missing measurement.")
    return values


def trace_ink(page, region, px_per_mv):
    x0, y0, x1, y1 = region["box"]
    if not (0 <= x0 < x1 <= page.width and 0 <= y0 <= region["baseline_y"] < y1 <= page.height):
        raise ValueError(f"Invalid waveform box for {region['lead']}")
    # The raster tracer expects dark waveform ink on a pale grid.
    ink = np.asarray(page.crop(region["box"])).max(axis=2) < 130
    trace = np.full(x1 - x0, np.nan)
    for x, column in enumerate(ink.T):
        positions = np.flatnonzero(column)
        # A steep rasterised stroke may have a one- or two-pixel seam. Distinct
        # ink bands or a completely blank time column remain unobserved.
        if positions.size and not np.any(np.diff(positions) > 3):
            trace[x] = (region["baseline_y"] - y0 - np.median(positions)) / px_per_mv
    return trace


def select_window(traces, px_per_s, heart_rate):
    if len({len(t) for t in traces}) != 1:
        raise ValueError("Co-recorded lead boxes must have the same time origin and width.")
    envelope = []
    for trace in traces:
        if np.isfinite(trace).sum() < 3:
            continue
        strength = np.abs(trace - np.nanmedian(trace))
        scale = np.nanpercentile(strength, 98)
        if scale > 0:
            envelope.append(np.nan_to_num(strength / scale, nan=0.0))
    if not envelope:
        raise ValueError("No readable ink in this lead group.")
    rr_hint = 60 * px_per_s / heart_rate if 25 <= heart_rate <= 250 else None
    min_dist = 0.55 * rr_hint if rr_hint is not None else 0.28 * px_per_s
    energy = np.mean(envelope, axis=0)
    peaks, _ = find_peaks(energy, distance=max(1, round(min_dist)), height=0.45, prominence=0.35)
    if len(peaks) >= 2:
        intervals = np.diff(peaks)
        plausible = intervals if rr_hint is None else intervals[(intervals > .65 * rr_hint) & (intervals < 1.35 * rr_hint)]
        if len(plausible):
            rr = np.median(plausible)
            for n in (3, 2):
                for start in range(len(peaks) - n + 1):
                    beats = peaks[start:start + n]
                    lo = round(beats[0] - 0.40 * rr)
                    hi = round(beats[-1] + 0.60 * rr) + 1
                    if (0 <= lo and hi <= len(energy)
                            and np.all(np.abs(np.diff(beats) - rr) < 0.35 * rr)):
                        return lo, hi, beats
    raise ValueError("Could not identify a two- or three-beat window. Check this lead group.")


def to_window(trace, lo, hi):
    pos = np.linspace(lo, hi - 1, SAMPLES)
    left, right = np.floor(pos).astype(int), np.ceil(pos).astype(int)
    observed = np.isfinite(trace[left]) & np.isfinite(trace[right])
    wave = np.interp(pos, np.arange(len(trace)), trace)
    return pos, np.where(observed, wave, np.nan).astype(np.float32), observed


def assemble_crops(page, windows):
    sheet = Image.new("RGB", (4 * CELL_W, 3 * CELL_H), "white")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=19)
    boxes = np.asarray([item["source_box"] for item in windows])
    widths, heights = boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]
    scale = min((CELL_W - 10) / np.median(widths), (CELL_H - 24) / np.quantile(heights, .9))
    for i, item in enumerate(windows):
        col, row = divmod(i, 3)
        x0, y0 = col * CELL_W, row * CELL_H
        draw.text((x0 + 5, y0 + 2), item["lead"], fill="#202427", font=font)
        patch = page.crop(item["source_box"])
        zoom = min(scale, (CELL_W - 8) / patch.width, (CELL_H - 24) / patch.height)
        w, h = max(1, round(patch.width * zoom)), max(1, round(patch.height * zoom))
        x, y = x0 + (CELL_W - w) // 2, y0 + 21 + (CELL_H - 23 - h) // 2
        sheet.paste(patch.resize((w, h), Image.Resampling.LANCZOS), (x, y))
        item["sheet_box"] = [x, y, x + w, y + h]
    return sheet


def draw_qc(page, windows, waves, px_per_mv, *, show_heading=True):
    # Use one pixel-to-pixel scale on both sides and across all leads.
    width = max(w["source_box"][2] - w["source_box"][0] for w in windows)
    height = max(w["qc_box"][3] - w["qc_box"][1] for w in windows)
    scale = min(1.5, 655 / width)
    w, h = round(width * scale), round(height * scale)
    margin, heading = 72, (70 if show_heading else 6)
    qc = Image.new("RGB", (95 + 2 * (w + 25), heading + len(windows) * (h + 5) + 6), "white")
    draw = ImageDraw.Draw(qc)
    label = ImageFont.load_default(size=18)
    if show_heading:
        title = ImageFont.load_default(size=22)
        draw.text((margin, 10), "Source pixels", font=title, fill="#182a33")
        draw.text((margin + w + 25, 10), "Reconstructed waveform", font=title, fill="#182a33")
        draw.text((margin, 40), "Same time and voltage scale in both columns", font=label, fill="#51646d")
    gains = np.broadcast_to(px_per_mv, (len(windows),))
    for i, (item, wave, gain) in enumerate(zip(windows, waves, gains)):
        x0, y0, x1, y1 = item["qc_box"]
        top = heading + i * (h + 5)
        draw.text((9, top + h // 2 - 8), item["lead"], font=label, fill="#182a33")
        size = (round((x1 - x0) * scale), round((y1 - y0) * scale))
        qc.paste(page.crop(item["qc_box"]).resize(size, Image.Resampling.LANCZOS), (margin, top))
        left = margin + w + 25
        baseline = top + (item["baseline_y"] - y0) * scale
        draw.line((left, baseline, left + size[0] - 1, baseline), fill="#dae0e3")
        xa, xb = item.get("wave_x_px", (x0, x1 - 1))
        xs = left + (np.linspace(xa, xb, SAMPLES) - x0) * scale
        ys = baseline - wave * gain * scale
        valid = np.isfinite(wave)
        edges = np.diff(np.r_[False, valid, False].astype(int))
        for a, b in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
            pts = list(zip(xs[a:b], ys[a:b]))
            if len(pts) == 1:
                draw.point(pts[0], fill="#126672")
            else:
                draw.line(pts, fill="#126672", width=2)
    return qc


def prepare(folder):
    layout = json.loads((folder / "geometry.json").read_text(encoding="utf-8"))
    if "pixels_per_point" in layout and (folder / "raw.pdf").is_file():
        from make_example import rebuild
        return rebuild(folder, folder)
    record_id = layout["record_id"]
    values = read_measurements(folder, record_id)
    regions = layout["leads"]
    if [r["lead"] for r in regions] != list(LEADS):
        raise ValueError("Expected all 12 standard leads in canonical order.")
    px_per_s = layout["px_per_mm_x"] * layout["paper_speed_mm_s"]
    px_per_mv = layout["px_per_mm_y"] * layout["gain_mm_mv"]
    if min(px_per_s, px_per_mv) <= 0:
        raise ValueError("Paper calibration must be positive.")
    with Image.open(folder / "source.png") as source:
        page = source.convert("RGB")
    traces = [trace_ink(page, r, px_per_mv) for r in regions]
    groups = {}
    for j, r in enumerate(regions):
        groups.setdefault(r["sync_group"], []).append(j)
    selected = {group: select_window([traces[j] for j in indices], px_per_s, values["heart_rate_bpm"])
                for group, indices in groups.items()}
    waves, masks, times, marks, windows = [], [], [], [], []
    for r, trace in zip(regions, traces):
        lo, hi, beats = selected[r["sync_group"]]
        pos, wave, observed = to_window(trace, lo, hi)
        if not observed.any():
            raise ValueError(f"No trace in the selected window for {r['lead']}.")
        x0, y0, _, y1 = r["box"]
        ys = r["baseline_y"] - trace[lo:hi] * px_per_mv
        top, bottom = max(y0, int(np.floor(np.nanmin(ys))) - 12), min(y1, int(np.ceil(np.nanmax(ys))) + 13)
        windows.append(dict(lead=r["lead"], baseline_y=r["baseline_y"],
                            source_box=[x0 + lo, top, x0 + hi, bottom],
                            qc_box=[x0 + lo, y0, x0 + hi, y1]))
        waves.append(wave)
        masks.append(observed)
        times.append((pos / px_per_s).astype(np.float32))
        idx = np.rint((beats - lo) / (hi - lo - 1) * (SAMPLES - 1)).astype(np.int16)
        marks.append(np.pad(idx, (0, 3 - len(idx)), constant_values=-1))
    sheet = assemble_crops(page, windows)
    qc = draw_qc(page, windows, waves, px_per_mv)
    sheet.save(folder / "pulse_crops.png")
    qc.save(folder / "signal_qc.png")
    np.savez_compressed(folder / "signal.npz", record_id=record_id, leads=np.array(LEADS),
                        wave_mv=np.stack(waves), observed=np.stack(masks), time_s=np.stack(times),
                        r_peak_index=np.stack(marks))
    (folder / "windows.json").write_text(json.dumps(dict(record_id=record_id, windows=windows),
                                                    indent=2) + "\n", encoding="utf-8")
    print(f"{record_id}: reconstructed {len(waves)} leads × {SAMPLES} samples and saved matched crops.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("record", type=Path, help="Directory containing the ECG page, geometry.json and structural.csv")
    prepare(parser.parse_args().record)
