"""Lead-by-lead waveform morphology on a 625-point window."""
import warnings

import numpy as np
from scipy.signal import find_peaks, peak_widths, periodogram


PER_LEAD = [
    "q10", "q25", "q75", "q90", "rms", "mean", "abs_median", "abs_q99",
    "positive_energy_fraction", "abs_above_half_fraction",
    "diff_abs_median", "diff_abs_q90", "diff_abs_q99", "diff2_abs_q90",
    "zero_crossing_fraction", "power_fraction_0_001", "power_fraction_001_0025",
    "power_fraction_0025_005", "power_fraction_005_01", "power_fraction_01_05",
    "power_entropy", "power_centroid", "acf_peak_similarity", "acf_peak_lag_fraction",
    "detected_peak_median_width_fraction", "detected_peak_polarity",
    "peak_interval_fraction", "peak_interval_cv", "relative_amplitude",
]


def runs(mask):
    d = np.diff(np.r_[False, mask, False].astype(np.int8))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def lead_summary(values, observed):
    """29 features, with the final report-relative-amplitude slot filled later."""
    result = np.full(len(PER_LEAD), np.nan, dtype=np.float64)
    observed = np.asarray(observed, bool) & np.isfinite(values)
    # Very short fragments cannot characterize morphology reliably. Retain
    # their existence in the receipt, but do not manufacture feature values.
    segments = [np.asarray(values[a:b], np.float64) for a, b in runs(observed) if b - a >= 8]
    if not segments or sum(map(len, segments)) < 32:
        return result, np.nan
    segments = [v - np.median(v) for v in segments]
    raw = np.concatenate(segments)
    scale = float(np.quantile(np.abs(raw), .95))
    if scale <= 1e-10:
        # This measured flat trace has no identifiable periodic/peak shape.
        result[:8] = 0
        result[9:15] = 0
        return result, 0.
    segments = [v / scale for v in segments]
    z = np.concatenate(segments)
    q = np.quantile(z, [.1, .25, .75, .9])
    result[:8] = [*q, np.sqrt(np.mean(z * z)), np.mean(z), np.median(np.abs(z)), np.quantile(np.abs(z), .99)]
    result[8] = float(np.sum(np.square(z[z > 0])) / np.sum(np.square(z)))
    result[9] = float(np.mean(np.abs(z) > .5))
    # Adjacent differences and sign changes are computed INSIDE each run.
    dz = np.concatenate([np.diff(v) for v in segments if len(v) > 1])
    ddz = np.concatenate([np.diff(v, n=2) for v in segments if len(v) > 2])
    result[10:13] = np.quantile(np.abs(dz), [.5, .9, .99])
    result[13] = np.quantile(np.abs(ddz), .9)
    result[14] = sum(np.count_nonzero(
        ((v[:-1] < -1e-9) & (v[1:] > 1e-9)) |
        ((v[:-1] > 1e-9) & (v[1:] < -1e-9))) for v in segments) / sum(len(v) - 1 for v in segments)

    spectra = []
    weights = []
    for v in segments:
        if len(v) >= 32:
            freqs, density = periodogram(v, fs=1., window="hann", nfft=1024, detrend="constant")
            spectra.append(density)
            weights.append(len(v))
    if spectra:
        p = np.average(spectra, axis=0, weights=weights)
        p[0] = 0.
        total = p.sum()
        if total > 1e-12:
            p /= total
            bounds = [0., .01, .025, .05, .1, .500001]
            for j, (lo, hi) in enumerate(zip(bounds[:-1], bounds[1:])):
                result[15 + j] = p[(freqs >= lo) & (freqs < hi)].sum()
            positive = p[p > 0]
            result[20] = -np.sum(positive * np.log(positive)) / np.log(len(p) - 1)
            result[21] = np.sum(p * freqs)

    # Pairwise, run-local normalized autocorrelation. Missing intervals make
    # no pairs, and support past half a segment is deliberately not used.
    numer = np.zeros(313)
    left = np.zeros(313)
    right = np.zeros(313)
    pairs = np.zeros(313, dtype=int)
    for v in segments:
        if len(v) < 100:
            continue
        maxlag = min(312, len(v) // 2)
        ac = np.correlate(v, v, mode="full")[len(v)-1:len(v)+maxlag]
        energy = np.r_[0., np.cumsum(v * v)]
        lag = np.arange(maxlag + 1)
        numer[lag] += ac
        left[lag] += energy[len(v) - lag]
        right[lag] += energy[-1] - energy[lag]
        pairs[lag] += len(v) - lag
    good = (pairs >= 32) & (left * right > 1e-12) & (np.arange(313) >= 50)
    if good.any():
        acf = np.full(313, -np.inf)
        acf[good] = numer[good] / np.sqrt(left[good] * right[good])
        candidates = find_peaks(acf)[0]
        candidates = candidates[good[candidates]]
        if len(candidates):
            peak = candidates[np.argmax(acf[candidates])]
            result[22:24] = [acf[peak], peak / 625.]

    widths = []
    polarities = []
    intervals = []
    for v in segments:
        peaks = find_peaks(np.abs(v), height=.8, prominence=.5, distance=40)[0]
        if len(peaks):
            widths.extend((peak_widths(np.abs(v), peaks, rel_height=.5)[0] / 625.).tolist())
            polarities.extend(np.sign(v[peaks]).tolist())
        if len(peaks) >= 2:
            intervals.extend((np.diff(peaks) / 625.).tolist())
    if widths:
        result[24:26] = [np.median(widths), np.mean(polarities)]
    if intervals:
        result[26] = np.median(intervals)
    if len(intervals) >= 2:
        result[27] = np.std(intervals) / np.mean(intervals)
    return result, scale


def extract_one(pair):
    values, mask = pair
    lead_results = [lead_summary(values[i], mask[i]) for i in range(12)]
    features = np.stack([p[0] for p in lead_results])
    scales = np.array([p[1] for p in lead_results])
    good = np.isfinite(scales)
    positive = scales[good & (scales > 1e-10)]
    if len(positive):
        features[good, -1] = scales[good] / np.median(positive)
    elif good.any():
        features[good, -1] = 0.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        median = np.nanmedian(features, axis=0)
        q25, q75 = np.nanquantile(features, [.25, .75], axis=0)
    result = np.r_[features.ravel(), median, q75 - q25].astype(np.float32)
    assert not np.isinf(result).any()
    return result
