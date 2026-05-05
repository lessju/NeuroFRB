"""Shared helpers for the analysis scripts.

Defines the injection truth-file schema, candidate-to-injection matching,
and common JSON-incremental-results pattern so each script can be resumable.
"""

import csv
import json
import os
from dataclasses import dataclass, asdict
import numpy as np


@dataclass
class Injection:
    """One injected FRB pulse with known parameters."""
    dm: float           # pc/cm^3
    t0_s: float         # arrival time at top of band, in seconds
    width_ms: float     # intrinsic FWHM
    snr: float          # injected S/N (in floating-point spectrogram space)
    spectral_index: float = 0.0
    label: str = ""     # optional identifier


def load_injections_json(path: str) -> list:
    """Load a list of injections from a JSON file.

    Expected format: a list of dicts with the Injection dataclass fields,
    or a dict with key "injections" containing such a list.
    """
    with open(path) as fh:
        data = json.load(fh)
    if isinstance(data, dict):
        data = data.get("injections", [])
    return [Injection(**d) for d in data]


def save_injections_json(injections: list, path: str) -> None:
    with open(path, "w") as fh:
        json.dump([asdict(inj) for inj in injections], fh, indent=2)


def match_candidates_to_injections(
    candidates: list,
    injections: list,
    dm_tolerance_pct: float = 5.0,
    time_tolerance_ms: float = 50.0,
) -> dict:
    """Match candidates to injections.

    For each candidate:
      - It is a true positive if there is at least one injection within the
        DM and time tolerances.
      - Otherwise it is a false positive.

    For each injection:
      - It is detected if at least one candidate matches it (per criteria above).
      - Otherwise it is missed.

    DM tolerance is in percent of injected DM. Time tolerance is in ms.

    Returns dict with:
        'true_positives': list of (candidate, matched_injection) pairs
        'false_positives': list of candidates with no matching injection
        'detected_injections': list of injections with at least one matching candidate
        'missed_injections': list of injections with no matching candidate
        'completeness': fraction of injections detected
        'fp_count': number of false positives
        'fp_per_injection': fp_count / max(1, len(injections))
    """
    tp_list = []
    fp_list = []
    detected_inj_set = set()

    for c in candidates:
        matched = False
        best_inj_idx = None
        best_dm_err = float("inf")
        for i, inj in enumerate(injections):
            dm_err_pct = abs(c.dm - inj.dm) / max(1e-3, inj.dm) * 100
            t_err_ms = abs(c.time_s - inj.t0_s) * 1000
            if dm_err_pct <= dm_tolerance_pct and t_err_ms <= time_tolerance_ms:
                matched = True
                if dm_err_pct < best_dm_err:
                    best_dm_err = dm_err_pct
                    best_inj_idx = i
        if matched:
            tp_list.append((c, injections[best_inj_idx]))
            detected_inj_set.add(best_inj_idx)
        else:
            fp_list.append(c)

    detected_injections = [injections[i] for i in sorted(detected_inj_set)]
    missed_injections = [
        injections[i] for i in range(len(injections)) if i not in detected_inj_set
    ]

    return {
        "true_positives": tp_list,
        "false_positives": fp_list,
        "detected_injections": detected_injections,
        "missed_injections": missed_injections,
        "completeness": len(detected_injections) / max(1, len(injections)),
        "fp_count": len(fp_list),
        "fp_per_injection": len(fp_list) / max(1, len(injections)),
    }


def make_synthetic_dataset(
    instrument,
    snr: float,
    dm_true: float,
    width_ms: float = 2.0,
    t0_ms: float = 100.0,
    noise_seed: int = 0,
    signal_seed: int = 42,
):
    """Make a (signal, noise) pair of synthetic filterbanks for testing.

    Returns (spec_signal, spec_noise) where spec_signal has the FRB at
    (dm_true, t0_ms, width_ms, snr) and spec_noise is pure noise.
    """
    from neurofrb import make_filterbank
    spec_signal = make_filterbank(
        instrument, include_frb=True, dm_true=dm_true, snr=snr,
        t0_ms=t0_ms, width_ms=width_ms, seed=signal_seed,
    )
    spec_noise = make_filterbank(instrument, include_frb=False, seed=noise_seed)
    return spec_signal, spec_noise


def update_results_json(path: str, key: str, value) -> dict:
    """Read existing results from path (if any), update with key=value, save.

    This is the resume pattern: each test script writes its results
    incrementally so an interruption doesn't lose all progress.
    """
    if os.path.exists(path):
        with open(path) as fh:
            data = json.load(fh)
    else:
        data = {}
    data[key] = value
    with open(path, "w") as fh:
        json.dump(data, fh, indent=2)
    return data


@dataclass
class RawCandidate:
    """Minimal candidate for pipeline-agnostic matching."""
    snr: float
    dm: float
    time_s: float
    pulse_width_samples: int = 0


def load_injections_csv(path: str) -> list:
    """Load injections from *_inj_params.csv produced by the batch injection pipeline.

    Columns used: TOA (arrival time, seconds), SNR, DM, FWHM_1 (width, seconds).
    FWHM_1 values of -999 (not applicable for the pulse shape) are stored as 0.
    """
    injections = []
    with open(path, newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            row = {k.strip(): v.strip() for k, v in row.items() if k and k.strip()}
            if not row.get("TOA"):
                continue
            fwhm1 = float(row["FWHM_1"])
            injections.append(Injection(
                dm=float(row["DM"]),
                t0_s=float(row["TOA"]),
                width_ms=max(0.0, fwhm1) * 1000.0,
                snr=float(row["SNR"]),
            ))
    return injections


def load_heimdall_candidates_csv(path: str) -> list:
    """Load candidates from Heimdall's *_all_candidates.csv format.

    Columns used: snr, dm, stime (arrival time in seconds), width (boxcar
    width in samples — present in standard Heimdall output).
    """
    candidates = []
    with open(path, newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            row = {k.strip(): v.strip() for k, v in row.items() if k and k.strip()}
            try:
                width = int(float(row.get("width", row.get("filter", 0)) or 0))
                candidates.append(RawCandidate(
                    snr=float(row["snr"]),
                    dm=float(row["dm"]),
                    time_s=float(row["stime"]),
                    pulse_width_samples=width,
                ))
            except (KeyError, ValueError):
                continue
    return candidates


def load_results_json(path: str) -> dict:
    if not os.path.exists(path):
        return {}
    with open(path) as fh:
        return json.load(fh)