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


def effective_width_ms(inj, instrument) -> float:
    """Effective pulse width at the injection DM, in ms.

    Combines the intrinsic FWHM, the intra-channel dispersion smearing at the
    injection DM, and the sampling time in quadrature.
    """
    from neurofrb.multirate import intra_channel_smearing_ms
    smear = intra_channel_smearing_ms(inj.dm, instrument)
    return float(np.sqrt(inj.width_ms ** 2 + smear ** 2 + instrument.dt_ms ** 2))


def band_dispersion_per_dm_ms(instrument) -> float:
    """Full-band dispersion delay per unit DM, κ, in ms per pc cm⁻³.

    κ = K_DM · (1/f_bot² − 1/f_top²).  A DM error of ΔDM disperses a pulse
    across the band by κ·ΔDM ms.
    """
    from neurofrb import K_DM
    return K_DM * (1.0 / instrument.f_bot_mhz ** 2 - 1.0 / instrument.f_top_mhz ** 2)


def match_tolerances(inj, instrument, dm_floor: float = 10.0,
                     t_floor_ms: float = 25.0) -> tuple:
    """Physically-motivated per-injection (DM, time) match tolerances.

    DM tolerance = max(dm_floor, W_eff / κ): the DM error that disperses the
    pulse across the band by its own effective width W_eff, floored so that
    narrow pulses are not held to sub-DM-trial accuracy.  This is *relative*
    (grows with pulse width), as a flat absolute tolerance is simultaneously
    too tight for wide pulses and too loose for narrow ones.

    Time tolerance = max(0.5·W_eff, t_floor_ms): half the effective width,
    floored at the coarsest scrunch-band localisation scale.

    Returns (dm_tolerance_pc_cm3, time_tolerance_ms).
    """
    weff = effective_width_ms(inj, instrument)
    kappa = band_dispersion_per_dm_ms(instrument)
    return max(dm_floor, weff / kappa), max(0.5 * weff, t_floor_ms)


def match_candidates_to_injections(
    candidates: list,
    injections: list,
    dm_tolerance: float = 50.0,
    time_tolerance_ms: float = 200.0,
    instrument=None,
    dm_floor: float = 10.0,
    t_floor_ms: float = 25.0,
) -> dict:
    """Match candidates to injections with one-to-one greedy assignment.

    Each injection is claimed by at most one candidate (the highest-SNR one
    within tolerance).  Each candidate is a TP if it claims an injection,
    otherwise a FP.  This ensures len(true_positives) <= len(injections).

    Matching criterion:
      * If ``instrument`` is given (the default analysis path), a
        physically-motivated *relative* tolerance is used per injection,
        ``match_tolerances(inj, instrument, dm_floor, t_floor_ms)`` — the DM
        tolerance scales with the pulse's effective width (floored at
        ``dm_floor`` pc cm⁻³) and the time window is half the effective width
        (floored at ``t_floor_ms``).
      * If ``instrument`` is None, the legacy fixed scalar tolerances
        ``dm_tolerance`` (pc cm⁻³) and ``time_tolerance_ms`` are used.

    Returns dict with:
        'true_positives': list of (candidate, matched_injection) pairs,
            one entry per detected injection
        'false_positives': list of candidates that did not match any injection
        'detected_injections': list of injections matched by at least one candidate
        'missed_injections': list of injections with no matching candidate
        'n_tp': number of detected injections (== len(detected_injections))
        'completeness': fraction of injections detected
        'fp_count': number of false positives
        'fp_per_injection': fp_count / max(1, len(injections))
    """
    # Per-injection tolerances (precomputed once, not per candidate).
    if instrument is not None:
        inj_tol = [match_tolerances(inj, instrument, dm_floor, t_floor_ms)
                   for inj in injections]
    else:
        inj_tol = [(dm_tolerance, time_tolerance_ms)] * len(injections)

    # Build all valid (candidate_idx, injection_idx, dm_err) triples within tolerance.
    valid = []
    for ci, c in enumerate(candidates):
        for ii, inj in enumerate(injections):
            dm_tol, t_tol = inj_tol[ii]
            dm_err = abs(c.dm - inj.dm)
            t_err_ms = abs(c.time_s - inj.t0_s) * 1000.0
            if dm_err <= dm_tol and t_err_ms <= t_tol:
                valid.append((ci, ii, dm_err))

    # Greedy one-to-one assignment: prefer highest-SNR candidate per injection.
    # Sort by candidate SNR descending so the brightest candidate wins each injection.
    valid.sort(key=lambda x: -candidates[x[0]].snr)

    claimed_cands = set()
    claimed_injs = set()
    tp_list = []

    for ci, ii, _ in valid:
        if ci in claimed_cands or ii in claimed_injs:
            continue
        claimed_cands.add(ci)
        claimed_injs.add(ii)
        tp_list.append((candidates[ci], injections[ii]))

    fp_list = [c for ci, c in enumerate(candidates) if ci not in claimed_cands]
    detected_injections = [injections[ii] for ii in sorted(claimed_injs)]
    missed_injections = [
        injections[ii] for ii in range(len(injections)) if ii not in claimed_injs
    ]

    return {
        "true_positives": tp_list,
        "false_positives": fp_list,
        "detected_injections": detected_injections,
        "missed_injections": missed_injections,
        "n_tp": len(detected_injections),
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