"""Signal-processing detectors that pull location cues out of a clip.

Every detector takes mono float32 audio at 16 kHz and returns a plain dict with at least
`confidence` (0..1) and `explanation`. They use only numpy/scipy so the app runs anywhere;
optional ML models (Whisper) are used when installed.
"""
from __future__ import annotations

import logging

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import butter, find_peaks, hilbert, sosfiltfilt, stft

log = logging.getLogger("echox.detect")
EPS = 1e-12


def clip01(v) -> float:
    return float(np.clip(v, 0.0, 1.0))


def band_env_db(x: np.ndarray, sr: int, lo: float, hi: float, frame_s: float):
    """Frame RMS level (dBFS) of x band-passed to [lo, hi] Hz."""
    hi = min(hi, sr / 2 * 0.98)
    sos = butter(4, [lo, hi], btype="band", fs=sr, output="sos")
    y = sosfiltfilt(sos, x)
    hop = max(1, int(frame_s * sr))
    n = len(y) // hop
    if n == 0:
        return np.zeros(0), np.zeros(0)
    fr = y[: n * hop].reshape(n, hop)
    db = 10 * np.log10(np.mean(fr ** 2, axis=1) + EPS)
    t = (np.arange(n) + 0.5) * hop / sr
    return t, db


def spec(x: np.ndarray, sr: int, nperseg: int, hop: int):
    f, t, z = stft(x, fs=sr, nperseg=nperseg, noverlap=nperseg - hop, boundary=None, padded=False)
    return f, t, (np.abs(z) ** 2)


def _parabolic(y: np.ndarray, i: int) -> float:
    if 0 < i < len(y) - 1:
        a, b, c = y[i - 1], y[i], y[i + 1]
        d = a - 2 * b + c
        if abs(d) > EPS:
            return i + 0.5 * (a - c) / d
    return float(i)


# ---------------------------------------------------------------- aircraft
def detect_aircraft(x: np.ndarray, sr: int) -> dict:
    """A slow loudness swell (>~6 s wide) in 70-1500 Hz, with a tonal engine line whose pitch falls
    (Doppler). Returns the loudness peak time and the measured pitch track for physical matching."""
    t, env = band_env_db(x, sr, 70, 1500, 0.25)
    if len(env) < 20:
        return {"confidence": 0.0, "explanation": "clip too short"}
    sm = uniform_filter1d(env, 8)
    base = np.percentile(sm, 15)
    ip = int(np.argmax(sm))
    prom = float(sm[ip] - base)
    above = sm >= sm[ip] - 6
    lo = ip
    while lo > 0 and above[lo - 1]:
        lo -= 1
    hi = ip
    while hi < len(sm) - 1 and above[hi + 1]:
        hi += 1
    width = float((hi - lo + 1) * 0.25)
    tp = float(t[ip])
    edge = tp < 2.0 or tp > t[-1] - 2.0

    # Pitch track of the engine tone (0.5 s windows, 2 Hz bins). Several candidate tones at the
    # loudness peak are followed outward; the one that behaves most like a Doppler shift wins
    # (falls steadily over a long stretch), which rejects steady background tones.
    f, tt, p = spec(x, sr, 8192, 1024)
    band = (f >= 80) & (f <= 1500)
    fb = f[band]
    dbm = 10 * np.log10(p[band] + EPS)
    idx_axis = np.arange(len(fb))
    track_t, track_f, doppler_drop = [], [], 0.0
    if dbm.shape[1] > 4:
        k0 = int(np.argmin(np.abs(tt - tp)))
        col0 = dbm[:, k0]
        cand, _ = find_peaks(col0, prominence=6, distance=4)
        cand = cand[np.argsort(col0[cand])[::-1][:6]] if len(cand) else np.array([int(np.argmax(col0))])
        best_score = -1.0
        for b0 in cand:
            f_ref = float(np.interp(_parabolic(col0, int(b0)), idx_axis, fb))
            pts = {}
            for direction in (1, -1):
                hist = [f_ref]
                k = k0
                misses = 0
                while 0 <= k < dbm.shape[1]:
                    trend = (hist[-1] - hist[-2]) if len(hist) > 2 else 0.0
                    pred = hist[-1] + float(np.clip(trend, -0.004 * hist[-1], 0.004 * hist[-1]))
                    col = dbm[:, k]
                    win = np.where((fb > pred * 0.985) & (fb < pred * 1.015))[0]
                    if len(win) == 0:
                        break
                    j = win[int(np.argmax(col[win]))]
                    if col[j] - np.median(col) < 12:
                        misses += 1
                        if misses > 6:
                            break
                        hist.append(hist[-1])
                        k += direction
                        continue
                    misses = 0
                    fr = float(np.interp(_parabolic(col, int(j)), idx_axis, fb))
                    hist.append(fr)
                    pts[float(tt[k])] = fr
                    k += direction
            if len(pts) < 8:
                continue
            ts_ = np.array(sorted(pts))
            fs_ = np.array([pts[v] for v in ts_])
            if np.max(np.abs(np.diff(np.log(fs_)))) > 0.03:     # a jump to another tone, not a Doppler glide
                continue
            q = max(2, len(fs_) // 5)
            drop = float(np.median(fs_[:q]) / np.median(fs_[-q:]) - 1.0)
            span = float(ts_[-1] - ts_[0])
            mono = float(np.mean(np.diff(np.log(fs_)) <= 0.002)) if len(fs_) > 2 else 0.0
            density = len(fs_) / max(1.0, span / (tt[1] - tt[0]))
            if mono < 0.85 or density < 0.6:
                continue
            score = max(drop, 0.0) * span * mono
            if score > best_score:
                best_score = score
                track_t, track_f, doppler_drop = list(ts_), list(fs_), drop
        if best_score <= 0:
            track_t, track_f = [], []

    conf_loud = clip01((prom - 5) / 10) * clip01((width - 4) / 8)
    span = (track_t[-1] - track_t[0]) if len(track_t) > 1 else 0.0
    conf_dopp = clip01(doppler_drop / 0.06) * clip01(span / 12)
    # A loudness swell alone could be bells, a lorry or wind; the falling engine tone is the signature.
    conf = max(conf_loud * (1.0 if conf_dopp > 0.2 else 0.3), conf_dopp)
    if edge:
        conf *= 0.5
    return {
        "confidence": round(conf, 3),
        "peak_time_s": tp,
        "prominence_db": round(prom, 1),
        "width_s": round(width, 1),
        "pitch_times_s": [round(v, 3) for v in track_t],
        "pitch_hz": [round(v, 2) for v in track_f],
        "doppler_drop": round(doppler_drop, 4),
        "explanation": (f"engine swell peaking at {tp:.1f}s, {prom:.0f} dB above background, "
                        f"{width:.0f}s wide; pitch fell {doppler_drop * 100:.1f}%"),
    }


# ---------------------------------------------------------------- close vehicle passes
def detect_vehicle_passes(x: np.ndarray, sr: int) -> dict:
    """Short (1.5-8 s) low-frequency loudness peaks: a bus, lorry or car going past nearby."""
    t, env = band_env_db(x, sr, 40, 800, 0.1)
    if len(env) < 30:
        return {"confidence": 0.0, "events": [], "explanation": "clip too short"}
    sm = uniform_filter1d(env, 5)
    peaks, props = find_peaks(sm, prominence=8, width=(15, 80))
    t_hi, env_hi = band_env_db(x, sr, 1000, 6000, 0.1)
    events = []
    for i, pk in enumerate(peaks):
        lowshare = float(sm[pk] - env_hi[min(pk, len(env_hi) - 1)])
        heavy = clip01((lowshare - 3) / 10)
        events.append({"time_s": float(t[pk]), "prominence_db": float(props["prominences"][i]),
                       "heavy": round(heavy, 2)})
    conf = clip01(len(events) / 2) * (max([e["heavy"] for e in events]) if events else 0) ** 0.5
    times = ", ".join("%.0fs" % e["time_s"] for e in events)
    expl = "%d close vehicle pass(es)" % len(events) + (" at " + times if events else "")
    return {"confidence": round(conf, 3), "events": events, "explanation": expl}


# ---------------------------------------------------------------- pedestrian crossing beeps
def detect_crossing_beeps(x: np.ndarray, sr: int) -> dict:
    """A narrow tone in 1.5-4 kHz switching on and off several times a second."""
    f, t, p = spec(x, sr, 1024, 256)
    band = (f >= 1500) & (f <= 4000)
    if band.sum() < 5 or p.shape[1] < 64:
        return {"confidence": 0.0, "explanation": "clip too short"}
    pb = p[band]
    p90 = np.percentile(pb, 90, axis=1)
    k = int(np.argmax(p90))
    tonal_db = float(10 * np.log10((p90[k] + EPS) / (np.median(p90) + EPS)))
    lo, hi = max(0, k - 1), min(len(p90), k + 2)
    env = 10 * np.log10(pb[lo:hi].sum(axis=0) + EPS)
    frame_rate = sr / 256
    win = int(2 * frame_rate)
    beeping_windows = 0
    best_rate = 0.0
    for s in range(0, len(env) - win, win // 2):
        seg = env[s:s + win]
        depth = np.percentile(seg, 90) - np.percentile(seg, 10)
        lin = 10 ** (seg / 10)
        lin = lin - lin.mean()
        spec_m = np.abs(np.fft.rfft(lin * np.hanning(len(lin)))) ** 2
        fm = np.fft.rfftfreq(len(lin), 1 / frame_rate)
        sel = (fm >= 2.5) & (fm <= 15)
        tot = spec_m[(fm >= 0.5) & (fm <= 25)].sum() + EPS
        if sel.any():
            j = np.argmax(spec_m * sel)
            ratio = spec_m[j] / tot
            if depth > 10 and ratio > 0.25:
                beeping_windows += 1
                best_rate = float(fm[j])
    dur = beeping_windows * 1.0
    conf = clip01((tonal_db - 8) / 10) * clip01(dur / 4)
    return {"confidence": round(conf, 3), "tone_hz": round(float(f[band][k]), 0), "beep_rate_hz": round(best_rate, 1),
            "duration_s": dur,
            "explanation": f"pulsed {f[band][k]:.0f} Hz tone at {best_rate:.1f} beeps/s for ~{dur:.0f}s" if conf > 0.05
            else "no crossing beeps"}


# ---------------------------------------------------------------- bells
def detect_bells(x: np.ndarray, sr: int) -> dict:
    """Sharp onsets followed by tonal partials that ring for over a second."""
    f, t, p = spec(x, sr, 2048, 512)
    band = (f >= 250) & (f <= 3000)
    pb = p[band]
    if pb.shape[1] < 40:
        return {"confidence": 0.0, "strikes": 0, "explanation": "clip too short"}
    db = 10 * np.log10(pb + EPS)
    flux = np.percentile(np.maximum(np.diff(db, axis=1), 0), 90, axis=0)
    fr = sr / 512
    peaks, _ = find_peaks(flux, prominence=max(6.0, float(np.percentile(flux, 90))), distance=int(0.8 * fr))
    strikes = []
    for pk in peaks:
        k = pk + 1
        if k + int(1.2 * fr) >= db.shape[1]:
            continue
        col = db[:, k + 2]
        j = int(np.argmax(col))
        tonal = col[j] - np.median(col)
        later = db[j, k + int(1.0 * fr)]
        drop = col[j] - later
        if tonal > 18 and drop < 18:
            strikes.append(float(t[k]))
    n = len(strikes)
    conf = clip01((n - 1) / 3)
    return {"confidence": round(conf, 3), "strikes": n, "strike_times_s": strikes,
            "explanation": f"{n} ringing bell strike(s)" if n else "no bells"}


# ---------------------------------------------------------------- water
def detect_water(x: np.ndarray, sr: int) -> dict:
    """Steady, noise-like hiss in 1-6 kHz (rivers, weirs, fountains)."""
    f, t, p = spec(x, sr, 1024, 512)
    band = (f >= 1000) & (f <= 6000)
    pb = p[band] + EPS
    flat = np.exp(np.mean(np.log(pb), axis=0)) / np.mean(pb, axis=0)
    lvl = 10 * np.log10(pb.sum(axis=0))
    stability = float(np.std(uniform_filter1d(lvl, 16)))
    flatness = float(np.median(flat))
    level = float(np.median(lvl)) - 10 * np.log10(1024 ** 2 / 4)  # rough dBFS-ish offset
    t_l, low = band_env_db(x, sr, 100, 600, 0.5)
    t_h, high = band_env_db(x, sr, 1000, 6000, 0.5)
    tilt = float(np.median(high) - np.median(low))
    conf = clip01((flatness - 0.25) / 0.3) * clip01((4.0 - stability) / 2.5) * clip01((tilt + 12) / 12)
    return {"confidence": round(conf, 3), "flatness": round(flatness, 3), "stability_db": round(stability, 2),
            "tilt_db": round(tilt, 1),
            "explanation": "steady broadband hiss like running water" if conf > 0.3 else "no clear water sound"}


# ---------------------------------------------------------------- birds
def detect_birds(x: np.ndarray, sr: int) -> dict:
    """Short tonal chirps in 2-8 kHz."""
    f, t, p = spec(x, sr, 512, 128)
    band = (f >= 2800) & (f <= 7900)
    db = 10 * np.log10(p[band] + EPS)
    fband = f[band]
    nov = db - np.median(db, axis=1, keepdims=True)      # how far each bin rises above its own background
    ratio = nov.max(axis=0)
    peak_f = fband[np.argmax(nov, axis=0)]
    active = ratio > 18
    runs, cur, start = 0, 0, 0
    fr = sr / 128
    for i, a in enumerate(active):
        if a:
            if cur == 0:
                start = i
            cur += 1
        else:
            if int(0.02 * fr) <= cur <= int(0.4 * fr):
                sweep = float(peak_f[start:i].max() - peak_f[start:i].min())
                if sweep >= 250:          # birds glide in pitch; beeps and alarms do not
                    runs += 1
            cur = 0
    dur_min = len(x) / sr / 60
    rate = runs / max(dur_min, 1e-3)
    conf = clip01((rate - 4) / 20)
    return {"confidence": round(conf, 3), "chirps_per_min": round(rate, 1),
            "explanation": f"{rate:.0f} bird-like chirps/min" if conf > 0.05 else "few or no birds"}


# ---------------------------------------------------------------- speech / crowd
def detect_speech(x: np.ndarray, sr: int) -> dict:
    """Syllable-rate (2-8 Hz) modulation in the voice band: people talking nearby."""
    t, env = band_env_db(x, sr, 300, 3400, 0.01)
    if len(env) < 300:
        return {"confidence": 0.0, "explanation": "clip too short"}
    lin = 10 ** (env / 20)
    lin = lin - lin.mean()
    sp = np.abs(np.fft.rfft(lin * np.hanning(len(lin)))) ** 2
    fm = np.fft.rfftfreq(len(lin), 0.01)
    syl = sp[(fm >= 2.5) & (fm <= 6.5)].sum()
    tot = sp[(fm >= 0.3) & (fm <= 30)].sum() + EPS
    ratio = float(syl / tot)
    conf = clip01((ratio - 0.25) / 0.25)
    return {"confidence": round(conf, 3), "syllabic_ratio": round(ratio, 3),
            "explanation": "voices / crowd" if conf > 0.3 else "little speech"}


def transcribe_optional(x: np.ndarray, sr: int) -> dict:
    """Use faster-whisper if installed; otherwise return nothing."""
    try:
        from faster_whisper import WhisperModel  # type: ignore
    except Exception:
        return {"available": False, "text": ""}
    try:
        global _WHISPER
        if "_WHISPER" not in globals():
            _WHISPER = WhisperModel("base", device="cpu", compute_type="int8")
        segs, info = _WHISPER.transcribe(x.astype(np.float32), language=None, vad_filter=True)
        text = " ".join(s.text for s in segs).strip()
        return {"available": True, "text": text, "language": getattr(info, "language", None)}
    except Exception as e:
        log.warning("whisper failed: %s", e)
        return {"available": False, "text": ""}


# ---------------------------------------------------------------- traffic level
def detect_traffic_level(x: np.ndarray, sr: int) -> dict:
    """Median low/mid-frequency level, mapped to a 0..1 'busy road' index.
    Phone mics are uncalibrated, so this is deliberately treated as a weak cue."""
    t, env = band_env_db(x, sr, 50, 1000, 0.5)
    med = float(np.median(env)) if len(env) else -90.0
    idx = clip01((med + 62) / 32)
    return {"confidence": 0.5 if len(env) else 0.0, "level_dbfs": round(med, 1), "traffic_index": round(idx, 2),
            "explanation": f"background road noise index {idx:.2f} ({med:.0f} dBFS)"}


# ---------------------------------------------------------------- rail
def detect_rail(x: np.ndarray, sr: int, aircraft: dict | None = None) -> dict:
    """A long (>10 s) low-frequency rumble without a clear engine tone."""
    t, env = band_env_db(x, sr, 30, 300, 0.25)
    if len(env) < 40:
        return {"confidence": 0.0, "explanation": "clip too short"}
    sm = uniform_filter1d(env, 8)
    base = np.percentile(sm, 15)
    ip = int(np.argmax(sm))
    above = sm >= sm[ip] - 6
    width = float(above.sum() * 0.25)
    prom = float(sm[ip] - base)
    passes = (sm[: max(1, len(sm) // 8)].mean() < sm[ip] - 8) and (sm[-max(1, len(sm) // 8):].mean() < sm[ip] - 8)
    conf = clip01((prom - 10) / 10) * clip01((width - 10) / 10) * (1.0 if passes else 0.2)
    if aircraft and aircraft.get("confidence", 0) > 0.4 and aircraft.get("doppler_drop", 0) > 0.004:
        conf *= 0.3
    return {"confidence": round(conf, 3), "width_s": width,
            "explanation": "long low rumble (train?)" if conf > 0.2 else "no train-like rumble"}


# ---------------------------------------------------------------- reverberation
def detect_reverb(x: np.ndarray, sr: int) -> dict:
    """Estimate how long sharp sounds ring (RT60) from the decay after transients."""
    t, env = band_env_db(x, sr, 300, 4000, 0.01)
    if len(env) < 200:
        return {"confidence": 0.0, "explanation": "clip too short"}
    floor = np.percentile(env, 20)
    rise = np.diff(env, prepend=env[0])
    peaks, _ = find_peaks(rise, height=8, distance=50)
    rts = []
    for pk in peaks:
        seg = env[pk: pk + 80]
        top = seg.max()
        if top - floor < 15:
            continue
        i0 = int(np.argmax(seg))
        tail = seg[i0:]
        stop = np.where(tail < max(top - 25, floor + 3))[0]
        end = int(stop[0]) if len(stop) else len(tail)
        if end < 5:
            rts.append(0.15)
            continue
        slope = np.polyfit(np.arange(end) * 0.01, tail[:end], 1)[0]
        if slope < -1:
            rts.append(float(min(3.0, 60.0 / -slope)))
    if not rts:
        return {"confidence": 0.0, "rt60_s": None, "explanation": "no clean transients to measure echo"}
    rt = float(np.median(rts))
    conf = clip01(len(rts) / 4) * 0.8
    return {"confidence": round(conf, 3), "rt60_s": round(rt, 2), "transients": len(rts),
            "explanation": f"sounds ring for ~{rt:.2f}s ({'enclosed street' if rt > 0.6 else 'open space'})"}


# ---------------------------------------------------------------- mains hum + grid frequency
def detect_hum(x: np.ndarray, sr: int) -> dict:
    """50/100 Hz mains hum and its exact frequency over time (electrical network frequency)."""
    n = len(x)
    if n < sr * 4:
        return {"confidence": 0.0, "explanation": "clip too short"}
    win = np.hanning(sr)
    frames = [x[i:i + sr] * win for i in range(0, n - sr, sr // 2)]
    spec_avg = np.mean([np.abs(np.fft.rfft(fr)) ** 2 for fr in frames], axis=0)
    fq = np.fft.rfftfreq(sr, 1 / sr)

    def prom(f0):
        k = int(round(f0))
        nb = np.r_[spec_avg[k - 8:k - 2], spec_avg[k + 3:k + 9]]
        return float(10 * np.log10((spec_avg[k - 1:k + 2].max() + EPS) / (np.median(nb) + EPS)))

    p50, p100 = prom(50), prom(100)
    strength = max(p50, p100)
    conf = clip01((strength - 6) / 12)
    enf = []
    if conf > 0.2:
        harm = 100 if p100 >= p50 else 50
        sos = butter(4, [harm - 3, harm + 3], btype="band", fs=sr, output="sos")
        y = sosfiltfilt(sos, x)
        ph = np.unwrap(np.angle(hilbert(y)))
        inst = np.diff(ph) * sr / (2 * np.pi)
        for i in range(0, len(inst) - sr, sr):
            enf.append(round(float(np.median(inst[i:i + sr])) * 50.0 / harm, 4))
    return {"confidence": round(conf, 3), "hum50_db": round(p50, 1), "hum100_db": round(p100, 1),
            "enf_hz": enf, "enf_mean_hz": round(float(np.mean(enf)), 4) if enf else None,
            "transformer_like": bool(p100 > p50 + 3 and p100 > 10),
            "explanation": (f"mains hum present ({'100 Hz transformer buzz' if p100 > p50 + 3 else '50 Hz'}), "
                            f"grid frequency ≈ {np.mean(enf):.3f} Hz" if enf else "no mains hum")}


# ---------------------------------------------------------------- weather
def detect_weather(x: np.ndarray, sr: int) -> dict:
    """Wind (gusty sub-100 Hz rumble) and rain (many short broadband ticks)."""
    t, low = band_env_db(x, sr, 20, 100, 0.1)
    gust = float(np.std(low)) if len(low) else 0.0
    lvl = float(np.median(low)) if len(low) else -90
    wind = clip01((gust - 3) / 6) * clip01((lvl + 50) / 20)
    sos = butter(4, [2000, 7000], btype="band", fs=sr, output="sos")
    y = sosfiltfilt(sos, x)
    fr = y[: len(y) // 160 * 160].reshape(-1, 160)
    e = 10 * np.log10((fr ** 2).mean(axis=1) + EPS)
    pk, _ = find_peaks(e, prominence=10, width=(None, 2.5))
    rate = len(pk) / max(1.0, len(x) / sr)          # isolated 10-20 ms ticks per second
    rain = clip01((rate - 3) / 10)
    return {"confidence": round(max(wind, rain), 3), "wind": round(wind, 2), "rain": round(rain, 2),
            "explanation": ", ".join(s for s in [("windy" if wind > 0.4 else ""), ("rain" if rain > 0.4 else "")] if s)
            or "calm, dry"}


def run_all(x: np.ndarray, sr: int, with_speech_model: bool = True) -> dict:
    out = {}
    out["aircraft"] = detect_aircraft(x, sr)
    out["vehicles"] = detect_vehicle_passes(x, sr)
    out["crossing"] = detect_crossing_beeps(x, sr)
    out["bells"] = detect_bells(x, sr)
    out["water"] = detect_water(x, sr)
    out["birds"] = detect_birds(x, sr)
    out["speech"] = detect_speech(x, sr)
    out["traffic"] = detect_traffic_level(x, sr)
    out["rail"] = detect_rail(x, sr, out["aircraft"])
    out["reverb"] = detect_reverb(x, sr)
    out["hum"] = detect_hum(x, sr)
    out["weather"] = detect_weather(x, sr)
    # Disambiguate overlapping signatures.
    cx = out["crossing"]["confidence"]
    out["speech"]["confidence"] = round(out["speech"]["confidence"] * (1 - 0.8 * cx), 3)
    out["birds"]["confidence"] = round(out["birds"]["confidence"] * (1 - 0.8 * cx), 3)
    out["water"]["confidence"] = round(out["water"]["confidence"] * (1 - 0.6 * out["speech"]["confidence"]), 3)
    if out["bells"]["confidence"] > 0.3 and out["aircraft"].get("doppler_drop", 0) < 0.02:
        out["aircraft"]["confidence"] = round(out["aircraft"]["confidence"] * 0.3, 3)
    if with_speech_model and out["speech"]["confidence"] > 0.2:
        out["transcript"] = transcribe_optional(x, sr)
    return out
