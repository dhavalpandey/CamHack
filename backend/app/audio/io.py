"""Load and normalise audio clips.

Decoding order:
1. A tolerant built-in RIFF/WAVE parser: PCM 8/16/24/32-bit, float 32/64, WAVE_FORMAT_EXTENSIBLE,
   any extra chunks (LIST, JUNK, bext, FLLR...), odd-length padding and streaming/truncated sizes.
2. ffmpeg, if installed, for everything else (m4a/AAC, mp3, ogg, flac, aiff, webm...).
The browser also converts uploads to 16 kHz WAV before sending, so (2) is rarely needed.
"""
from __future__ import annotations

import io
import shutil
import struct
import subprocess
from math import gcd

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

from ..config import ANALYSIS_SR

MAX_SECONDS = 180.0      # longer uploads are trimmed (analysis cost grows with length)


class AudioDecodeError(ValueError):
    pass


def _parse_wav(data: bytes) -> tuple[np.ndarray, int]:
    if len(data) < 12 or data[:4] not in (b"RIFF", b"RF64") or data[8:12] != b"WAVE":
        raise AudioDecodeError("not a WAV file")
    pos = 12
    fmt = None
    pcm = None
    while pos + 8 <= len(data):
        cid = data[pos:pos + 4]
        size = struct.unpack("<I", data[pos + 4:pos + 8])[0]
        body_start = pos + 8
        if cid == b"data":
            end = len(data) if size in (0, 0xFFFFFFFF) or body_start + size > len(data) else body_start + size
            pcm = data[body_start:end]
            if fmt is not None:
                break
        elif cid == b"fmt ":
            fmt = data[body_start:body_start + size]
        pos = body_start + size + (size & 1)
        if size == 0xFFFFFFFF:
            break
    if fmt is None or pcm is None:
        raise AudioDecodeError("WAV file has no fmt/data chunk")
    tag, channels, sr, _, block_align, bits = struct.unpack("<HHIIHH", fmt[:16])
    if tag == 0xFFFE and len(fmt) >= 26:          # WAVE_FORMAT_EXTENSIBLE: real format in the sub-format GUID
        tag = struct.unpack("<H", fmt[24:26])[0]
    channels = max(1, channels)
    width = max(1, bits // 8)
    n = len(pcm) // (width * channels)
    pcm = pcm[: n * width * channels]
    if tag == 3:                                    # IEEE float
        dt = "<f4" if width == 4 else "<f8"
        x = np.frombuffer(pcm, dtype=dt).astype(np.float32)
    elif tag == 1:                                  # PCM
        if width == 1:
            x = (np.frombuffer(pcm, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
        elif width == 2:
            x = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
        elif width == 3:
            b = np.frombuffer(pcm, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
            v = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
            v = np.where(v & 0x800000, v - 0x1000000, v)
            x = v.astype(np.float32) / 8388608.0
        elif width == 4:
            x = np.frombuffer(pcm, dtype="<i4").astype(np.float32) / 2147483648.0
        else:
            raise AudioDecodeError(f"unsupported PCM width {bits} bits")
    else:
        raise AudioDecodeError(f"unsupported WAV encoding (format tag {tag})")
    if channels > 1:
        x = x.reshape(-1, channels).mean(axis=1)
    return x, int(sr)


def _ffmpeg(data: bytes, target_sr: int) -> np.ndarray:
    exe = shutil.which("ffmpeg")
    if not exe:
        raise AudioDecodeError("this audio format needs ffmpeg (brew install ffmpeg), or upload WAV/use the in-app recorder")
    # Decode from a temporary file, not a pipe: MP4/M4A files (e.g. iPhone Voice Memos) often keep their
    # index ('moov' atom) at the end, which ffmpeg can only reach by seeking.
    import os
    import tempfile
    fd, path = tempfile.mkstemp(suffix=".audio")
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
        p = subprocess.run([exe, "-hide_banner", "-loglevel", "error", "-i", path, "-ac", "1", "-ar", str(target_sr),
                            "-f", "f32le", "pipe:1"], capture_output=True, timeout=120)
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass
    if p.returncode != 0 or not p.stdout:
        raise AudioDecodeError(f"ffmpeg could not decode the file: {p.stderr.decode(errors='ignore')[:200]}")
    return np.frombuffer(p.stdout, dtype="<f4").astype(np.float32)


def load_audio_bytes(data: bytes, target_sr: int = ANALYSIS_SR) -> tuple[np.ndarray, int, dict]:
    """Decode any supported audio to mono float32 at target_sr. Returns (x, sr, info)."""
    if not data:
        raise AudioDecodeError("empty file")
    info = {"decoder": "wav"}
    try:
        x, sr = _parse_wav(data)
        x = normalise(x, sr, target_sr)
    except AudioDecodeError as e:
        if data[:4] in (b"RIFF", b"RF64"):
            # A WAV our parser rejects: give scipy one chance before ffmpeg.
            try:
                sr, raw = wavfile.read(io.BytesIO(data))
                x = normalise(raw, sr, target_sr)
                info["decoder"] = "scipy"
            except Exception:
                x = _ffmpeg(data, target_sr)
                info["decoder"] = "ffmpeg"
        else:
            x = _ffmpeg(data, target_sr)
            info["decoder"] = "ffmpeg"
            info["note"] = str(e)
    x = np.nan_to_num(x).astype(np.float32)
    x = x - float(np.mean(x)) if len(x) else x            # remove DC offset
    info["duration_s"] = round(len(x) / target_sr, 2)
    if len(x) > MAX_SECONDS * target_sr:
        x = x[: int(MAX_SECONDS * target_sr)]
        info["trimmed_to_s"] = MAX_SECONDS
    peak = float(np.max(np.abs(x))) if len(x) else 0.0
    info["peak"] = round(peak, 4)
    if peak < 1e-5:
        info["warning"] = "the recording is silent (microphone blocked or muted?)"
    elif peak > 0.999:
        info["warning"] = "the recording is clipping (very loud); some cues may be distorted"
    return x, target_sr, info


def load_wav_bytes(data: bytes, target_sr: int = ANALYSIS_SR) -> tuple[np.ndarray, int]:
    x, sr, _ = load_audio_bytes(data, target_sr)
    return x, sr


def normalise(x: np.ndarray, sr: int, target_sr: int = ANALYSIS_SR) -> np.ndarray:
    x = np.asarray(x)
    if x.dtype == np.int16:
        x = x.astype(np.float32) / 32768.0
    elif x.dtype == np.int32:
        x = x.astype(np.float32) / 2147483648.0
    elif x.dtype == np.uint8:
        x = (x.astype(np.float32) - 128.0) / 128.0
    else:
        x = x.astype(np.float32)
    if x.ndim == 2:
        x = x.mean(axis=1)
    if sr != target_sr:
        g = gcd(int(sr), int(target_sr))
        x = resample_poly(x, target_sr // g, int(sr) // g).astype(np.float32)
    return np.nan_to_num(x)


def to_wav_bytes(x: np.ndarray, sr: int) -> bytes:
    buf = io.BytesIO()
    pcm = np.clip(x, -1, 1)
    wavfile.write(buf, sr, (pcm * 32767).astype(np.int16))
    return buf.getvalue()
