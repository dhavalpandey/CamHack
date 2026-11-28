"""Audio decoding robustness and detector stability on awkward input."""
import io
import shutil
import struct
import subprocess

import numpy as np
import pytest
from scipy.io import wavfile

from app.audio import detectors
from app.audio.io import AudioDecodeError, load_audio_bytes

SR = 16000


def tone(sr=44100, secs=6.0, ch=1):
    t = np.arange(int(sr * secs)) / sr
    x = 0.3 * np.sin(2 * np.pi * 440 * t)
    return np.column_stack([x] * ch) if ch > 1 else x


def wav_bytes(x, sr, dtype):
    b = io.BytesIO()
    if dtype == "int16":
        wavfile.write(b, sr, (x * 32767).astype(np.int16))
    elif dtype == "int32":
        wavfile.write(b, sr, (x * 2147483647).astype(np.int32))
    elif dtype == "float32":
        wavfile.write(b, sr, x.astype(np.float32))
    elif dtype == "uint8":
        wavfile.write(b, sr, ((x + 1) * 127.5).astype(np.uint8))
    return b.getvalue()


def wav24(x, sr):
    v = np.clip(x * 8388607, -8388608, 8388607).astype(np.int32)
    b = np.stack([(v & 0xFF), (v >> 8) & 0xFF, (v >> 16) & 0xFF], axis=1).astype(np.uint8).tobytes()
    fmt = struct.pack("<HHIIHH", 1, 1, sr, sr * 3, 3, 24)
    body = b"WAVE" + b"fmt " + struct.pack("<I", len(fmt)) + fmt + b"data" + struct.pack("<I", len(b)) + b
    return b"RIFF" + struct.pack("<I", len(body)) + body


def extensible_float(x, sr):
    d = x.astype("<f4").tobytes()
    fmt = struct.pack("<HHIIHH", 0xFFFE, 1, sr, sr * 4, 4, 32) + struct.pack("<HHI", 22, 32, 4) + \
        struct.pack("<H", 3) + b"\x00\x00\x00\x00\x10\x00\x80\x00\x00\xaa\x00\x38\x9b\x71"
    junk = b"FLLR" + struct.pack("<I", 9) + b"\x00" * 9 + b"\x00"      # odd-size chunk + pad byte (Apple)
    body = b"WAVE" + b"fmt " + struct.pack("<I", len(fmt)) + fmt + junk + b"data" + struct.pack("<I", len(d)) + d
    return b"RIFF" + struct.pack("<I", len(body)) + body


def check(x, sr, secs=6.0):
    assert sr == SR
    assert abs(len(x) / sr - secs) < 0.05
    rms = float(np.sqrt(np.mean(x ** 2)))
    assert 0.15 < rms < 0.25, rms            # 0.3 amplitude sine has RMS 0.21


@pytest.mark.parametrize("dtype", ["int16", "int32", "float32", "uint8"])
@pytest.mark.parametrize("sr", [8000, 22050, 44100, 48000])
def test_plain_wavs(dtype, sr):
    x, s, info = load_audio_bytes(wav_bytes(tone(sr), sr, dtype))
    check(x, s)


def test_stereo_wav():
    x, s, _ = load_audio_bytes(wav_bytes(tone(48000, ch=2), 48000, "int16"))
    check(x, s)


def test_24bit_wav():
    x, s, _ = load_audio_bytes(wav24(tone(48000), 48000))
    check(x, s)


def test_extensible_float_with_apple_chunk():
    x, s, _ = load_audio_bytes(extensible_float(tone(48000), 48000))
    check(x, s)


def test_list_chunk_and_wrong_sizes():
    raw = bytearray(wav_bytes(tone(44100), 44100, "int16"))
    raw += b"LIST" + struct.pack("<I", 4) + b"INFO"
    raw[4:8] = b"\xff\xff\xff\xff"               # streaming writers leave sizes unset
    x, s, _ = load_audio_bytes(bytes(raw))
    check(x, s)


def test_truncated_data_chunk():
    raw = wav_bytes(tone(44100), 44100, "int16")
    x, s, _ = load_audio_bytes(raw[: len(raw) // 2])
    assert 2.5 < len(x) / s < 3.5


def test_garbage_rejected_cleanly():
    with pytest.raises((AudioDecodeError, ValueError)):
        load_audio_bytes(b"hello this is not audio" * 100)


def test_silence_and_clipping_flagged():
    _, _, info = load_audio_bytes(wav_bytes(np.zeros(44100 * 6), 44100, "int16"))
    assert "silent" in info.get("warning", "")
    _, _, info = load_audio_bytes(wav_bytes(np.clip(tone(44100) * 10, -1, 1), 44100, "float32"))
    assert "clipping" in info.get("warning", "")


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg not installed")
@pytest.mark.parametrize("ext,args", [("m4a", ["-c:a", "aac"]), ("mp3", ["-c:a", "libmp3lame"]), ("ogg", ["-c:a", "libvorbis"])])
def test_compressed_formats_via_ffmpeg(tmp_path, ext, args):
    src = tmp_path / "in.wav"
    src.write_bytes(wav_bytes(tone(44100), 44100, "int16"))
    out = tmp_path / f"out.{ext}"
    r = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(src), *args, str(out)], capture_output=True)
    if r.returncode != 0:
        pytest.skip(f"ffmpeg cannot encode {ext} here")
    x, s, info = load_audio_bytes(out.read_bytes())
    assert info["decoder"] == "ffmpeg"
    check(x, s, secs=len(x) / s)              # encoders pad a little


@pytest.mark.parametrize("kind", ["silence", "white", "clipped", "dc", "short", "long", "hum"])
def test_detectors_never_crash_or_nan(kind):
    rng = np.random.default_rng(0)
    n = SR * 30
    if kind == "silence":
        x = np.zeros(n)
    elif kind == "white":
        x = 0.1 * rng.standard_normal(n)
    elif kind == "clipped":
        x = np.clip(3 * rng.standard_normal(n), -1, 1)
    elif kind == "dc":
        x = 0.4 + 0.01 * rng.standard_normal(n)
    elif kind == "short":
        x = 0.05 * rng.standard_normal(SR * 5)
    elif kind == "long":
        x = 0.05 * rng.standard_normal(SR * 180)
    else:
        t = np.arange(n) / SR
        x = 0.05 * np.sin(2 * np.pi * 100 * t) + 0.01 * rng.standard_normal(n)
    out = detectors.run_all(x.astype(np.float32), SR, with_speech_model=False)
    for name, d in out.items():
        c = d.get("confidence")
        assert c is not None and np.isfinite(c) and 0 <= c <= 1, (name, c)
    if kind in ("silence", "white", "dc"):
        assert out["aircraft"]["confidence"] < 0.3
        assert out["crossing"]["confidence"] < 0.3
    if kind == "hum":
        assert out["hum"]["confidence"] > 0.5
