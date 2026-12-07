#!/usr/bin/env python3
"""Test suite for wav2mp3.  Generates real WAV files, converts them, then decodes
the MP3 output back to PCM and checks the audio survived.

    python tests/test_wav2mp3.py
"""

from __future__ import annotations

import math
import shutil
import struct
import sys
import tempfile
import traceback
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import wav2mp3  # noqa: E402
from wav2mp3 import Wav2Mp3Error  # noqa: E402

try:
    from mutagen.mp3 import MP3
except ImportError:  # pragma: no cover
    MP3 = None

FAILURES: list[str] = []


def check(cond: bool, label: str, detail: str = "") -> bool:
    if cond:
        print(f"  pass  {label}")
    else:
        print(f"  FAIL  {label} {detail}")
        FAILURES.append(f"{label} {detail}".strip())
    return cond


# --------------------------------------------------------------------------- #
# WAV writers for every format we claim to support
# --------------------------------------------------------------------------- #

def write_pcm_wav(path: Path, data: np.ndarray, rate: int, channels: int, bits: int) -> None:
    """data is float32 in [-1, 1], shape (frames, channels)."""
    frames, ch = data.shape
    if bits == 8:
        raw = np.clip(np.rint(data * 127.0) + 128.0, 0, 255).astype(np.uint8).tobytes()
    elif bits == 16:
        raw = np.clip(np.rint(data * 32767.0), -32768, 32767).astype("<i2").tobytes()
    elif bits == 24:
        ints = np.clip(np.rint(data * 8388607.0), -8388608, 8388607).astype("<i4")
        b = ints.view(np.uint8).reshape(-1, 4)[:, :3]
        raw = b.tobytes()
    elif bits == 32:
        raw = np.clip(np.rint(data * 2147483647.0), -2**31, 2**31 - 1).astype("<i4").tobytes()
    else:
        raise ValueError(bits)
    block = channels * bits // 8
    with open(path, "wb") as fh:
        fh.write(b"RIFF" + struct.pack("<I", 36 + len(raw)) + b"WAVE")
        fh.write(b"fmt " + struct.pack("<IHHIIHH", 16, 1, channels, rate, rate * block, block, bits))
        fh.write(b"data" + struct.pack("<I", len(raw)))
        fh.write(raw)


def write_float_wav(path: Path, data: np.ndarray, rate: int, channels: int) -> None:
    raw = np.ascontiguousarray(data, dtype="<f4").tobytes()
    block = channels * 4
    with open(path, "wb") as fh:
        fh.write(b"RIFF" + struct.pack("<I", 36 + len(raw)) + b"WAVE")
        fh.write(b"fmt " + struct.pack("<IHHIIHH", 16, 3, channels, rate, rate * block, block, 32))
        fh.write(b"data" + struct.pack("<I", len(raw)))
        fh.write(raw)


def write_extensible_wav(path: Path, data: np.ndarray, rate: int, channels: int, bits: int) -> None:
    """24-bit WAVE_FORMAT_EXTENSIBLE, the format most DAWs actually write."""
    frames, ch = data.shape
    ints = np.clip(np.rint(data * 8388607.0), -8388608, 8388607).astype("<i4")
    raw = ints.view(np.uint8).reshape(-1, 4)[:, :3].tobytes()
    block = channels * 3
    fmt = struct.pack("<HHIIHH", 0xFFFE, ch, rate, rate * block, block, bits)
    fmt += struct.pack("<HHI", 22, bits, 0x3)          # cbSize, validBits, channel mask
    fmt += struct.pack("<H", 0x0001)                   # PCM subformat GUID
    fmt += b"\x00\x00\x00\x00\x10\x00\x80\x00\x00\xaa\x00\x38\x9b\x71"
    with open(path, "wb") as fh:
        fh.write(b"RIFF" + struct.pack("<I", 36 + len(fmt) + len(raw)) + b"WAVE")
        fh.write(b"fmt " + struct.pack("<I", len(fmt)) + fmt)
        fh.write(b"data" + struct.pack("<I", len(raw)))
        fh.write(raw)


def test_tone(seconds: float, rate: int, channels: int = 2, freqs=(440.0, 660.0)) -> np.ndarray:
    n = int(seconds * rate)
    t = np.arange(n) / rate
    out = np.zeros((n, channels), dtype=np.float32)
    for ch in range(channels):
        for f in freqs:
            out[:, ch] += np.sin(2 * math.pi * f * t + ch * 0.7)
    peak = np.max(np.abs(out)) or 1.0
    return (out / peak * 0.5).astype(np.float32)



def main() -> int:
    tmp = Path(tempfile.mkdtemp(prefix="wav2mp3-test-"))
    print(f"workdir: {tmp}\n")
    try:
        run_tests(tmp)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print()
    if FAILURES:
        print(f"{len(FAILURES)} check(s) failed:")
        for f in FAILURES:
            print(f"  - {f}")
        return 1
    print("all checks passed")
    return 0


def run_tests(tmp: Path) -> None:  # noqa: C901
    args = wav2mp3.build_parser().parse_args

    # ---------------------------------------------------------------- header
    print("1. WAV header parsing")
    src = tmp / "stereo44.wav"
    tone = test_tone(1.0, 44100)
    write_pcm_wav(src, tone, 44100, 2, 16)
    info = wav2mp3.read_wav_header(src)
    check(info.sample_rate == 44100 and info.channels == 2 and info.bit_depth == 16,
          "16-bit stereo 44.1k header", f"got {info}")
    check(abs(info.duration - 1.0) < 1e-6, "duration is 1.000s", f"got {info.duration:.4f}")

    # ------------------------------------------------------------- 192 kbps
    print("\n2. 44.1 kHz stereo 16-bit -> 192 kbps CBR")
    out = tmp / "stereo44.mp3"
    code = wav2mp3.main([str(src), "-o", str(out), "--overwrite"])
    check(code == 0, "exit code 0", f"got {code}")
    scan = wav2mp3.scan_mp3(out)
    check(scan["bitrate"] == 192000, "bitrate is exactly 192 kbps", f"got {scan['bitrate']}")
    check(scan["sample_rate"] == 44100, "sample rate preserved (44.1 kHz)", f"got {scan['sample_rate']}")
    check(scan["mode"] in ("stereo", "joint stereo"), "stereo/joint stereo", f"got {scan['mode']}")
    check(abs(scan["duration"] - 1.0) < 0.08, "duration within 80 ms", f"got {scan['duration']:.3f}")
    expected_bytes = 192_000 * 1.0 / 8
    ratio = out.stat().st_size / expected_bytes
    check(0.95 < ratio < 1.10, "file size matches 192 kbps", f"ratio {ratio:.3f}")
    if MP3:
        m = MP3(out)
        check(m.info.bitrate == 192000, "mutagen agrees: 192 kbps", f"got {m.info.bitrate}")
        check(m.info.channels == 2, "mutagen agrees: 2 channels", f"got {m.info.channels}")
        check("stereo44" in str(m.get("TIT2")), "ID3 title tag written", f"got {m.get('TIT2')}")

    # -------------------------------------------------- audible content check
    print("\n3. Decoded audio actually contains the source signal")
    try:
        import miniaudio
        decoded = miniaudio.decode_file(str(out), output_format=miniaudio.SampleFormat.FLOAT32)
        pcm = np.frombuffer(decoded.samples, dtype=np.float32)
        rate, channels = decoded.sample_rate, decoded.nchannels
        check(rate == 44100, "decoded rate 44.1 kHz", f"got {rate}")
        check(abs(len(pcm) / channels / rate - 1.0) < 0.08, "decoded length is 1 s",
              f"got {len(pcm) / channels / rate:.3f}s")
        mono = pcm.reshape(-1, channels)[:, 0]
        seg = mono[len(mono) // 2: len(mono) // 2 + 8192]
        rms = float(np.sqrt(np.mean(seg.astype(np.float64) ** 2)))
        check(rms > 0.05, "decoded RMS is audible", f"rms {rms:.4f}")
        spectrum = np.abs(np.fft.rfft(seg * np.hanning(len(seg))))
        freqs = np.fft.rfftfreq(len(seg), 1.0 / rate)
        peaks = freqs[np.argsort(spectrum)[-6:]]
        check(any(abs(p - 440) < 15 for p in peaks) and any(abs(p - 660) < 15 for p in peaks),
              "both source tones survive the encode", f"peaks {np.sort(peaks).round(1)}")
        noise_floor = np.median(spectrum)
        check(spectrum.max() / noise_floor > 200, "no obvious distortion floor",
              f"peak/median {spectrum.max() / noise_floor:.0f}")
    except ImportError:
        print("  skip  miniaudio not installed (pip install miniaudio for this check)")

    # ------------------------------------------------------- 192 kHz source
    print("\n4. 192 kHz source -> band limited resample to 48 kHz")
    hi = tmp / "hires192.wav"
    write_pcm_wav(hi, test_tone(1.0, 192000), 192000, 2, 24)
    out4 = tmp / "hires192.mp3"
    code = wav2mp3.main([str(hi), "-o", str(out4), "--overwrite"])
    check(code == 0, "exit code 0", f"got {code}")
    scan = wav2mp3.scan_mp3(out4)
    check(scan["sample_rate"] == 48000, "resampled to 48 kHz", f"got {scan['sample_rate']}")
    check(scan["bitrate"] == 192000, "still 192 kbps", f"got {scan['bitrate']}")
    check(abs(scan["duration"] - 1.0) < 0.08, "duration preserved", f"got {scan['duration']:.3f}")

    print("\n5. Resampler quality: passband flat, stopband rejected")
    window = 1 << 16

    def alias_hz(f_in: float, out_rate: float) -> float:
        """Where a tone lands after decimating to out_rate."""
        f = abs(f_in % out_rate)
        return min(f, out_rate - f)

    def passband_tone(in_rate: int, out_rate: int, fraction: float) -> float:
        """Bin-centred tone at `fraction` of the OUTPUT Nyquist (below input Nyquist too)."""
        k = int(round(fraction * (out_rate / 2) * window / out_rate))
        k = max(4, min(k, int(in_rate / 2 * window / out_rate) - 4))
        return k * out_rate / window

    def reject_tone(in_rate: int, out_rate: int, target: float) -> Optional[float]:
        """Input tone nearest `target` whose alias lands exactly on an FFT bin."""
        for m in range(0, 64):
            alias = target - m * out_rate
            if alias <= out_rate / 6:
                continue
            k = int(round(alias * window / out_rate))
            f = k * out_rate / window + m * out_rate
            if not 100 < f < in_rate / 2 - 100:
                continue
            folded = alias_hz(f, out_rate)
            if out_rate / 50 < folded < out_rate * 0.48:
                return float(f)
        return None

    def probe(in_rate: int, out_rate: int, f_in: float) -> Tuple[float, float]:
        """(level of the wanted tone, level of everything else) in dB, ref 0 dB."""
        n = in_rate * 3
        t = np.arange(n) / in_rate
        x = np.sin(2 * np.pi * f_in * t).astype(np.float32)
        y = wav2mp3.resample(x, in_rate, out_rate).astype(np.float64)
        seg = y[out_rate: out_rate + window]
        spec = np.abs(np.fft.rfft(seg * np.hanning(window)))
        centre = int(round(alias_hz(f_in, out_rate) * window / out_rate))
        wanted = spec[max(0, centre - 2): centre + 3].max()
        mask = np.ones_like(spec, dtype=bool)
        mask[max(0, centre - 6): centre + 7] = False
        rest = spec[mask].max() if mask.any() else 0.0
        ref = window / 4            # Hanning-windowed sine of amplitude 1
        return (20 * math.log10(max(wanted, 1e-15) / ref),
                20 * math.log10(max(rest, 1e-15) / ref))

    for in_rate, out_rate in ((192000, 48000), (96000, 48000), (48000, 44100), (22050, 44100)):
        # passband: a tone at 40% of the output band must come through untouched
        want_f = passband_tone(in_rate, out_rate, 0.4)
        db, _ = probe(in_rate, out_rate, want_f)
        check(db > -0.2, f"{in_rate}->{out_rate}: {want_f:.0f} Hz passband is flat",
              f"{db:+.2f} dB")
        if out_rate >= in_rate:        # upsampling keeps the entire input band
            continue
        # the middle of the usable stopband must come through heavily attenuated
        stop_target = (out_rate / 2 + in_rate / 2) / 2
        bad_f = reject_tone(in_rate, out_rate, stop_target)
        if bad_f is not None:
            _, spur = probe(in_rate, out_rate, bad_f)
            check(spur < -60,
                  f"{in_rate}->{out_rate}: {bad_f:.0f} Hz above Nyquist rejected",
                  f"{spur:+.1f} dB")
        # a tone near the input Nyquist (worst case for an alias)
        near_target = 0.94 * in_rate / 2
        if near_target > out_rate / 2 * 1.05:
            near_f = reject_tone(in_rate, out_rate, near_target)
            if near_f is not None:
                _, spur = probe(in_rate, out_rate, near_f)
                check(spur < -60,
                      f"{in_rate}->{out_rate}: {near_f:.0f} Hz near input Nyquist rejected",
                      f"{spur:+.1f} dB")
    y = wav2mp3.resample_pcm(test_tone(0.2, 192000).reshape(-1), 192000, 48000, 2)
    check(abs(len(y) - 0.2 * 48000 * 2) <= 4, "192k->48k output length", f"got {len(y)}")
    check(np.max(np.abs(y)) <= 1.0, "resampler output stays in range")

    # channels must not bleed into each other while resampling
    n = 192000 // 2
    t = np.arange(n) / 192000.0
    st = np.empty((n, 2), np.float32)
    st[:, 0] = np.sin(2 * np.pi * 1000.0 * t)
    st[:, 1] = np.sin(2 * np.pi * 9000.0 * t)
    y2 = wav2mp3.resample_pcm(st.reshape(-1), 192000, 48000, 2).reshape(-1, 2)
    left = np.abs(np.fft.rfft(y2[:, 0] * np.hanning(n // 4)))
    right = np.abs(np.fft.rfft(y2[:, 1] * np.hanning(n // 4)))
    spec = n // 4
    def bin_amp(sp, freq, out_rate=48000):
        k = int(round(freq * spec / out_rate))
        return 20 * math.log10(max(sp[k - 2:k + 3].max(), 1e-12) / (spec / 4))
    check(bin_amp(left, 1000) > -1, "crosstalk: 1 kHz survives on the left",
          f"{bin_amp(left, 1000):+.1f} dB")
    check(bin_amp(left, 9000) < -60, "crosstalk: 9 kHz stays off the left",
          f"{bin_amp(left, 9000):+.1f} dB")
    check(bin_amp(right, 9000) > -1, "crosstalk: 9 kHz survives on the right",
          f"{bin_amp(right, 9000):+.1f} dB")
    check(bin_amp(right, 1000) < -60, "crosstalk: 1 kHz stays off the right",
          f"{bin_amp(right, 1000):+.1f} dB")

    print("\n6. Resample keep policy refuses instead of guessing")
    try:
        wav2mp3.plan_rate(96000, "keep", None)
        check(False, "96 kHz with --resample keep raises")
    except Wav2Mp3Error:
        check(True, "96 kHz with --resample keep raises")
    check(wav2mp3.plan_rate(96000, "auto", None) == 48000, "auto picks 48 kHz for 96 kHz")
    check(wav2mp3.plan_rate(44100, "auto", None) == 44100, "auto leaves 44.1 kHz alone")
    check(wav2mp3.plan_rate(192000, "auto", None) == 48000, "auto picks 48 kHz for 192 kHz")
    check(wav2mp3.plan_rate(22050, "auto", None) == 22050, "auto leaves 22.05 kHz alone")

    # ------------------------------------------------------------- bit depths
    print("\n7. Every supported WAV flavour -> 192 kbps")
    cases = [
        ("8bit mono 22.05k", dict(rate=22050, ch=1, bits=8, kind="pcm")),
        ("16bit mono 48k", dict(rate=48000, ch=1, bits=16, kind="pcm")),
        ("24bit stereo 48k", dict(rate=48000, ch=2, bits=24, kind="pcm")),
        ("32bit stereo 44.1k", dict(rate=44100, ch=2, bits=32, kind="pcm")),
        ("32bit float stereo 96k", dict(rate=96000, ch=2, bits=32, kind="float")),
        ("24bit extensible stereo 48k", dict(rate=48000, ch=2, bits=24, kind="ext")),
    ]
    for label, cfg in cases:
        path = tmp / (label.replace(" ", "_") + ".wav")
        data = test_tone(0.5, cfg["rate"], cfg["ch"])
        if cfg["kind"] == "pcm":
            write_pcm_wav(path, data, cfg["rate"], cfg["ch"], cfg["bits"])
        elif cfg["kind"] == "float":
            write_float_wav(path, data, cfg["rate"], cfg["ch"])
        else:
            write_extensible_wav(path, data, cfg["rate"], cfg["ch"], 24)
        dest = path.with_suffix(".mp3")
        code = wav2mp3.main([str(path), "-o", str(dest), "--overwrite", "--quiet"])
        ok = code == 0 and dest.exists()
        detail = ""
        if ok:
            scan = wav2mp3.scan_mp3(dest)
            expect_rate = wav2mp3.plan_rate(cfg["rate"], "auto", None)
            expect_br = wav2mp3.plan_bitrate(192, expect_rate)[0] * 1000
            ok = scan["bitrate"] == expect_br and scan["sample_rate"] == expect_rate
            ok = ok and abs(scan["duration"] - 0.5) < 0.1
            ok = ok and (scan["mode"] == "mono") == (cfg["ch"] == 1)
            detail = f"br={scan['bitrate']} sr={scan['sample_rate']} dur={scan['duration']:.3f}"
        check(ok, label, detail)

    # ----------------------------------------------------------------- folder
    print("\n8. Folder batch, skip and overwrite behaviour")
    folder = tmp / "batch"
    folder.mkdir()
    for i in range(3):
        write_pcm_wav(folder / f"0{i} - Artist - Song {i}.wav", test_tone(0.2, 44100), 44100, 2, 16)
    dest_folder = tmp / "batch-out"
    code = wav2mp3.main([str(folder), "-o", str(dest_folder)])
    check(code == 0 and len(list(dest_folder.glob("*.mp3"))) == 3, "3 files converted",
          f"code {code}, found {len(list(dest_folder.glob('*.mp3')))}")
    code = wav2mp3.main([str(folder), "-o", str(dest_folder)])
    check(code == 0, "second run without --overwrite is a clean no-op", f"got {code}")
    code = wav2mp3.main([str(folder), "-o", str(dest_folder), "--overwrite"])
    check(code == 0, "--overwrite works", f"got {code}")
    tagged = MP3(next(dest_folder.glob("*.mp3"))) if MP3 else None
    if tagged is not None:
        check(tagged.get("TPE1") is not None, "artist guessed from filename",
              f"got {tagged.get('TPE1')}")
        check(tagged.get("TIT2") is not None, "title guessed from filename",
              f"got {tagged.get('TIT2')}")
    tagged_off = next(p for p in dest_folder.glob("*.mp3"))
    wav2mp3.main([str(folder), "-o", str(dest_folder), "--overwrite", "--no-tag", "--quiet"])
    if MP3:
        check(MP3(tagged_off).get("TIT2") is None, "--no-tag writes no ID3")

    # ---------------------------------------------------------------- options
    print("\n9. Options: bitrate, quality, no-verify, low rate cap")
    for br in (128, 192, 256, 320):
        dest = tmp / f"br{br}.mp3"
        wav2mp3.main([str(src), "-o", str(dest), "--overwrite", "--bitrate", str(br), "--quiet"])
        scan = wav2mp3.scan_mp3(dest)
        check(scan["bitrate"] == br * 1000, f"--bitrate {br}", f"got {scan['bitrate']}")
    dest = tmp / "q9.mp3"
    wav2mp3.main([str(src), "-o", str(dest), "--overwrite", "-q", "9", "--quiet"])
    check(wav2mp3.scan_mp3(dest)["bitrate"] == 192000, "-q 9 still 192 kbps")
    dest = tmp / "nverify.mp3"
    wav2mp3.main([str(src), "-o", dest and str(dest), "--overwrite", "--no-verify", "--quiet"])
    check(dest.exists() and wav2mp3.scan_mp3(dest)["bitrate"] == 192000, "--no-verify path ok")
    low = tmp / "low22.wav"
    write_pcm_wav(low, test_tone(0.5, 22050, 2), 22050, 2, 16)
    dest = low.with_suffix(".mp3")
    code = wav2mp3.main([str(low), "-o", str(dest), "--overwrite", "--quiet"])
    scan = wav2mp3.scan_mp3(dest)
    check(code == 0 and scan["bitrate"] == 160000,
          "22.05 kHz caps 192 kbps down to the 160 kbps MP3 maximum",
          f"code {code}, got {scan['bitrate']}")
    check(scan["version"] == "MPEG2", "22.05 kHz is tagged MPEG2", f"got {scan['version']}")

    print("\n10. Mono downmix, 5.1 handling and bad input")
    stereo = tmp / "st.wav"
    write_pcm_wav(stereo, test_tone(0.3, 48000, 1), 48000, 1, 16)
    dest = stereo.with_suffix(".mp3")
    wav2mp3.main([str(stereo), "-o", str(dest), "--overwrite", "--quiet"])
    check(wav2mp3.scan_mp3(dest)["mode"] == "mono", "mono source stays mono")
    six = tmp / "surround.wav"
    write_pcm_wav(six, test_tone(0.2, 48000, 6), 48000, 6, 16)
    dest6 = six.with_suffix(".mp3")
    code = wav2mp3.main([str(six), "-o", str(dest6), "--overwrite", "--quiet"])
    check(code == 1 and not dest6.exists(), "5.1 refused by default", f"got {code}")
    code = wav2mp3.main([str(six), "-o", str(dest6), "--overwrite", "--allow-surround", "--quiet"])
    check(code == 0 and wav2mp3.scan_mp3(dest6)["bitrate"] == 192000,
          "--allow-surround folds to stereo")
    junk = tmp / "notaudio.wav"
    junk.write_bytes(b"this is not a wav file at all")
    destj = junk.with_suffix(".mp3")
    code = wav2mp3.main([str(junk), "-o", str(destj), "--overwrite", "--quiet"])
    check(code == 1 and not destj.exists(), "garbage input fails cleanly", f"got {code}")

    print("\n11. Verification catches a wrong bitrate")
    args_ns = wav2mp3.build_parser().parse_args([str(src), "--bitrate", "192"])
    broken = tmp / "wrongbr.mp3"
    wav2mp3.main([str(src), "-o", str(broken), "--overwrite", "--bitrate", "128", "--quiet"])
    res = wav2mp3.Result(src=src, dst=broken)
    res.out_rate, res.out_channels, res.duration, res.bitrate = 44100, 2, 1.0, 192
    problems = wav2mp3.verify(res, args_ns)
    check(any("bitrate" in p for p in problems),
          "verify() flags a 128 kbps file when 192 was requested", f"got {problems}")
    truncated = tmp / "truncated.mp3"
    truncated.write_bytes(broken.read_bytes()[:500])
    res2 = wav2mp3.Result(src=src, dst=truncated)
    res2.out_rate, res2.out_channels, res2.bitrate = 44100, 2, 192
    check(bool(wav2mp3.verify(res2, args_ns)), "verify() flags a truncated file")

    print("\n12. Speed")
    long_src = tmp / "speed.wav"
    write_pcm_wav(long_src, test_tone(20.0, 44100), 44100, 2, 16)
    dest = long_src.with_suffix(".mp3")
    import time as _t
    t0 = _t.perf_counter()
    wav2mp3.main([str(long_src), "-o", str(dest), "--overwrite", "--quiet"])
    wall = _t.perf_counter() - t0
    check(wall < 20.0, "20 s stereo converts in under 20 s", f"took {wall:.1f}s "
          f"({20 / wall:.0f}x realtime)")
    print(f"        20 s of 44.1 kHz stereo in {wall:.2f} s = {20 / wall:.0f}x realtime")


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        sys.exit(1)
