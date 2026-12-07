#!/usr/bin/env python3
"""wav2mp3 - fast, high quality WAV to MP3 converter (LAME, 192 kbps CBR default).

Reads PCM / IEEE-float WAV files (8/16/24/32-bit, any channel count, including
WAVE_FORMAT_EXTENSIBLE), resamples non-MP3-legal rates such as 96/192 kHz down
to 48 kHz with a band-limited windowed-sinc filter, encodes with LAME and writes
ID3v2 tags. Every output file is verified by parsing the resulting MP3 frames
back independently of the encoder.
"""

from __future__ import annotations

import argparse
import math
import os
import struct
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

from numpy.lib.stride_tricks import as_strided

try:
    import numpy as np
except ImportError:  # pragma: no cover
    sys.exit("wav2mp3 needs numpy.  pip install -r requirements.txt")

try:
    import lameenc
except ImportError:  # pragma: no cover
    sys.exit("wav2mp3 needs the LAME encoder binding.  pip install -r requirements.txt")

try:
    from mutagen.mp3 import MP3 as MutagenMP3
except ImportError:  # pragma: no cover
    MutagenMP3 = None


DEFAULT_BITRATE = 192
MP3_RATES = (8000, 11025, 12000, 16000, 22050, 24000, 32000, 44100, 48000)
MAX_LAME_CHANNELS = 2
FRAME_SAMPLES = 1152
READ_BLOCK_FRAMES = 1 << 16
MAX_RESAMPLE_BYTES = 1 << 31  # 2 GB of PCM before we refuse to resample

WAVEFORMAT_PCM = 0x0001
WAVEFORMAT_IEEE_FLOAT = 0x0003
WAVEFORMAT_EXTENSIBLE = 0xFFFE


class Wav2Mp3Error(Exception):
    """Fatal, user facing error."""


# --------------------------------------------------------------------------- #
# WAV reading
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class WavInfo:
    path: Path
    sample_rate: int
    channels: int
    bit_depth: int
    encoding: str
    frames: int
    data_offset: int
    data_size: int

    @property
    def duration(self) -> float:
        return self.frames / float(self.sample_rate)

    @property
    def is_float(self) -> bool:
        return self.encoding == "float"

    @property
    def bytes_per_frame(self) -> int:
        return self.channels * (self.bit_depth // 8)


def read_wav_header(path: Path) -> WavInfo:
    file_size = os.path.getsize(path)
    with open(path, "rb") as fh:
        riff = fh.read(12)
        if len(riff) < 12 or riff[0:4] != b"RIFF" or riff[8:12] != b"WAVE":
            raise Wav2Mp3Error(f"{path.name}: not a RIFF/WAVE file")
        fmt = None
        data = None
        offset = 12
        while offset + 8 <= file_size:
            fh.seek(offset)
            raw = fh.read(8)
            if len(raw) < 8:
                break
            cid, size = struct.unpack("<4sI", raw)
            if cid == b"fmt ":
                body = fh.read(min(size, 40))
                if len(body) < 16:
                    raise Wav2Mp3Error(f"{path.name}: truncated fmt chunk")
                tag, channels, rate, _bps, align, bits = struct.unpack("<HHIIHH", body[:16])
                if tag == WAVEFORMAT_EXTENSIBLE and len(body) >= 40:
                    tag = struct.unpack("<H", body[24:26])[0]
                fmt = (tag, int(channels), int(rate), int(align), int(bits))
            elif cid == b"data":
                data = (offset + 8, size)
                if size == 0 or size >= 0xFFFFFFFF:
                    break
            offset += 8 + size + (size & 1)

        if fmt is None or data is None:
            raise Wav2Mp3Error(f"{path.name}: missing fmt or data chunk")
        data_offset, data_size = data
        if data_size == 0 or data_size >= 0xFFFFFFFF:
            data_size = max(0, file_size - data_offset)

    tag, channels, rate, align, bits = fmt
    if rate <= 0 or channels <= 0 or bits <= 0 or bits % 8:
        raise Wav2Mp3Error(f"{path.name}: unsupported WAV format "
                           f"({rate} Hz, {channels}ch, {bits}-bit)")
    expected_align = channels * (bits // 8)
    if align and align != expected_align:
        raise Wav2Mp3Error(f"{path.name}: corrupt block alignment ({align} != {expected_align})")
    if tag not in (WAVEFORMAT_PCM, WAVEFORMAT_IEEE_FLOAT):
        raise Wav2Mp3Error(f"{path.name}: compressed WAV (format tag 0x{tag:04X}); "
                           f"only PCM and IEEE float are supported")
    if tag == WAVEFORMAT_IEEE_FLOAT and bits != 32:
        raise Wav2Mp3Error(f"{path.name}: {bits}-bit float WAV is not supported")

    encoding = "float" if tag == WAVEFORMAT_IEEE_FLOAT else "int"
    return WavInfo(path, rate, channels, bits, encoding,
                   data_size // expected_align, data_offset, data_size)


def _decode(raw: bytes, bit_depth: int, is_float: bool) -> np.ndarray:
    """Raw interleaved PCM bytes -> float32 in [-1, 1]."""
    if is_float:
        return np.frombuffer(raw, dtype="<f4")
    if bit_depth == 8:
        return (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    if bit_depth == 16:
        return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if bit_depth == 24:
        b = np.frombuffer(raw, dtype=np.uint8)
        b = b[: (len(b) // 3) * 3].reshape(-1, 3)
        val = (b[:, 0].astype(np.int32)
               | (b[:, 1].astype(np.int32) << 8)
               | (b[:, 2].astype(np.int32) << 16))
        val = np.where(val >= 1 << 23, val - (1 << 24), val)
        return val.astype(np.float32) / 8388608.0
    if bit_depth == 32:
        return np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    raise Wav2Mp3Error(f"unsupported bit depth: {bit_depth}-bit")


def read_blocks(path: Path, info: WavInfo):
    """Yield (float32 interleaved block, frame count) pairs."""
    with open(path, "rb") as fh:
        fh.seek(info.data_offset)
        remaining = info.data_size
        while remaining >= info.bytes_per_frame:
            want = min(READ_BLOCK_FRAMES, remaining // info.bytes_per_frame)
            raw = fh.read(want * info.bytes_per_frame)
            if len(raw) < info.bytes_per_frame:
                break
            remaining -= len(raw)
            yield _decode(raw, info.bit_depth, info.is_float), len(raw) // info.bytes_per_frame


def read_all(path: Path, info: WavInfo) -> np.ndarray:
    return np.concatenate([b for b, _ in read_blocks(path, info)]) if info.frames else \
        np.empty(0, dtype=np.float32)


# --------------------------------------------------------------------------- #
# Resampling (Kaiser windowed sinc, band limited)
# --------------------------------------------------------------------------- #

def _kaiser(half: int, beta: float = 12.0) -> np.ndarray:
    n = np.arange(-half, half + 1, dtype=np.float64)
    r = n / (half + 1.0)
    return np.i0(beta * np.sqrt(np.maximum(0.0, 1.0 - r * r))) / np.i0(beta)


def _sinc(x: np.ndarray) -> np.ndarray:
    out = np.empty_like(x)
    zero = x == 0.0
    out[zero] = 1.0
    nz = ~zero
    px = np.pi * x[nz]
    out[nz] = np.sin(px) / px
    return out


def _lowpass(half: int, cutoff: float, beta: float = 12.0) -> np.ndarray:
    """Kaiser windowed sinc with its -6 dB point at `cutoff` cycles/sample.

    The DTFT of cutoff*sinc(cutoff*n) is a brick wall of height 1 spanning
    +/- cutoff/2, so the passband edge is cutoff/2.
    """
    n = np.arange(-half, half + 1, dtype=np.float64)
    return (cutoff * _sinc(cutoff * n) * _kaiser(half, beta)).astype(np.float32)


def _design_half(in_rate: int, out_rate: int, cap: int = 1024) -> int:
    """Half filter length for a Kaiser design whose transition band is 5% of the
    lower Nyquist frequency (the usual "flat to 95% of the band" goal).

    N = 7.63 * fs / transition is Kaiser's rule for beta = 12 (~118 dB stopband).
    """
    low_nyq = 0.5 * min(in_rate, out_rate)
    transition = max(1.0, 0.05 * low_nyq)
    n_taps = int(math.ceil(7.63 * in_rate / transition))
    return max(64, min(cap, (n_taps - 1) // 2))


def _fractional_table(half: int, cutoff: float, buckets: int = 128) -> np.ndarray:
    """Row b is the kernel for a fractional centre offset of b/buckets samples.

    For an output sample whose centre lands at c0 + delta (c0 an integer,
    0 <= delta < 1) the contribution of x[c0 + j] is h(delta - j), so the whole
    filter only depends on delta - and delta takes few enough distinct values
    that one table row per bucket is plenty (<= 1/256 sample of error).
    """
    j = np.arange(-half, half + 1, dtype=np.float64)
    table = np.empty((buckets, j.shape[0]), dtype=np.float32)
    window = _kaiser(half, 12.0)
    for b in range(buckets):
        delta = b / buckets
        table[b] = (cutoff * _sinc(cutoff * (delta - j)) * window).astype(np.float32)
    return table


def resample(x: np.ndarray, in_rate: int, out_rate: int) -> np.ndarray:
    """Resample interleaved float32 audio, band limited to the new Nyquist.

    Integer decimation (96k/192k/352.8k -> 48k/44.1k) takes a polyphase strided
    matvec, which is roughly 50x faster than the general path. Non integer ratios
    (48k -> 44.1k, 22.05k -> 44.1k, 176.4k -> 48k) use a fractional tap table.
    """
    if in_rate == out_rate or x.size == 0:
        return x
    ratio = out_rate / float(in_rate)
    half = _design_half(in_rate, out_rate)

    if in_rate % out_rate == 0 and ratio < 1.0:
        factor = in_rate // out_rate
        taps = _lowpass(half, 1.0 / factor)[::-1].copy()   # reversed: index grows with x
        width = taps.shape[0]
        width += (-width) % factor                        # pad so rows tile cleanly
        padded = np.zeros(width, dtype=np.float32)
        padded[: taps.shape[0]] = taps
        n_out = x.shape[0] // factor
        if n_out <= 0:
            return np.empty(0, dtype=np.float32)
        padded_x = np.concatenate((np.zeros(half, np.float32), x,
                                   np.zeros(half + width, np.float32)))
        rows = max(1024, min(n_out, (64 << 20) // (width * 4)))   # bound the BLAS temp
        out = np.empty(n_out, dtype=np.float32)
        for start in range(0, n_out, rows):
            stop = min(start + rows, n_out)
            view = as_strided(padded_x[half + start * factor:],
                              shape=(stop - start, width),
                              strides=(factor * 4, 4), writeable=False)
            out[start:stop] = np.dot(view, padded)
        return out

    cutoff = min(1.0, ratio)                              # passband edge = cutoff/2
    table = _fractional_table(half, cutoff)
    offsets = np.arange(-half, half + 1, dtype=np.int64)
    n_out = int(x.shape[0] * ratio)
    if n_out <= 0:
        return np.empty(0, dtype=np.float32)
    step = 1.0 / ratio
    block = 1 << 14
    out = np.empty(n_out, dtype=np.float32)
    padded_x = np.concatenate((np.zeros(half, np.float32), x,
                               np.zeros(half, np.float32)))
    base = half  # index in padded_x of input sample 0
    for start in range(0, n_out, block):
        stop = min(start + block, n_out)
        centres = np.arange(start, stop, dtype=np.float64) * step
        c0 = np.floor(centres).astype(np.int64)
        delta = centres - c0
        buckets = np.minimum(np.rint(delta * 128).astype(np.int64), 127)
        rows = np.arange(stop - start)
        for b in np.unique(buckets):
            sel = rows[buckets == b]
            idx = (c0[sel, None] + offsets[None, :]) + base
            out[start + sel] = padded_x[idx] @ table[b]
    return out
    return out


def plan_rate(src_rate: int, policy: str, requested: Optional[int]) -> int:
    if requested:
        if requested not in MP3_RATES:
            raise Wav2Mp3Error(f"{requested} Hz is not MP3-legal; use one of "
                               f"{', '.join(map(str, MP3_RATES))}")
        return requested
    if src_rate in MP3_RATES:
        return src_rate
    if policy == "keep":
        raise Wav2Mp3Error(
            f"{src_rate} Hz cannot be stored in MP3 (legal rates: "
            f"{', '.join(map(str, MP3_RATES))}). Use --resample auto or --rate 48000.")
    if src_rate > 48000:
        return 48000
    return min(MP3_RATES, key=lambda r: (abs(r - src_rate), -r))


def plan_bitrate(bitrate: int, out_rate: int) -> Tuple[int, Optional[str]]:
    """MP3 Layer III caps out at 160 kbps for the MPEG-2 rates (and below)."""
    ceiling = 160 if out_rate < 32000 else 320
    if bitrate > ceiling:
        return ceiling, (f"{out_rate} Hz MP3 tops out at {ceiling} kbps, "
                         f"so {ceiling} kbps was used instead of {bitrate} kbps")
    return bitrate, None


# --------------------------------------------------------------------------- #
# Encoding
# --------------------------------------------------------------------------- #

@dataclass
class Result:
    src: Path
    dst: Path
    ok: bool = False
    message: str = ""
    in_rate: int = 0
    out_rate: int = 0
    in_channels: int = 0
    out_channels: int = 0
    resampled: bool = False
    bit_depth: int = 0
    duration: float = 0.0
    size_in: int = 0
    size_out: int = 0
    seconds: float = 0.0
    warnings: List[str] = field(default_factory=list)

    @property
    def speed(self) -> float:
        return self.duration / self.seconds if self.seconds > 0 else 0.0


def _to_pcm16(block: np.ndarray, dither: bool, rng: np.random.Generator) -> bytes:
    scaled = block.astype(np.float32) * np.float32(32767.0)
    if dither:
        scaled = scaled + rng.random(scaled.shape[0], dtype=np.float32) - np.float32(0.5)
    return np.clip(np.rint(scaled), -32768, 32767).astype("<i2").tobytes()


def _to_output_channels(block: np.ndarray, in_channels: int, out_channels: int) -> np.ndarray:
    if in_channels == out_channels:
        return block
    if in_channels == 1:
        return np.repeat(block, out_channels)
    left = np.ascontiguousarray(block.reshape(-1, in_channels)[:, :1])
    return np.repeat(left, out_channels, axis=1).reshape(-1)


def write_tags(dst: Path, args, stem: str, bitrate: int) -> None:
    if MutagenMP3 is None:
        return
    from mutagen.id3 import COMM, ID3, ID3NoHeaderError, TALB, TDRC, TIT2, TPE1
    try:
        tags = ID3(dst)
    except ID3NoHeaderError:
        tags = ID3()
    artist, title = ("", stem)
    if " - " in stem:
        artist, title = stem.split(" - ", 1)
    frames = [
        TIT2(encoding=3, text=(args.title or title).strip() or stem),
        TPE1(encoding=3, text=(args.artist or artist).strip()),
        TALB(encoding=3, text=args.album.strip()),
        TDRC(encoding=3, text=args.year.strip()),
        COMM(encoding=3, lang="eng", desc="", text=f"wav2mp3 {bitrate} kbps CBR"),
    ]
    for frame in frames:
        if frame.text:
            tags.add(frame)
    tags.save(dst, v2_version=3)


class Mp3Writer:
    """Feeds float32 PCM to LAME in whole-frame blocks and writes the MP3 stream."""

    def __init__(self, fh, out_rate: int, out_channels: int, in_channels: int,
                 bitrate: int, quality: int, dither: bool, seed: int = 0xC0FFEE):
        self.fh = fh
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.dither = dither
        self.rng = np.random.default_rng(seed)
        self.block = max(1, FRAME_SAMPLES * out_rate // 1000) * in_channels
        self.carry = np.empty(0, dtype=np.float32)
        self.frames_written = 0
        self.enc = lameenc.Encoder()
        self.enc.set_bit_rate(int(bitrate))
        self.enc.set_in_sample_rate(int(out_rate))
        self.enc.set_out_sample_rate(int(out_rate))
        self.enc.set_channels(int(out_channels))
        self.enc.set_quality(int(quality))

    def _emit(self, pcm: np.ndarray) -> None:
        piece = _to_output_channels(pcm, self.in_channels, self.out_channels)
        self.fh.write(self.enc.encode(_to_pcm16(piece, self.dither, self.rng)))
        self.frames_written += piece.shape[0] // self.out_channels

    def feed(self, pcm: np.ndarray) -> None:
        if pcm.shape[0] == 0:
            return
        merged = np.concatenate((self.carry, pcm)) if self.carry.shape[0] else pcm
        usable = (merged.shape[0] // self.block) * self.block
        if usable:
            self._emit(merged[:usable])
        self.carry = np.ascontiguousarray(merged[usable:])

    def close(self) -> int:
        if self.carry.shape[0]:
            self._emit(self.carry)
            self.carry = np.empty(0, dtype=np.float32)
        self.fh.write(self.enc.flush())
        return self.frames_written


def resample_pcm(x: np.ndarray, in_rate: int, out_rate: int,
                 channels: int) -> np.ndarray:
    """Resample interleaved PCM, filtering every channel on its own.

    Filtering the interleaved stream directly would smear each channel across
    its neighbours (L/R crosstalk), so the channels are split first.
    """
    if channels <= 1 or x.size == 0:
        return resample(x, in_rate, out_rate)
    pcm = x.reshape(-1, channels)
    chans = [resample(np.ascontiguousarray(pcm[:, c]), in_rate, out_rate)
             for c in range(channels)]
    out = np.empty((chans[0].shape[0], channels), dtype=np.float32)
    for c in range(channels):
        out[:, c] = chans[c]
    return out.reshape(-1)


def convert_one(src: Path, dst: Path, args) -> Result:
    t0 = time.perf_counter()
    res = Result(src=src, dst=dst)
    try:
        info = read_wav_header(src)
        res.in_rate, res.in_channels, res.bit_depth = info.sample_rate, info.channels, info.bit_depth
        res.duration = info.duration
        res.size_in = src.stat().st_size

        if info.channels > MAX_LAME_CHANNELS and not args.allow_surround:
            raise Wav2Mp3Error(
                f"{src.name}: {info.channels} channels; MP3 holds at most 2. "
                f"Re-run with --allow-surround to fold it down to stereo.")

        out_rate = plan_rate(info.sample_rate, args.resample, args.rate)
        res.out_rate, res.resampled = out_rate, out_rate != info.sample_rate
        out_channels = 2 if info.channels > 1 else 1
        res.out_channels = out_channels

        bitrate, note = plan_bitrate(args.bitrate, out_rate)
        res.bitrate = bitrate
        if note:
            res.warnings.append(note)

        if res.resampled:
            if info.data_size > MAX_RESAMPLE_BYTES:
                raise Wav2Mp3Error(
                    f"{src.name}: {human(info.data_size)} of PCM is too large to hold in memory "
                    f"for resampling; resample to 48 kHz first, then convert.")
            res.warnings.append(f"band limited resample {info.sample_rate} -> {out_rate} Hz")

        # LAME takes 16-bit PCM; dither when narrowing a 24-bit source.
        dither = info.bit_depth > 16 and not info.is_float
        if dither:
            res.warnings.append("24-bit source dithered down to 16-bit for the encoder")

        with open(dst, "wb") as out:
            writer = Mp3Writer(out, out_rate, out_channels, info.channels,
                               bitrate, args.quality, dither)
            if res.resampled:
                writer.feed(resample_pcm(read_all(src, info), info.sample_rate,
                                         out_rate, info.channels))
            else:
                for block, _frames in read_blocks(src, info):
                    writer.feed(block)
            written = writer.close()

        if written:
            res.duration = written / float(out_rate)
        if not args.no_tag:
            write_tags(dst, args, src.stem, bitrate)
        res.size_out = dst.stat().st_size
        res.ok = True
    except Wav2Mp3Error as exc:
        res.message = str(exc)
    except Exception as exc:  # noqa: BLE001
        res.message = f"{type(exc).__name__}: {exc}"
    res.seconds = time.perf_counter() - t0
    return res


# --------------------------------------------------------------------------- #
# Verification - independent frame level parse of the MP3 we just wrote
# --------------------------------------------------------------------------- #

BR_V1L3 = [0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 0]
BR_V2L3 = [0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160, 0]
RATE_TABLE = {3: (44100, 48000, 32000), 2: (22050, 24000, 16000), 0: (11025, 12000, 8000)}
VER_NAME = {3: "MPEG1", 2: "MPEG2", 0: "MPEG2.5"}
MODE_NAME = {0: "stereo", 1: "joint stereo", 2: "dual channel", 3: "mono"}


def scan_mp3(path: Path) -> dict:
    data = path.read_bytes()
    pos = 0
    if data[:3] == b"ID3":
        size = 0
        for b in data[6:10]:
            size = (size << 7) | (b & 0x7F)
        pos = 10 + size
    elif data[:3] == b"TAG":
        pos = 10 + struct.unpack("<I", data[6:10])[0]

    frames = 0
    samples = 0
    first: Optional[dict] = None
    end = len(data)
    while pos + 4 <= end:
        if data[pos] == 0xFF and (data[pos + 1] & 0xE0) == 0xE0:
            h1, h2, h3 = data[pos + 1], data[pos + 2], data[pos + 3]
            ver = (h1 >> 3) & 0x03
            layer = (h1 >> 1) & 0x03
            br_idx = (h2 >> 4) & 0x0F
            sr_idx = (h2 >> 2) & 0x03
            pad = (h2 >> 1) & 0x01
            mode = (h3 >> 6) & 0x03
            if ver == 1 or layer != 1 or br_idx in (0, 15) or sr_idx == 3:
                pos += 1
                continue
            table = BR_V1L3 if ver == 3 else BR_V2L3
            rate = RATE_TABLE[ver][sr_idx]
            spf = 1152 if ver == 3 else 576          # Layer III samples per frame
            length = int(spf / 8 * table[br_idx] * 1000 // rate) + pad
            if length <= 4 or pos + length > end:
                pos += 1
                continue
            if first is None:
                first = dict(bitrate=table[br_idx] * 1000, sample_rate=rate, mode=MODE_NAME[mode],
                             version=VER_NAME[ver], frame_bytes=length, frame_samples=spf)
            frames += 1
            samples += spf
            pos += length
        else:
            pos += 1
    if first is None:
        raise Wav2Mp3Error(f"{path.name}: no MPEG Layer III frames found")
    first["frames"] = frames
    first["duration"] = samples / float(first["sample_rate"])
    return first


def verify(res: Result, args) -> List[str]:
    """Re-read the finished file and prove it is what was asked for."""
    problems: List[str] = []
    if not res.dst.exists() or res.dst.stat().st_size == 0:
        return [f"{res.dst.name}: missing or empty output"]
    try:
        info = scan_mp3(res.dst)
    except Wav2Mp3Error as exc:
        return [str(exc)]

    if abs(info["bitrate"] - res.bitrate * 1000) > 1000:
        problems.append(f"bitrate is {info['bitrate'] // 1000} kbps, expected {res.bitrate} kbps")
    if info["sample_rate"] != res.out_rate:
        problems.append(f"sample rate {info['sample_rate']} Hz, expected {res.out_rate} Hz")
    expected_version = "MPEG1" if res.out_rate >= 32000 else (
        "MPEG2" if res.out_rate >= 16000 else "MPEG2.5")
    if info["version"] != expected_version:
        problems.append(f"unexpected MPEG version {info['version']} for {res.out_rate} Hz")
    if abs(info["duration"] - res.duration) > 0.08:
        problems.append(f"duration {info['duration']:.2f}s vs source {res.duration:.2f}s")
    if (info["mode"] == "mono") != (res.out_channels == 1):
        problems.append(f"channel mode {info['mode']} but {res.out_channels}ch expected")
    if MutagenMP3 is not None:
        m = MutagenMP3(res.dst)
        if m.info.channels != res.out_channels:
            problems.append(f"mutagen sees {m.info.channels} channels, expected {res.out_channels}")
        if m.info.sample_rate != info["sample_rate"] or abs(m.info.bitrate - info["bitrate"]) > 2000:
            problems.append("mutagen and the frame parser disagree about the stream format")
        if abs(m.info.length - info["duration"]) > 0.08:
            problems.append("mutagen and the frame parser disagree about the duration")
    return problems


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def human(n: float) -> str:
    if n < 1024:
        return f"{int(n)} B"
    for unit in ("KB", "MB", "GB", "TB"):
        n /= 1024.0
        if n < 1024 or unit == "TB":
            return f"{n:.1f} {unit}"
    return f"{n:.1f} TB"


def collect_inputs(paths, recursive: bool) -> List[Path]:
    found: List[Path] = []
    for raw in paths:
        p = Path(raw.strip('"').strip("'"))
        if p.is_dir():
            it = p.rglob("*.wav") if recursive else p.glob("*.wav")
            found.extend(sorted(x for x in it if x.is_file()))
        elif p.is_file():
            found.append(p)
        else:
            raise Wav2Mp3Error(f"no such file or folder: {p}")
    seen, uniq = set(), []
    for p in found:
        key = str(p.resolve()).lower()
        if key not in seen:
            seen.add(key)
            uniq.append(p)
    return uniq


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="wav2mp3",
        description="Convert WAV to high quality MP3 (192 kbps CBR by default).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""examples:
  wav2mp3 track.wav                       convert next to the source
  wav2mp3 album\\                          convert every .wav in a folder
  wav2mp3 "01 - Artist - Song.wav" -o song.mp3
  wav2mp3 masters -r --bitrate 320 -j 4   whole tree, 320 kbps, 4 at a time
  wav2mp3 192k-master.wav --rate 48000    band limited resample to 48 kHz
  wav2mp3 track.wav --resample keep       refuse to resample, error instead
""")
    ap.add_argument("inputs", nargs="+", help="WAV file(s) or folder(s)")
    ap.add_argument("-o", "--output", help="output .mp3 file, or a folder for many inputs")
    ap.add_argument("--bitrate", type=int, default=DEFAULT_BITRATE,
                    help="CBR bitrate in kbps (default: %(default)s). Rates below 32 kHz are "
                         "capped at 160 automatically")
    ap.add_argument("-q", "--quality", type=int, default=0,
                    help="LAME quality 0 = best/slowest, 9 = fastest (default: %(default)s)")
    ap.add_argument("--resample", choices=("auto", "keep"), default="auto",
                    help="auto: band limited resample of MP3-illegal rates (96/192 kHz -> 48 kHz); "
                         "keep: fail instead of resampling (default: %(default)s)")
    ap.add_argument("--rate", type=int, help="force the MP3 sample rate (MP3 legal values only)")
    ap.add_argument("--artist", default="", help="ARTIST tag (default: guessed from filename)")
    ap.add_argument("--album", default="", help="ALBUM tag")
    ap.add_argument("--year", default="", help="YEAR tag")
    ap.add_argument("--title", default="", help="TITLE tag (default: guessed from filename)")
    ap.add_argument("--allow-surround", action="store_true",
                    help="fold >2 channel WAVs down to stereo")
    ap.add_argument("-j", "--jobs", type=int, default=max(1, min(4, (os.cpu_count() or 2) // 2)),
                    help="files to convert in parallel (default: %(default)s)")
    ap.add_argument("-r", "--recursive", action="store_true", help="recurse into subfolders")
    ap.add_argument("--overwrite", action="store_true", help="overwrite existing MP3s")
    ap.add_argument("--no-tag", action="store_true", help="do not write ID3 tags")
    ap.add_argument("--no-verify", action="store_true", help="skip output verification")
    ap.add_argument("--quiet", action="store_true")
    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if not 8 <= args.bitrate <= 320:
        raise Wav2Mp3Error("--bitrate must be between 8 and 320 kbps")
    if not 0 <= args.quality <= 9:
        raise Wav2Mp3Error("--quality must be between 0 and 9")
    if args.jobs < 1:
        raise Wav2Mp3Error("--jobs must be at least 1")

    files = collect_inputs(args.inputs, args.recursive)
    if not files:
        print("No .wav files found.", file=sys.stderr)
        return 1

    if args.output:
        out_arg = Path(args.output)
        if len(files) == 1 and out_arg.suffix.lower() == ".mp3":
            targets = [(files[0], out_arg)]
        else:
            out_arg.mkdir(parents=True, exist_ok=True)
            targets = [(f, out_arg / (f.stem + ".mp3")) for f in files]
    else:
        targets = [(f, f.with_suffix(".mp3")) for f in files]

    todo = []
    for src, dst in targets:
        if dst.exists() and not args.overwrite:
            if not args.quiet:
                print(f"skip   {src.name} -> {dst.name} already exists (use --overwrite)")
            continue
        todo.append((src, dst))
    if not todo:
        return 0

    if not args.quiet:
        print(f"wav2mp3: {len(todo)} file(s), {args.bitrate} kbps CBR, "
              f"LAME quality {args.quality}, {args.jobs} job(s)\n")

    t0 = time.perf_counter()
    failures = 0

    def work(item) -> Result:
        src, dst = item
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(dst.stem + ".part.mp3")
        res = convert_one(src, tmp, args)          # res.dst is still the temp file here
        if res.ok and not args.no_verify:
            problems = verify(res, args)
            if problems:
                res.ok = False
                res.message = "; ".join(problems)
        res.dst = dst
        if res.ok:
            tmp.replace(dst)
            res.size_out = dst.stat().st_size
        else:
            tmp.unlink(missing_ok=True)
        return res

    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        for res in pool.map(work, todo):
            if not res.ok:
                failures += 1
                if not args.quiet:
                    print(f"FAIL   {res.src.name}: {res.message}")
                continue
            if not args.quiet:
                rate_note = "" if not res.resampled else f" -> {res.out_rate} Hz"
                for warn in res.warnings:
                    print(f"       note: {warn}")
                print(f"OK     {res.dst.name}  {res.in_rate} Hz{rate_note}, {res.out_channels}ch, "
                      f"{res.bit_depth}-bit in, {res.bitrate} kbps, {res.duration:7.2f}s, "
                      f"{human(res.size_in)} -> {human(res.size_out)}, {res.speed:5.1f}x realtime")

    wall = time.perf_counter() - t0
    if not args.quiet:
        print(f"\n{len(todo) - failures} converted, {failures} failed in {wall:.1f}s")
    return 1 if failures else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Wav2Mp3Error as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(2)
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        sys.exit(130)
