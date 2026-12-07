<h1 align="center">wav2mp3</h1>

<p align="center">
  <em>A dependency-light WAV to MP3 converter that verifies its own output and writes ID3 tags.</em>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/language-python-3776ab?style=flat-square&labelColor=0a0a0a&logo=python&logoColor=white">
  <img src="https://img.shields.io/badge/output-mp3%20192%20kbps-8a8a8a?style=flat-square&labelColor=0a0a0a">
  <img src="https://img.shields.io/badge/metadata-id3-c89b6a?style=flat-square&labelColor=0a0a0a">
  <img src="https://img.shields.io/badge/interface-cli-4b5563?style=flat-square&labelColor=0a0a0a">
</p>

---

A dependency-light WAV → MP3 converter that encodes at **192 kbps CBR** by default,
verifies its own output, and writes ID3 tags.

```
python wav2mp3.py track.wav
```

## Install

Python 3.9+ on Windows/macOS/Linux:

```
pip install -r requirements.txt
```

## Use

```
wav2mp3 track.wav                       # writes track.mp3 next to the source
wav2mp3 album\                          # every .wav in a folder
wav2mp3 "01 - Artist - Song.wav" -o song.mp3
wav2mp3 masters -r --bitrate 320 -j 4   # whole tree, 320 kbps, 4 at a time
wav2mp3 192k-master.wav                 # band limited resample 192k -> 48k
```

Windows: drag files or folders onto `convert.bat`.

### Options

| flag | effect |
| --- | --- |
| `--bitrate N` | CBR kbps (default 192; auto-capped at 160 for < 32 kHz sources) |
| `-q N` | LAME quality 0 = best/slowest, 9 = fastest (default 0) |
| `--resample auto\|keep` | `auto` band-limits MP3-illegal rates (96/192 kHz → 48 kHz); `keep` fails instead |
| `--rate N` | force an MP3-legal sample rate (8000…48000) |
| `--artist/--album/--year/--title` | ID3 tags (artist/title guessed from `01 - Artist - Song.wav`) |
| `--allow-surround` | fold >2 channel WAVs down to stereo (otherwise refused) |
| `-j N` | files converted in parallel (default 4) |
| `-r` | recurse into subfolders |
| `--overwrite` | replace existing MP3s (default: skip) |
| `--no-tag` / `--no-verify` / `--quiet` | skip tags / output verification / progress |

### Input support

PCM 8/16/24/32-bit, IEEE float, WAVE_FORMAT_EXTENSIBLE, mono or stereo.
Sources wider than 16-bit are TPDF-dithered down before encoding.

### Resampling

Rates MP3 cannot represent (96 kHz, 192 kHz, 176.4 kHz, 352.8 kHz) are band
limited to the target Nyquist with a Kaiser-windowed filter (~118 dB stopband),
each channel filtered independently. Decimation by an integer factor (96k → 48k)
uses a polyphase strided matvec, so 10 minutes of 192 kHz converts in seconds.

### Verification

After encoding, the file is re-scanned frame by frame: bitrate, sample rate,
channel mode, layer/version, and duration are checked against the plan, and a
truncated or corrupt file fails the conversion instead of leaving bad output.
Output is written to `*.part.mp3` first and renamed only on success.

## Tests

```
python tests\test_wav2mp3.py
```

12 sections: header parsing, encoding at exactly 192 kbps, decoded-content
spectral checks, resampler passband/stopband/crosstalk measurements, all WAV
flavours, batch/skip/overwrite behaviour, option matrix, surround and error
handling, verification, and a speed gate.
