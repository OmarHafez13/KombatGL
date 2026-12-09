"""audio.py - Zero-Dependency Procedural Arcade Audio & MK Music Engine.

Uses ONLY Python standard library (`wave`, `ctypes`, `threading`, `queue`) + `numpy`:
  1. Synthesizes crisp 16-bit 44.1kHz `.wav` arcade sound effects and a looping
     dark Mortal Kombat-style 125 BPM synth/taiko soundtrack into `resources/audio/`.
  2. Streams background music + up to 6 simultaneous overlapping SFX channels
     via Windows' built-in Multimedia API (`winmm.dll` `mciSendStringW`) on a
     dedicated background thread so the OpenGL render loop never drops a frame!
"""
import ctypes
import math
import os
import queue
import subprocess
import sys
import tempfile
import threading
import wave

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
AUDIO_DIR = os.path.join(HERE, "resources", "audio")
SAMPLE_RATE = 44100


# ===========================================================================
# 1. Pure-NumPy Waveform Synthesizer (Generates .wav Assets Once)
# ===========================================================================
def _write_wav(filename: str, samples: np.ndarray):
    os.makedirs(AUDIO_DIR, exist_ok=True)
    clipped = np.clip(samples, -1.0, 1.0)
    pcm16 = (clipped * 32767.0).astype(np.int16)
    path = os.path.join(AUDIO_DIR, filename)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(pcm16.tobytes())


def _env(n: int, attack: float = 0.005, decay: float = 1.0) -> np.ndarray:
    t = np.linspace(0.0, 1.0, n, endpoint=False)
    att = np.clip(t / max(attack, 1e-4), 0.0, 1.0)
    return att * np.exp(-decay * t)


def generate_all_audio():
    os.makedirs(AUDIO_DIR, exist_ok=True)
    rng = np.random.default_rng(1992)  # 1992: Mortal Kombat arcade release year!

    # 1. Menu UI Tick & Confirm Gong
    t = np.linspace(0, 0.055, int(SAMPLE_RATE * 0.055), endpoint=False)
    _write_wav("menu_move.wav", 0.35 * np.sin(2 * np.pi * 680 * t) * np.exp(-45 * t))

    t = np.linspace(0, 0.42, int(SAMPLE_RATE * 0.42), endpoint=False)
    gong = (
        0.45 * np.sin(2 * np.pi * 220 * t)
        + 0.30 * np.sin(2 * np.pi * 330 * t)
        + 0.20 * np.sin(2 * np.pi * 554 * t)
    ) * np.exp(-6.5 * t)
    _write_wav("menu_select.wav", gong)

    # 2. Martial-Arts Air Whoosh (Pitch-swept filtered noise)
    n = int(SAMPLE_RATE * 0.16)
    t = np.linspace(0, 0.16, n, endpoint=False)
    noise = rng.normal(0, 1.0, n)
    # Moving-average lowpass + resonant sweep
    kernel = np.ones(14) / 14.0
    smooth_noise = np.convolve(noise, kernel, mode="same")
    sweep = np.sin(2 * np.pi * (320 - 190 * (t / 0.16)) * t)
    _write_wav("whoosh.wav", 0.55 * (smooth_noise * 0.8 + 0.25 * sweep) * np.sin(np.pi * t / 0.16))

    # 3. Light Hit & Heavy Uppercut Impact
    n = int(SAMPLE_RATE * 0.18)
    t = np.linspace(0, 0.18, n, endpoint=False)
    punch_sub = np.sin(2 * np.pi * (150 * np.exp(-18 * t) + 45) * t) * np.exp(-14 * t)
    snap = rng.normal(0, 1.0, n) * np.exp(-42 * t)
    _write_wav("hit_light.wav", 0.72 * (0.75 * punch_sub + 0.45 * snap))

    n = int(SAMPLE_RATE * 0.34)
    t = np.linspace(0, 0.34, n, endpoint=False)
    boom = np.sin(2 * np.pi * (190 * np.exp(-14 * t) + 38) * t) * np.exp(-8.5 * t)
    crunch = np.tanh(rng.normal(0, 1.8, n) * np.exp(-22 * t))
    _write_wav("hit_heavy.wav", 0.88 * (0.78 * boom + 0.48 * crunch))

    # 4. Metallic Block Clang
    n = int(SAMPLE_RATE * 0.20)
    t = np.linspace(0, 0.20, n, endpoint=False)
    clang = (
        0.45 * np.sin(2 * np.pi * 880 * t)
        + 0.35 * np.sin(2 * np.pi * 1345 * t)
        + 0.25 * np.sin(2 * np.pi * 2110 * t)
    ) * np.exp(-18 * t)
    _write_wav("block.wav", 0.60 * clang)

    # 5. Scorpion Hellfire Blast
    n = int(SAMPLE_RATE * 0.38)
    t = np.linspace(0, 0.38, n, endpoint=False)
    roar = np.convolve(rng.normal(0, 1.2, n), np.ones(22) / 22.0, mode="same")
    flame_tone = np.sin(2 * np.pi * (240 * np.exp(-5 * t) + 65) * t)
    _write_wav("fireball.wav", 0.78 * (0.75 * roar + 0.40 * flame_tone) * _env(n, 0.03, 4.2))

    # 6. Sub-Zero Ice Freeze Crystal Shatter
    n = int(SAMPLE_RATE * 0.42)
    t = np.linspace(0, 0.42, n, endpoint=False)
    chimes = (
        0.35 * np.sin(2 * np.pi * 1760 * t)
        + 0.30 * np.sin(2 * np.pi * 2637 * t)
        + 0.25 * np.sin(2 * np.pi * 3520 * t)
        + 0.25 * rng.normal(0, 0.6, n) * np.exp(-16 * t)
    ) * np.exp(-6.5 * t)
    _write_wav("iceball.wav", 0.72 * chimes)

    # 7. Reptile Acid Spit & Ermac Telekinetic Slam
    n = int(SAMPLE_RATE * 0.34)
    t = np.linspace(0, 0.34, n, endpoint=False)
    sizzle = rng.normal(0, 0.8, n) * (0.5 + 0.5 * np.sin(2 * np.pi * 38 * t)) * np.exp(-6.0 * t)
    acid_fm = 0.45 * np.sin(2 * np.pi * (420 + 180 * np.sin(2 * np.pi * 26 * t)) * t) * np.exp(-7.0 * t)
    _write_wav("acid.wav", 0.72 * (sizzle + acid_fm))

    n = int(SAMPLE_RATE * 0.48)
    t = np.linspace(0, 0.48, n, endpoint=False)
    tk = (
        0.55 * np.sin(2 * np.pi * (110 + 45 * np.sin(2 * np.pi * 14 * t)) * t)
        + 0.35 * np.sin(2 * np.pi * 220 * t)
    ) * _env(n, 0.04, 3.8)
    _write_wav("telekinesis.wav", 0.80 * tk)

    # 7b. Raiden Sky Thunderbolt & High-Voltage Plasma Crack!
    n = int(SAMPLE_RATE * 0.62)
    t = np.linspace(0, 0.62, n, endpoint=False)
    snap_arc = np.tanh(rng.normal(0, 2.2, n) * np.exp(-52.0 * t))
    zap_arc = 0.42 * np.sin(2 * np.pi * (880 + 540 * np.sin(2 * np.pi * 68 * t)) * t) * np.exp(-11.0 * t)
    rumble = np.convolve(rng.normal(0, 1.4, n), np.ones(32) / 32.0, mode="same") * _env(n, 0.015, 3.4)
    sub_th = 0.58 * np.sin(2 * np.pi * (120 * np.exp(-7.0 * t) + 42) * t) * np.exp(-3.8 * t)
    _write_wav("thunderbolt.wav", 0.88 * (0.65 * snap_arc + zap_arc + 0.55 * rumble + sub_th))

    # 8. Scorpion "GET OVER HERE!" Harpoon Spear Launch & Chain Reel
    n = int(SAMPLE_RATE * 0.30)
    t = np.linspace(0, 0.30, n, endpoint=False)
    whip = np.sin(2 * np.pi * (420 + 1100 * np.exp(-18 * t)) * t) * np.exp(-9.0 * t)
    chain = 0.45 * rng.normal(0, 1.0, n) * (0.5 + 0.5 * np.sin(2 * np.pi * 55 * t)) * np.exp(-8.0 * t)
    _write_wav("spear_throw.wav", 0.78 * (whip * 0.65 + chain))

    n = int(SAMPLE_RATE * 0.45)
    t = np.linspace(0, 0.45, n, endpoint=False)
    reel = np.sin(2 * np.pi * (95 + 260 * (t / 0.45)) * t) * _env(n, 0.02, 3.0)
    _write_wav("spear_pull.wav", 0.80 * reel)

    # 9. X-Ray Bone-Breaker Slow-Mo Bass Drop + Double Bone Crack!
    n = int(SAMPLE_RATE * 0.75)
    t = np.linspace(0, 0.75, n, endpoint=False)
    sub_drop = 0.75 * np.sin(2 * np.pi * (135 * np.exp(-3.8 * t) + 32) * t) * np.exp(-2.4 * t)
    crack1 = np.exp(-90 * np.maximum(0, t - 0.04)) * (t >= 0.04) * rng.normal(0, 1.4, n)
    crack2 = np.exp(-85 * np.maximum(0, t - 0.22)) * (t >= 0.22) * rng.normal(0, 1.4, n)
    _write_wav("xray_crunch.wav", 0.92 * (sub_drop + 0.65 * crack1 + 0.60 * crack2))

    # 10. Round Fight Gong & Ominous "FINISH HIM!" Chord
    n = int(SAMPLE_RATE * 0.85)
    t = np.linspace(0, 0.85, n, endpoint=False)
    fgong = (
        0.50 * np.sin(2 * np.pi * 130.8 * t)
        + 0.35 * np.sin(2 * np.pi * 196.0 * t)
        + 0.25 * np.sin(2 * np.pi * 311.1 * t)
        + 0.20 * rng.normal(0, 0.5, n) * np.exp(-15 * t)
    ) * np.exp(-2.8 * t)
    _write_wav("gong_fight.wav", 0.85 * fgong)

    n = int(SAMPLE_RATE * 1.15)
    t = np.linspace(0, 1.15, n, endpoint=False)
    # Dramatic minor/diminished Mortal Kombat brass stinger!
    fh = (
        0.45 * np.sawtooth_approx(t, 110.0) if hasattr(np, "sawtooth_approx") else
        0.45 * np.tanh(2.5 * np.sin(2 * np.pi * 110.0 * t))
        + 0.38 * np.tanh(2.5 * np.sin(2 * np.pi * 130.81 * t))
        + 0.35 * np.tanh(2.5 * np.sin(2 * np.pi * 155.56 * t))
    ) * _env(n, 0.02, 2.2)
    _write_wav("finish_him.wav", 0.85 * fh)

    # 11. Looping Dark Mortal Kombat Synth + Taiko Soundtrack (~7.68s seamless 125 BPM loop!)
    bpm = 125.0
    step_sec = (60.0 / bpm) / 4.0       # 16th-note step = 0.12s
    # Classic driving A-minor martial-arts synth riff (64 sixteenth-notes = 4 bars)
    riff_hz = [
        220.0, 220.0, 261.6, 220.0, 293.7, 220.0, 329.6, 293.7,
        261.6, 261.6, 329.6, 261.6, 349.2, 261.6, 329.6, 293.7,
    ] * 4
    total_steps = len(riff_hz)
    step_samples = int(round(step_sec * SAMPLE_RATE))
    bgm = np.zeros(total_steps * step_samples, dtype=np.float64)

    for idx, freq in enumerate(riff_hz):
        s0 = idx * step_samples
        st_t = np.linspace(0, step_sec, step_samples, endpoint=False)
        # Punchy FM/saw synth lead
        lead = np.tanh(2.2 * np.sin(2 * np.pi * freq * st_t + 0.8 * np.sin(2 * np.pi * freq * 2 * st_t)))
        lead *= np.exp(-9.5 * st_t) * 0.24

        # Driving octave sub-bass on every 8th note
        bass = 0.0
        if idx % 2 == 0:
            bfreq = 55.0 if (idx // 16) % 2 == 0 else 65.4
            bass = 0.34 * np.sin(2 * np.pi * bfreq * st_t) * np.exp(-6.0 * st_t)

        # Taiko Kick on beats (0, 4, 8, 12) + crisp snare/hat on off-beats
        drum = 0.0
        if idx % 4 == 0:
            drum += 0.42 * np.sin(2 * np.pi * (130 * np.exp(-22 * st_t) + 42) * st_t) * np.exp(-12 * st_t)
        if idx % 8 == 4:
            drum += 0.24 * rng.normal(0, 1.0, step_samples) * np.exp(-26 * st_t)
        elif idx % 2 == 1:
            drum += 0.07 * rng.normal(0, 1.0, step_samples) * np.exp(-55 * st_t)

        bgm[s0:s0 + step_samples] = lead + bass + drum

    _write_wav("mk_bgm.wav", bgm * 0.22)
    _ensure_scorpion_voice()


def _ensure_scorpion_voice():
    """Generates `get_over_here.wav` via Windows SAPI + demonic 1992 MK arcade DSP if missing."""
    out_path = os.path.join(AUDIO_DIR, "get_over_here.wav")
    if os.path.exists(out_path):
        return

    raw_tmp = os.path.join(tempfile.gettempdir(), "kombatgl_raw_goh.wav")
    if sys.platform == "win32":
        ps_cmd = (
            "Add-Type -AssemblyName System.Speech; "
            "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
            "$s.SelectVoiceByHints([System.Speech.Synthesis.VoiceGender]::Male); "
            f"$s.Rate = 0; $s.SetOutputToWaveFile('{raw_tmp}'); "
            "$s.Speak('GET! OVER! HERE!'); $s.Dispose()"
        )
        try:
            subprocess.run(["powershell", "-NoProfile", "-Command", ps_cmd], timeout=8, check=False)
        except Exception:
            pass

    if os.path.exists(raw_tmp):
        with wave.open(raw_tmp, "rb") as wf:
            sr = wf.getframerate()
            x = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float64) / 32768.0
        # Auto-segment active spoken words and remove TTS exclamation pauses
        win = max(1, int(sr * 0.02))
        env = np.array([np.max(np.abs(x[i:i + win])) for i in range(0, len(x) - win, win)])
        active = env > 0.025
        words, in_w, start = [], False, 0
        for idx, val in enumerate(active):
            if val and not in_w:
                in_w, start = True, max(0, (idx - 1) * win)
            elif not val and in_w:
                in_w = False
                words.append(x[start:min(len(x), (idx + 2) * win)])
        if in_w:
            words.append(x[start:])
        if words:
            last = words[-1]
            words[-1] = np.interp(np.linspace(0, len(last) - 1, int(len(last) * 1.22)), np.arange(len(last)), last)
            gap = np.zeros(int(0.025 * sr))
            parts = []
            for wi, w_arr in enumerate(words):
                if wi > 0:
                    parts.append(gap)
                parts.append(w_arr * 1.18)
            phrase = np.concatenate(parts)
        else:
            phrase = x

        n_out = int(len(phrase) * (SAMPLE_RATE / sr) / 0.87)
        voice = np.interp(np.linspace(0, len(phrase) - 1, n_out), np.arange(len(phrase)), phrase)
        t = np.arange(n_out) / SAMPLE_RATE
        rasp = voice * (0.82 + 0.24 * np.sin(2 * np.pi * 68.0 * t))
        hpf = np.diff(voice, prepend=voice[0]) * 2.4
        grit = np.round(np.tanh(2.6 * (rasp + 0.55 * hpf)) * 512.0) / 512.0
        pad = int(0.22 * SAMPLE_RATE)
        full = np.zeros(n_out + pad)
        full[:n_out] += grit
        d1, d2 = int(0.072 * SAMPLE_RATE), int(0.145 * SAMPLE_RATE)
        full[d1:d1 + n_out] += 0.34 * grit
        full[d2:d2 + n_out] += 0.16 * grit
        _write_wav("get_over_here.wav", full / max(np.max(np.abs(full)), 1e-6) * 0.97)
        return

    # Pure-NumPy formant fallback if SAPI is unavailable
    t = np.linspace(0, 0.9, int(SAMPLE_RATE * 0.9), endpoint=False)
    roar = np.tanh(3.0 * np.sin(2 * np.pi * 115 * t) * (0.6 + 0.4 * np.sin(2 * np.pi * 55 * t))) * _env(len(t), 0.02, 2.5)
    _write_wav("get_over_here.wav", roar * 0.9)


def _ensure_balanced_yt_bgm(gain: float = 0.18) -> str | None:
    """Attenuates loud 0-dBFS `youtube_bgm.wav` to a comfortable -15 dB background mix (`youtube_bgm_balanced.wav`)."""
    raw_yt = os.path.join(AUDIO_DIR, "youtube_bgm.wav")
    if not os.path.exists(raw_yt):
        return None
    quiet_yt = os.path.join(AUDIO_DIR, "youtube_bgm_balanced.wav")
    if os.path.exists(quiet_yt) and os.path.getmtime(quiet_yt) >= os.path.getmtime(raw_yt):
        return quiet_yt
    try:
        with wave.open(raw_yt, "rb") as src, wave.open(quiet_yt, "wb") as dst:
            params = src.getparams()
            dst.setparams(params)
            if params.sampwidth == 2:
                while True:
                    chunk = src.readframes(65536)
                    if not chunk:
                        break
                    arr = np.frombuffer(chunk, dtype=np.int16)
                    scaled = np.clip(arr.astype(np.float32) * gain, -32768.0, 32767.0).astype(np.int16)
                    dst.writeframes(scaled.tobytes())
            else:
                return raw_yt
        return quiet_yt
    except Exception:
        return raw_yt


def ensure_audio_files():
    needed = ["mk_bgm.wav", "hit_heavy.wav", "spear_throw.wav", "xray_crunch.wav", "get_over_here.wav", "thunderbolt.wav"]
    if not all(os.path.exists(os.path.join(AUDIO_DIR, f)) for f in needed):
        generate_all_audio()
    _ensure_balanced_yt_bgm()


# ===========================================================================
# 2. Non-Blocking Multi-Channel Windows MCI Audio Thread (Independent BGM & SFX Volume)
# ===========================================================================
_VOL_CACHE_DIR = os.path.join(tempfile.gettempdir(), "kombatgl_vol_cache")


def _get_scaled_wav(src_path: str, volume: float) -> str:
    """Returns a cached PCM-scaled copy of `src_path` quantized to 5% volume steps."""
    pct = int(round(max(0.0, min(1.0, volume)) * 20)) * 5
    if pct >= 100:
        return src_path
    os.makedirs(_VOL_CACHE_DIR, exist_ok=True)
    base = os.path.splitext(os.path.basename(src_path))[0]
    out_path = os.path.join(_VOL_CACHE_DIR, f"{base}_v{pct:03d}.wav")
    if os.path.exists(out_path) and os.path.getmtime(out_path) >= os.path.getmtime(src_path):
        return out_path
    try:
        gain = pct / 100.0
        with wave.open(src_path, "rb") as src, wave.open(out_path, "wb") as dst:
            params = src.getparams()
            dst.setparams(params)
            if params.sampwidth == 2:
                while True:
                    chunk = src.readframes(65536)
                    if not chunk:
                        break
                    arr = np.frombuffer(chunk, dtype=np.int16)
                    scaled = np.clip(arr.astype(np.float32) * gain, -32768.0, 32767.0).astype(np.int16)
                    dst.writeframes(scaled.tobytes())
            else:
                return src_path
        return out_path
    except Exception:
        return src_path


class SoundManager:
    """Plays looping BGM + up to 6 simultaneous SFX channels with independent volume sliders."""

    def __init__(self, enabled: bool = True, bgm_volume: float = 0.70, sfx_volume: float = 0.85):
        ensure_audio_files()
        hidden = os.environ.get("KOMBAT_HIDDEN", "") not in ("", "0")
        self.supported = (sys.platform == "win32") and not hidden
        self.muted = not enabled
        self.bgm_volume = max(0.0, min(1.0, float(bgm_volume)))
        self.sfx_volume = max(0.0, min(1.0, float(sfx_volume)))
        self._q: queue.SimpleQueue = queue.SimpleQueue()
        self._sfx_slot = 0

        if self.supported:
            self._thread = threading.Thread(target=self._worker, daemon=True)
            self._thread.start()

    def start_bgm(self):
        if self.supported and not self.muted:
            self._q.put(("BGM_START", ""))

    def toggle_mute(self) -> bool:
        self.muted = not self.muted
        if self.supported:
            self._q.put(("MUTE" if self.muted else "UNMUTE", ""))
        return self.muted

    def set_bgm_volume(self, value: float) -> float:
        new_v = round(max(0.0, min(1.0, float(value))) * 20.0) / 20.0
        if abs(new_v - self.bgm_volume) >= 0.001:
            self.bgm_volume = new_v
            if self.supported:
                self._q.put(("BGM_VOL", str(self.bgm_volume)))
        return self.bgm_volume

    def set_sfx_volume(self, value: float) -> float:
        new_v = round(max(0.0, min(1.0, float(value))) * 20.0) / 20.0
        self.sfx_volume = new_v
        return self.sfx_volume

    def adjust_bgm_volume(self, delta: float) -> float:
        return self.set_bgm_volume(self.bgm_volume + delta)

    def adjust_sfx_volume(self, delta: float) -> float:
        return self.set_sfx_volume(self.sfx_volume + delta)

    def play(self, name: str):
        if not self.supported or self.muted or self.sfx_volume <= 0.001:
            return
        wav_path = os.path.join(AUDIO_DIR, f"{name}.wav")
        if os.path.exists(wav_path):
            self._q.put(("SFX", (wav_path, self.sfx_volume)))

    def shutdown(self):
        if self.supported:
            self._q.put(("QUIT", ""))

    def _worker(self):
        mci = ctypes.windll.winmm.mciSendStringW
        buf = ctypes.create_unicode_buffer(256)

        def cmd(s: str) -> int:
            return mci(s, buf, 255, 0)

        balanced_yt = _ensure_balanced_yt_bgm()
        synth_wav_path = os.path.join(AUDIO_DIR, "mk_bgm.wav")
        base_bgm_path = balanced_yt if (balanced_yt and os.path.exists(balanced_yt)) else synth_wav_path
        bgm_loaded = False
        bgm_is_mpeg = False

        def open_bgm(vol: float, start_pos_ms: int = 0):
            nonlocal bgm_loaded, bgm_is_mpeg
            if not os.path.exists(base_bgm_path):
                return
            cmd("close bgm")
            bgm_loaded = False
            bgm_is_mpeg = False
            if vol <= 0.001:
                return
            # Prefer mpegvideo if supported (instant zero-reload setaudio volume), else scaled waveaudio!
            if cmd(f'open "{base_bgm_path}" type mpegvideo alias bgm') == 0:
                bgm_loaded = True
                bgm_is_mpeg = True
                cmd("set bgm time format milliseconds")
                cmd(f"setaudio bgm volume to {int(round(vol * 1000))}")
            else:
                scaled_path = _get_scaled_wav(base_bgm_path, vol)
                if cmd(f'open "{scaled_path}" type waveaudio alias bgm') == 0:
                    bgm_loaded = True
                    cmd("set bgm time format milliseconds")
            if bgm_loaded and not self.muted:
                cmd(f"play bgm from {max(0, start_pos_ms)}")

        while True:
            try:
                kind, payload = self._q.get(timeout=0.25)
            except queue.Empty:
                if bgm_loaded and not self.muted and self.bgm_volume > 0.001:
                    mci("status bgm mode", buf, 255, 0)
                    if buf.value.lower() == "stopped":
                        cmd("play bgm from 0")
                continue

            if kind == "QUIT":
                cmd("close all")
                break

            elif kind == "BGM_START":
                if not bgm_loaded:
                    open_bgm(self.bgm_volume, 0)
                elif not self.muted and self.bgm_volume > 0.001:
                    cmd("play bgm from 0")

            elif kind == "BGM_VOL":
                vol = float(payload)
                if vol <= 0.001:
                    if bgm_loaded:
                        cmd("stop bgm")
                elif bgm_loaded and bgm_is_mpeg:
                    cmd(f"setaudio bgm volume to {int(round(vol * 1000))}")
                    if not self.muted:
                        mci("status bgm mode", buf, 255, 0)
                        if buf.value.lower() == "stopped":
                            cmd("play bgm from 0")
                else:
                    pos_ms = 0
                    if bgm_loaded:
                        if mci("status bgm position", buf, 255, 0) == 0 and buf.value.isdigit():
                            pos_ms = int(buf.value)
                    open_bgm(vol, pos_ms)

            elif kind == "MUTE":
                if bgm_loaded:
                    cmd("stop bgm")

            elif kind == "UNMUTE":
                if self.bgm_volume > 0.001:
                    if not bgm_loaded:
                        open_bgm(self.bgm_volume, 0)
                    else:
                        cmd("play bgm from 0")

            elif kind == "SFX" and not self.muted:
                wav_path, sfx_vol = payload
                if sfx_vol <= 0.001:
                    continue
                play_path = _get_scaled_wav(wav_path, sfx_vol)
                # Dedicated 'voice' channel so SFX never cut off Scorpion's 'GET OVER HERE!' shout!
                if os.path.basename(wav_path) == "get_over_here.wav":
                    cmd("close voice")
                    cmd(f'open "{play_path}" type waveaudio alias voice')
                    cmd("play voice from 0")
                else:
                    alias = f"sfx{self._sfx_slot}"
                    self._sfx_slot = (self._sfx_slot + 1) % 6
                    cmd(f"close {alias}")
                    cmd(f'open "{play_path}" type waveaudio alias {alias}')
                    cmd(f"play {alias} from 0")
