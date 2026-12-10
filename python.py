import sys
import time
import math
import numpy as np
import pyaudio
import pygame

# --- CONSTANTS & DSP SETUP ---
SAMPLE_RATE = 44100
CHUNK_SIZE = 8192
FFT_SIZE = 8192

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

CHORD_PROFILES = [
    {"name": "Major", "mask": [1, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0], "intervals": ["Root (1)", "Major 3rd (3)", "Perfect 5th (5)"]},
    {"name": "Minor", "mask": [1, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0], "intervals": ["Root (1)", "Minor 3rd (b3)", "Perfect 5th (5)"]},
    {"name": "Diminished", "mask": [1, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0], "intervals": ["Root (1)", "Minor 3rd (b3)", "Diminished 5th (b5)"]},
    {"name": "Augmented", "mask": [1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0], "intervals": ["Root (1)", "Major 3rd (3)", "Augmented 5th (#5)"]},
    {"name": "Maj7", "mask": [1, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 1], "intervals": ["Root (1)", "Major 3rd (3)", "Perfect 5th (5)", "Major 7th (7)"]},
    {"name": "m7", "mask": [1, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 0], "intervals": ["Root (1)", "Minor 3rd (b3)", "Perfect 5th (5)", "Minor 7th (b7)"]},
    {"name": "7 (Dominant)", "mask": [1, 0, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0], "intervals": ["Root (1)", "Major 3rd (3)", "Perfect 5th (5)", "Minor 7th (b7)"]},
    {"name": "Sus4", "mask": [1, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0], "intervals": ["Root (1)", "Perfect 4th (4)", "Perfect 5th (5)"]},
    {"name": "Sus2", "mask": [1, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0], "intervals": ["Root (1)", "Major 2nd (2)", "Perfect 5th (5)"]}
]

# --- DIGITAL BIQUAD & COMPRESSOR CLASSES ---
class BiquadFilter:
    def __init__(self, ftype, cutoff, sample_rate, q=0.707):
        w0 = 2 * math.pi * cutoff / sample_rate
        alpha = math.sin(w0) / (2 * q)
        cos_w0 = math.cos(w0)
        
        if ftype == 'highpass':
            b0 = (1 + cos_w0) / 2
            b1 = -(1 + cos_w0)
            b2 = (1 + cos_w0) / 2
            a0 = 1 + alpha
            a1 = -2 * cos_w0
            a2 = 1 - alpha
        elif ftype == 'lowpass':
            b0 = (1 - cos_w0) / 2
            b1 = 1 - cos_w0
            b2 = (1 - cos_w0) / 2
            a0 = 1 + alpha
            a1 = -2 * cos_w0
            a2 = 1 - alpha
        else:
            raise ValueError("Unsupported filter type")
            
        self.b0 = b0 / a0
        self.b1 = b1 / a0
        self.b2 = b2 / a0
        self.a1 = a1 / a0
        self.a2 = a2 / a0
        self.x1 = 0.0
        self.x2 = 0.0
        self.y1 = 0.0
        self.y2 = 0.0

    def process(self, data):
        out = np.zeros_like(data)
        for i in range(len(data)):
            x = data[i]
            y = self.b0 * x + self.b1 * self.x1 + self.b2 * self.x2 - self.a1 * self.y1 - self.a2 * self.y2
            self.x2 = self.x1
            self.x1 = x
            self.y2 = self.y1
            self.y1 = y
            out[i] = y
        return out

def apply_compression_and_gain(signal, threshold=0.08, ratio=4.0, make_up_gain=2.5):
    abs_sig = np.abs(signal)
    compressed = np.where(abs_sig > threshold, threshold + (abs_sig - threshold) / ratio, abs_sig)
    compressed = np.sign(signal) * compressed
    return compressed * make_up_gain

# --- HELPER FUNCTIONS ---
def freq_to_spn(freq):
    if freq < 27.5 or freq > 4186.0:
        return None
    midi = 12 * math.log2(freq / 440.0) + 69
    round_midi = round(midi)
    note_name = NOTE_NAMES[(round_midi % 12 + 12) % 12]
    octave = (round_midi // 12) - 1
    return {
        "spn": f"{note_name}{octave}",
        "note_name": note_name,
        "octave": octave,
        "midi": round_midi,
        "freq": freq
    }

def get_fundamental_pitch(signal, sample_rate):
    rms = np.sqrt(np.mean(signal**2))
    if rms < 0.012:  # Relaxed threshold to catch normal note strikes
        return -1

    half_len = len(signal) // 2
    nsdf = np.zeros(half_len)
    for tau in range(half_len):
        acf = np.sum(signal[:half_len] * signal[tau:tau + half_len])
        m = np.sum(signal[:half_len]**2) + np.sum(signal[tau:tau + half_len]**2)
        nsdf[tau] = (2 * acf) / (m + 1e-6)

    max_pos = -1
    for tau in range(1, half_len - 1):
        if nsdf[tau] > nsdf[tau - 1] and nsdf[tau] >= nsdf[tau + 1]:
            if nsdf[tau] > 0.82:  # Relaxed correlation for accurate tracking
                max_pos = tau
                break

    if max_pos == -1:
        return -1

    x1, x2, x3 = nsdf[max_pos - 1], nsdf[max_pos], nsdf[max_pos + 1]
    delta = (x3 - x1) / (2 * (2 * x2 - x1 - x3) + 1e-6)
    return sample_rate / (max_pos + delta)

def analyze_polyphony(fft_data, noise_gate_db):
    """Detect note peaks and match their pitch classes against chord templates."""
    bin_width = SAMPLE_RATE / FFT_SIZE
    magnitude_db = 20 * np.log10(np.abs(fft_data) + 1e-6)
    max_db = float(np.max(magnitude_db))
    if max_db < noise_gate_db:
        return None

    raw_peaks = []
    prominence_gate = max_db - 18.0
    for i in range(3, len(magnitude_db) // 2 - 3):
        val = magnitude_db[i]
        local_avg = np.mean([magnitude_db[i-2], magnitude_db[i-1],
                             magnitude_db[i+1], magnitude_db[i+2]])
        if val <= noise_gate_db or val <= prominence_gate or val <= local_avg + 3.0:
            continue
        if val < magnitude_db[i-1] or val < magnitude_db[i+1]:
            continue

        # Parabolic interpolation reduces FFT-bin pitch quantization error.
        left, center, right = magnitude_db[i-1], val, magnitude_db[i+1]
        denom = left - 2.0 * center + right
        offset = 0.5 * (left - right) / denom if abs(denom) > 1e-9 else 0.0
        offset = float(np.clip(offset, -0.5, 0.5))
        freq = (i + offset) * bin_width
        spn_info = freq_to_spn(freq)
        if spn_info:
            raw_peaks.append({**spn_info, "db": float(val)})

    if not raw_peaks:
        return None
    raw_peaks.sort(key=lambda item: item["db"], reverse=True)

    fundamentals = []
    for peak in raw_peaks:
        harmonic = any(
            (ratio := peak["freq"] / note["freq"]) >= 1.95
            and abs(ratio - round(ratio)) <= max(0.035, 0.015 * ratio)
            for note in fundamentals
        )
        if not harmonic:
            fundamentals.append(peak)

    if not fundamentals:
        return None
    peak_db = fundamentals[0]["db"]
    valid = [n for n in fundamentals if peak_db - n["db"] < 18.0]
    notes = sorted({n["spn"] for n in valid})
    classes = {n["midi"] % 12 for n in valid}
    chroma = np.zeros(12, dtype=float)
    for note in valid:
        chroma[note["midi"] % 12] += 10 ** (note["db"] / 20.0)

    if len(classes) < 3:
        return {"chord": "--", "notes": notes, "full_data": valid, "profile": None}

    total = float(np.sum(chroma))
    best_score, best_chord, matched = -1.0, "--", None
    if total > 0:
        for root in range(12):
            for profile in CHORD_PROFILES:
                members = [((root + i) % 12) for i, flag in enumerate(profile["mask"]) if flag]
                inside = float(sum(chroma[n] for n in members))
                present = sum(chroma[n] > 0 for n in members)
                # Reward energy in expected chord tones and coverage of the template;
                # unrelated detected notes lower the score.
                score = (inside / total) * (present / len(members))
                if score > best_score:
                    best_score = score
                    best_chord = f"{NOTE_NAMES[root]} {profile['name']}"
                    matched = profile

    accepted = best_score >= 0.68
    return {"chord": best_chord if accepted else "--", "notes": notes,
            "full_data": valid, "profile": matched if accepted else None}
