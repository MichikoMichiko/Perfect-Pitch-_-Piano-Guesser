# Piano Notes and Chords Detector — Data Sheet

## 1. Purpose

This project captures piano audio, removes unwanted frequency content, estimates individual pitches, and compares the detected pitch classes with a library of chord patterns. The browser version runs through the Web Audio API; the desktop version uses PyAudio, NumPy, and Pygame. `test_ai.py` is a separate offline transcription experiment using Spotify Basic Pitch and is not connected to either live detector.

## 2. Data communication path

**Sound → microphone → audio samples → filters → FFT spectrum → peak frequencies → note names → chord template → display**

1. A piano string vibrates and produces an analog pressure wave.
2. The microphone converts pressure into an analog electrical signal. The audio interface samples that signal into digital amplitude values at regular time intervals. The desktop program requests mono float samples at 44,100 samples/second in blocks of 8,192 samples. The browser requests microphone access and receives blocks through Web Audio.
3. The high-pass and low-pass filters operate on the samples. Compression/gain then reduces large peaks and raises the level for analysis/playback.
4. A window function reduces edge discontinuities before the Fourier transform. The FFT represents the block as frequency-bin magnitudes.
5. Peak selection finds strong local maxima, converts each frequency to a MIDI pitch/note, and removes likely overtones.
6. The remaining pitches are grouped into 12 pitch classes (C through B), compared with chord templates, and shown in the interface.

The microphone-to-computer link is a sequence of sampled amplitude numbers; the UI receives derived values rather than sending audio to a network service. The live browser page needs microphone permission. `test_ai.py` instead reads a named local audio file.

## 3. Sampling and frequency resolution

For sample rate `Fs` samples/second and block length `N` samples:

- Block duration: `T = N / Fs` seconds.
- FFT-bin spacing: `Δf = Fs / N` Hz.
- Bin `k` represents approximately `f[k] = k × Fs / N` Hz.

At 44,100 Hz and 8,192 samples, one block is about 0.186 s and the bins are about 5.38 Hz apart. The browser uses a 4,096-point analyser FFT, so its frequency precision depends on the browser audio context sample rate. Longer blocks improve frequency spacing but make updates slower.

## 4. Filters and level processing

### Biquad high-pass and low-pass

The desktop code implements second-order (biquad) Butterworth-style low-pass/high-pass filters with quality factor `Q = 0.707`. For cutoff `fc`:

- `ω0 = 2πfc/Fs`
- `α = sin(ω0)/(2Q)`
- `c = cos(ω0)`

Low-pass coefficients before normalization are `b0=(1−c)/2`, `b1=1−c`, `b2=(1−c)/2`; high-pass coefficients are `b0=(1+c)/2`, `b1=−(1+c)`, `b2=(1+c)/2`. Both use `a0=1+α`, `a1=−2c`, `a2=1−α`. Divide every coefficient by `a0`, then apply the difference equation:

`y[n] = b0x[n] + b1x[n−1] + b2x[n−2] − a1y[n−1] − a2y[n−2]`

The desktop settings are 35 Hz high-pass and 4,500 Hz low-pass. Both browser pages use Web Audio high-pass at 20 Hz and low-pass at 5,000 Hz. High-pass removes DC/low rumble; low-pass reduces high-frequency hiss. These filters also attenuate real piano content outside their pass range.

### Compressor and make-up gain (desktop)

Let `a=|x|`, threshold `t=0.08`, ratio `r=4`, and make-up gain `g=2.5`:

`a' = a` if `a ≤ t`; otherwise `a' = t + (a−t)/r`.

Output is `y = sign(x) × a' × g`. Above the threshold, amplitude increases more slowly, reducing peaks. This is amplitude-domain compression, not a frequency filter; it can change the spectral balance slightly. The browser uses a Web Audio dynamics compressor (`threshold=−32 dB`, `knee=8 dB`, `ratio=6:1`, `attack=2 ms`, `release=150 ms`) followed by linear gain `3.0`; its envelope behavior is implemented by the browser audio engine rather than the desktop piecewise formula.

### Hann window

The desktop code multiplies samples by a Hann window before its FFT, approximately `w[n]=0.5(1−cos(2πn/(N−1)))`. This tapers block edges to reduce spectral leakage (energy smeared into nearby bins). It also lowers total magnitude, so thresholds depend on the window and FFT implementation. The browser `AnalyserNode` computes the spectrum internally; the page does not explicitly apply a Hann window.

## 5. Frequency, pitch, and note formulas

### FFT magnitude and decibels

For complex FFT value `X[k]`, the code uses `M[k]=|X[k]|` and `dB[k]=20log10(M[k]+ε)`, where `ε` prevents `log10(0)`. A 20-log factor is used for amplitude ratios. The browser analyser supplies dB values directly.

### Peak selection and interpolation

A candidate must exceed the noise gate and a prominence threshold, be a local maximum, and stand above the nearby-bin average. The revised detectors estimate a fractional bin offset from the neighboring magnitudes:

`δ = 0.5(L−R)/(L−2C+R)`, clipped to `[-0.5, 0.5]`.

Here `L,C,R` are the left, center, and right dB magnitudes. Estimated frequency is `(k+δ)Fs/N`. Interpolation helps with bin quantization; it cannot fix a weak, masked, or incorrectly selected peak.

### Frequency to equal-tempered note

`m = 69 + 12log2(f/440)` converts frequency `f` to MIDI pitch, where MIDI 69 is A4=440 Hz. Round `m` to the nearest semitone. The remainder modulo 12 maps to the note name; octave is `floor(m/12)−1`. The program accepts approximately 27.5–4,186 Hz (A0–C8).

## 6. Polyphonic pitch and chord recognition

Piano notes contain a fundamental and overtones near integer multiples of the fundamental. Strong peaks are examined from loudest to quietest; a peak close to an integer multiple (ratio at least 1.95) of an already accepted lower peak is treated as a likely harmonic. This prevents one note's octave/upper partial from being counted as another note. The rule is heuristic: real chord notes can overlap with harmonics, and piano strings are not perfectly harmonic.

Peaks more than 18 dB below the strongest accepted peak are excluded. For each retained note, the pitch-class energy weight is approximated by `10^(dB/20)`. Notes in different octaves add to the same pitch class. Chords are considered only when at least three distinct pitch classes remain.

Templates describe interval sets relative to a possible root: major `{0,4,7}`, minor `{0,3,7}`, diminished `{0,3,6}`, augmented `{0,4,8}`, major seventh `{0,4,7,11}`, minor seventh `{0,3,7,10}`, dominant seventh `{0,4,7,10}`, sus4 `{0,5,7}`, and sus2 `{0,2,7}`.

For every root/template, the detector now calculates:

`score = (energy on expected chord tones / total detected pitch-class energy) × (expected chord tones present / number of tones in template)`.

The best score must be at least 0.68. This rewards matching chord tones, penalizes unrelated detected pitches, and penalizes missing chord tones. The chord score and displayed notes now use the same filtered set. These thresholds are practical heuristics, not a guarantee of musical certainty; inversions are recognized by pitch-class content but are displayed in root position.

## 7. Noise gate, hold, and display

The noise gate suppresses analysis when the overall level is below a configured dB threshold. The GUI retains the last accepted chord for a short hold period after the sound fades so that the display does not flicker on every quiet audio block. The chord breakdown shows detected pitches and the matched template's intervals.

## 8. Known limits and use

- Room noise, microphone distance, reverberation, piano timbre, and multiple instruments affect peak detection.
- FFT bin spacing and windowing limit bass-note precision; interpolation improves estimates but cannot recover missing fundamentals.
- The harmonic-removal rule can confuse a real note with another note's overtone.
- The included templates cover common triads and seventh/suspended chords, not every jazz, extended, or altered chord.
- `test_ai.py` expects `my_piano_recording.wav` and the Basic Pitch package/model to be available; it is an offline reference, not the live GUI detector.

## 9. Files in this project

- `python.py`: desktop microphone, filtering, FFT analysis, chord matching, and Pygame interface.
- `calculations.py`: reusable DSP and analysis functions; expects NumPy, `math`, and project constants/templates to be defined by its importing program.
- `datacomm.html` and `index.html`: browser-based microphone detector and interface.
- `test_ai.py`: separate offline transcription example.
