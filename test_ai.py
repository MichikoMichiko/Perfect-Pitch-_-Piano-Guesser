from basic_pitch.inference import predict
from basic_pitch import ICASSP_2022_MODEL_PATH

# 1. Provide the path to a recorded piano audio file (e.g., .wav or .mp3)
audio_file_path = "my_piano_recording.wav"

# 2. Run the offline neural network prediction model
model_output, midi_data, note_events = predict(audio_file_path)

# 3. Display the clean transcribed notes (ignoring speech and background noise)
print("--- AI Detected Piano Notes ---")
NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

for start_time, end_time, pitch_midi, amplitude, pitch_bend in note_events:
    note_name = NOTE_NAMES[int(pitch_midi) % 12]
    octave = (int(pitch_midi) // 12) - 1
    print(f"Note: {note_name}{octave} | Start: {start_time:.2f}s | End: {end_time:.2f}s | Confidence: {amplitude:.2f}")