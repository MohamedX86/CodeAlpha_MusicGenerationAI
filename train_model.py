from music21 import converter, instrument, note, chord
import glob

notes = []

# قراءة ملفات MIDI
for file in glob.glob("archive/**/*.mid", recursive=True):

    print(f"Reading file: {file}")

    midi = converter.parse(file)

    parts = instrument.partitionByInstrument(midi)

    if parts:
        notes_to_parse = parts.parts[0].recurse()
    else:
        notes_to_parse = midi.flat.notes

    # استخراج النوتات
    for element in notes_to_parse:

        if isinstance(element, note.Note):
            notes.append(str(element.pitch))

        elif isinstance(element, chord.Chord):
            notes.append('.'.join(str(n) for n in element.normalOrder))

# عرض النتائج
print("\nTotal Notes Extracted:", len(notes))

print("\nFirst 50 Notes:")
print(notes[:50])

import numpy as np
from tensorflow.keras.utils import to_categorical

# تحويل النوتات لقيم رقمية
pitchnames = sorted(set(item for item in notes))

note_to_int = dict((note, number) for number, note in enumerate(pitchnames))

sequence_length = 50

network_input = []
network_output = []

# تجهيز الـ sequences
for i in range(0, len(notes) - sequence_length):

    sequence_in = notes[i:i + sequence_length]
    sequence_out = notes[i + sequence_length]

    network_input.append([note_to_int[char] for char in sequence_in])

    network_output.append(note_to_int[sequence_out])

n_patterns = len(network_input)

print("\nTotal Patterns:", n_patterns)

# Reshape Input
network_input = np.reshape(
    network_input,
    (n_patterns, sequence_length, 1)
)

# Normalize
network_input = network_input / float(len(pitchnames))

# One-hot encode output
network_output = to_categorical(network_output)

print("\nInput Shape:", network_input.shape)
print("Output Shape:", network_output.shape)

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, LSTM

# بناء موديل LSTM
model = Sequential()

model.add(
    LSTM(
        256,
        input_shape=(network_input.shape[1], network_input.shape[2]),
        return_sequences=True
    )
)

model.add(Dropout(0.3))

model.add(LSTM(256))

model.add(Dense(128, activation='relu'))

model.add(Dropout(0.3))

model.add(Dense(network_output.shape[1], activation='softmax'))

# Compile
model.compile(
    loss='categorical_crossentropy',
    optimizer='adam'
)

# عرض معلومات الموديل
model.summary()

# تدريب الموديل
history = model.fit(
    network_input,
    network_output,
    epochs=10,
    batch_size=64
)

# حفظ الموديل
model.save("model/music_model.h5")

print("\nModel Trained and Saved Successfully!")