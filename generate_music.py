import numpy as np
from tensorflow.keras.models import load_model
from music21 import instrument, note, stream
import random
import pickle

# تحميل الموديل
model = load_model("model/music_model.h5")

# قراءة النوتات مرة أخرى
notes = []

from music21 import converter, chord
import glob

for file in glob.glob("archive/**/*.mid", recursive=True):

    midi = converter.parse(file)

    parts = instrument.partitionByInstrument(midi)

    if parts:
        notes_to_parse = parts.parts[0].recurse()
    else:
        notes_to_parse = midi.flat.notes

    for element in notes_to_parse:

        if isinstance(element, note.Note):
            notes.append(str(element.pitch))

        elif isinstance(element, chord.Chord):
            notes.append('.'.join(str(n) for n in element.normalOrder))

# تحويل النوتات لأرقام
pitchnames = sorted(set(item for item in notes))

note_to_int = dict((note, number) for number, note in enumerate(pitchnames))
int_to_note = dict((number, note) for number, note in enumerate(pitchnames))

sequence_length = 50

network_input = []

for i in range(0, len(notes) - sequence_length):
    sequence_in = notes[i:i + sequence_length]
    network_input.append([note_to_int[char] for char in sequence_in])

# اختيار Sequence عشوائي
start = random.randint(0, len(network_input)-1)

pattern = network_input[start]

prediction_output = []

# توليد 100 نوتة جديدة
for note_index in range(100):

    prediction_input = np.reshape(pattern, (1, len(pattern), 1))
    prediction_input = prediction_input / float(len(pitchnames))

    prediction = model.predict(prediction_input, verbose=0)

    index = np.argmax(prediction)

    result = int_to_note[index]

    prediction_output.append(result)

    pattern.append(index)
    pattern = pattern[1:]

# تحويل النوتات لـ MIDI
offset = 0
output_notes = []

for pattern in prediction_output:

    if ('.' in pattern) or pattern.isdigit():

        notes_in_chord = pattern.split('.')
        notes = []

        for current_note in notes_in_chord:
            new_note = note.Note(int(current_note))
            new_note.storedInstrument = instrument.Piano()
            notes.append(new_note)

        new_chord = chord.Chord(notes)
        new_chord.offset = offset
        output_notes.append(new_chord)

    else:

        new_note = note.Note(pattern)
        new_note.offset = offset
        new_note.storedInstrument = instrument.Piano()
        output_notes.append(new_note)

    offset += 0.5

# إنشاء ملف MIDI جديد
midi_stream = stream.Stream(output_notes)

midi_stream.write('midi', fp='outputs/generated_music.mid')

print("Music Generated Successfully!")
print("Saved at: outputs/generated_music.mid")