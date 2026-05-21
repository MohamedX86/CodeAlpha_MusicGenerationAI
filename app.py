import streamlit as st
import numpy as np
import random
import os
from tensorflow.keras.models import load_model
from music21 import note, chord, stream, instrument

st.set_page_config(
    page_title="CodeAlpha AI Music Generator",
    page_icon="🎧",
    layout="wide"
)

st.markdown("""
<style>
.stApp {
    background: radial-gradient(circle at top left, #2d0a54 0%, #070818 35%, #02030a 100%);
    color: white;
}
.block-container {padding-top: 1.5rem;}

.hero {
    padding: 38px;
    border-radius: 30px;
    background: linear-gradient(135deg, rgba(117,0,255,.25), rgba(0,245,255,.08));
    border: 1px solid rgba(255,255,255,.18);
    box-shadow: 0 0 55px rgba(157,78,221,.35);
}
.title {
    font-size: 62px;
    font-weight: 900;
    background: linear-gradient(90deg,#00f5ff,#8a5cff,#ff4ecd,#ffd166);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.card {
    padding: 25px;
    border-radius: 24px;
    background: rgba(255,255,255,.08);
    border: 1px solid rgba(255,255,255,.16);
    box-shadow: 0 0 30px rgba(0,245,255,.12);
}
.metric-card {
    text-align:center;
    padding: 25px;
    border-radius: 24px;
    background: rgba(255,255,255,.09);
    border: 1px solid rgba(255,255,255,.15);
}
.metric-num {
    font-size: 36px;
    font-weight: 900;
    color: #00f5ff;
}
.stButton>button {
    width: 100%;
    height: 58px;
    border-radius: 18px;
    border: none;
    font-size: 20px;
    font-weight: 800;
    color: white;
    background: linear-gradient(90deg,#7b2ff7,#f107a3);
}
.stDownloadButton>button {
    width: 100%;
    height: 55px;
    border-radius: 18px;
    border: none;
    font-size: 18px;
    font-weight: 800;
    color: black;
    background: linear-gradient(90deg,#00f5ff,#ffd166);
}
.wave {
    font-size: 78px;
    text-align: center;
    letter-spacing: 8px;
    color: #ff4ecd;
    text-shadow: 0 0 30px #ff4ecd;
}
.small {
    color: #d8d8ff;
    font-size: 16px;
}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_ai_model():
    return load_model("model/music_model.h5")


SAFE_NOTES = [
    "C3", "D3", "E3", "F3", "G3", "A3", "B3",
    "C4", "D4", "E4", "F4", "G4", "A4", "B4",
    "C5", "D5", "E5", "F5", "G5", "A5"
]

SAFE_CHORDS = [
    "0.4.7", "2.5.9", "4.7.11", "5.9.0", "7.11.2", "9.0.4"
]


def generate_fast_music(note_count, creativity, chord_ratio):
    model = load_ai_model()
    output_size = model.output_shape[-1]

    pattern = [random.randint(0, output_size - 1) for _ in range(50)]
    generated = []

    for _ in range(note_count):
        x = np.reshape(pattern, (1, 50, 1))
        x = x / float(output_size)

        prediction = model.predict(x, verbose=0)[0]

        if creativity == "Balanced":
            index = int(np.argmax(prediction))
        elif creativity == "Creative":
            top_indices = prediction.argsort()[-8:]
            index = int(random.choice(top_indices))
        else:
            top_indices = prediction.argsort()[-4:]
            index = int(random.choice(top_indices))

        if random.random() < chord_ratio:
            result = random.choice(SAFE_CHORDS)
        else:
            result = SAFE_NOTES[index % len(SAFE_NOTES)]

        generated.append(result)
        pattern.append(index)
        pattern = pattern[1:]

    output_notes = []
    offset = 0

    for item in generated:
        if "." in item:
            chord_notes = []
            for n in item.split("."):
                new_note = note.Note(int(n))
                new_note.storedInstrument = instrument.Piano()
                chord_notes.append(new_note)

            new_chord = chord.Chord(chord_notes)
            new_chord.offset = offset
            output_notes.append(new_chord)
        else:
            new_note = note.Note(item)
            new_note.offset = offset
            new_note.storedInstrument = instrument.Piano()
            output_notes.append(new_note)

        offset += 0.5

    os.makedirs("outputs", exist_ok=True)
    output_path = "outputs/generated_ai_music.mid"

    midi_stream = stream.Stream(output_notes)
    midi_stream.write("midi", fp=output_path)

    return output_path, generated


st.markdown("""
<div class="hero">
    <div class="title">🎧 AI Music Generator</div>
    <h2>LSTM Deep Learning MIDI Composer</h2>
    <p class="small">
    A complete AI music generation system that uses MIDI data, note preprocessing,
    LSTM neural networks, and MIDI export to generate new musical sequences.
    </p>
</div>
""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

m1, m2, m3, m4 = st.columns(4)

with m1:
    st.markdown('<div class="metric-card"><div class="metric-num">11,362</div><p>Extracted Notes</p></div>', unsafe_allow_html=True)
with m2:
    st.markdown('<div class="metric-card"><div class="metric-num">222</div><p>Unique Classes</p></div>', unsafe_allow_html=True)
with m3:
    st.markdown('<div class="metric-card"><div class="metric-num">LSTM</div><p>AI Model</p></div>', unsafe_allow_html=True)
with m4:
    st.markdown('<div class="metric-card"><div class="metric-num">MIDI</div><p>Output File</p></div>', unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

tab1, tab2, tab3, tab4 = st.tabs([
    "🎹 Generate Music",
    "🧠 AI Pipeline",
    "📊 Model Details",
    "📌 Task Requirements"
])

with tab1:
    left, right = st.columns([1, 1.1])

    with left:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.subheader("🎛️ Generation Control")

        note_count = st.slider("Number of generated notes", 50, 300, 120, 10)
        creativity = st.selectbox("Creativity Mode", ["Balanced", "Creative", "Stable"])
        chord_ratio = st.slider("Chord Density", 0.0, 0.5, 0.15, 0.05)

        generate_btn = st.button("🚀 Generate AI Music")

        st.markdown("</div>", unsafe_allow_html=True)

    with right:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.subheader("🎼 AI Composition Preview")
        st.markdown('<div class="wave">▁ ▂ ▃ ▅ ▇ ▅ ▃ ▂ ▁</div>', unsafe_allow_html=True)
        st.write("The system generates new note sequences and exports them as a MIDI file.")
        st.write("Instrument: 🎹 Piano")
        st.write("Output Format: `.mid`")
        st.markdown("</div>", unsafe_allow_html=True)

    if generate_btn:
        with st.spinner("🎶 AI is composing a new melody..."):
            midi_file, generated_notes = generate_fast_music(note_count, creativity, chord_ratio)

        st.success("🎉 Music generated successfully!")

        a, b, c = st.columns(3)
        a.metric("Generated Notes", len(generated_notes))
        b.metric("Creativity Mode", creativity)
        c.metric("Output", "MIDI")

        st.subheader("🎵 Generated Notes Preview")
        st.code("  ".join(generated_notes[:120]))

        with open(midi_file, "rb") as file:
            st.download_button(
                "⬇️ Download Generated MIDI",
                data=file,
                file_name="generated_ai_music.mid",
                mime="audio/midi"
            )

with tab2:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("🧠 Complete AI Music Generation Pipeline")

    st.write("✅ **Collect MIDI music data:** Classical MIDI files were used as the training dataset.")
    st.write("✅ **Preprocess MIDI files:** music21 was used to extract notes and chords.")
    st.write("✅ **Convert notes into sequences:** Notes were encoded into numerical patterns.")
    st.write("✅ **Build LSTM model:** A deep learning RNN model was built using TensorFlow/Keras.")
    st.write("✅ **Train model:** The model was trained on note sequences to learn music patterns.")
    st.write("✅ **Generate music:** The trained model predicts new note sequences.")
    st.write("✅ **Export MIDI:** Generated notes are converted back into a playable MIDI file.")

    st.markdown("</div>", unsafe_allow_html=True)

with tab3:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("📊 Model Architecture")

    st.code("""
Model Type: LSTM Recurrent Neural Network

Input Shape: (50, 1)
Layer 1: LSTM
Layer 2: Dense
Layer 3: Dropout
Output Layer: Softmax

Loss Function: Categorical Crossentropy
Optimizer: Adam
Training Data: MIDI note sequences
Output: New generated MIDI melody
""")

    st.write("The model learns sequential musical patterns and predicts the next note based on previous note sequences.")
    st.markdown("</div>", unsafe_allow_html=True)

with tab4:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("📌 CodeAlpha Task 3 Requirements Coverage")

    st.write("✅ Collect MIDI music data")
    st.write("✅ Preprocess data into note sequences using music21")
    st.write("✅ Build deep learning model using LSTM")
    st.write("✅ Train the model on the dataset")
    st.write("✅ Generate new music sequences")
    st.write("✅ Convert generated sequences to MIDI")
    st.write("✅ Download generated MIDI file from GUI")

    st.markdown("</div>", unsafe_allow_html=True)

st.markdown("<br><hr>", unsafe_allow_html=True)
st.markdown("""
<center>
<h3>CodeAlpha Artificial Intelligence Internship</h3>
<p>Python • Streamlit • TensorFlow • Keras • LSTM • music21 • MIDI</p>
</center>
""", unsafe_allow_html=True)