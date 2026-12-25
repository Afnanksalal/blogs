---
title: "Making a TTS Model Talk in Someone Else's Voice"
date: 2024-06-06
description: "A Streamlit app that generates speech with MeloTTS, then uses OpenVoice to copy the tone of a voice from a reference clip you upload."
tags:
  - Python
  - Voice Cloning
  - OpenVoice
  - MeloTTS
  - Text-to-Speech
  - Streamlit
---

The idea: type some text, upload a short clip of someone talking, and get that text back spoken in their voice. Useful if you want narration for a video and don't have a voice actor. Also useful for making your friends say things they never said, which is the part people actually get excited about.

Voice cloning works by learning what a speaker sounds like from recordings of them, then generating new audio that sounds close to the original. I didn't train anything myself. I glued two existing projects together:

- MeloTTS turns text into speech using its own built-in base speakers.
- OpenVoice takes that speech and transfers the "tone colour" of the reference voice onto it.

Streamlit gives it a UI, and pydub handles the audio files.

## Setup

Virtual environment first, because these packages drag in a lot:

```bash
python3 -m venv my_voice_env
```

```bash
source my_voice_env/bin/activate
```

For OpenVoice you need the repo and a checkpoint:

- Code: [https://github.com/myshell-ai/OpenVoice](https://github.com/myshell-ai/OpenVoice)
- Checkpoint: [https://myshell-public-repo-hosting.s3.amazonaws.com/openvoice/checkpoints_v2_0417.zip](https://myshell-public-repo-hosting.s3.amazonaws.com/openvoice/checkpoints_v2_0417.zip)

Extract the checkpoint zip into a folder called `checkpoint` in the project directory.

MeloTTS installs straight from GitHub, and then it needs some language data:

```bash
pip install git+https://github.com/myshell-ai/MeloTTS.git
```

```bash
python -m unidic download
```

## The code

Everything is in `main.py`:

```python
import io
import torch
from openvoice import se_extractor
from openvoice.api import ToneColorConverter
from melo.api import TTS
from pydub import AudioSegment
import streamlit as st
import os
from tempfile import NamedTemporaryFile

# --- OpenVoice Setup ---
ckpt_converter = os.path.join(os.path.expanduser('~'), 'AudioGenerator', 'checkpoint', 'converter')
device = "cuda" if torch.cuda.is_available() else "cpu"

def main():
    # --- Streamlit UI ---
    st.set_page_config(layout="wide", page_title="Text-to-Speech with Tone Transfer")
    st.title("Text-to-Speech with Tone Transfer")

    # Text Input
    text_input = st.text_area("Enter your text:", height=200)

    # Language Selection
    language = st.selectbox("Select Language:", ["EN_NEWEST", "ES", "FR", "ZH", "JP", "KR"])

    # Reference Audio Upload
    uploaded_file = st.file_uploader("Upload Reference Audio (wav or mp3):", type=["wav", "mp3"])

    # --- Audio Generation and Tone Transfer ---
    if st.button("Generate Speech"):
        with st.spinner("Generating audio..."):
            if uploaded_file is not None:
                if not generate_speech(text_input, language, uploaded_file):
                    return
            else:
                st.warning("Please upload a reference audio file.")

def generate_speech(text_input, language, uploaded_file):
    try:
        # Load the tone color converter
        tone_color_converter = ToneColorConverter(os.path.join(ckpt_converter, 'config.json'), device=device)
        tone_color_converter.load_ckpt(os.path.join(ckpt_converter, 'checkpoint.pth'))
    except FileNotFoundError:
        st.error("Error: 'config.json' or 'checkpoint.pth' not found. Please make sure the files exist in the correct location.")
        return False

    try:
        # Read uploaded audio file
        audio_data = uploaded_file.read()
        audio_format = uploaded_file.type.split('/')[1]

        # Convert MP3 to WAV if necessary
        if audio_format == 'mp3':
            audio_segment = AudioSegment.from_mp3(io.BytesIO(audio_data))
            with NamedTemporaryFile(delete=False, suffix='.wav') as temp_wav_file:
                audio_segment.export(temp_wav_file.name, format='wav')
                temp_wav_file_name = temp_wav_file.name
        else:
            with NamedTemporaryFile(delete=False, suffix='.wav') as temp_wav_file:
                temp_wav_file.write(audio_data)
                temp_wav_file_name = temp_wav_file.name

        # Extract target speaker embedding from reference audio
        target_se, audio_name = se_extractor.get_se(temp_wav_file_name, tone_color_converter, vad=False)
    except Exception as e:
        st.error(f"Error extracting speaker embedding from reference audio: {e}")
        return False

    try:
        model = TTS(language=language, device=device)
        speaker_ids = model.hps.data.spk2id
        audio_segments = []

        for speaker_key in speaker_ids.keys():
            speaker_id = speaker_ids[speaker_key]
            speaker_key = speaker_key.lower().replace('_', '-')

            source_se = torch.load(os.path.join(os.path.expanduser('~'), 'AudioGenerator', 'checkpoint', 'base_speakers', 'ses', f'{speaker_key}.pth'), map_location=device)

            # Split text into sentences
            sentences = text_input.split('.')

            for sentence in sentences:
                sentence = sentence.strip()
                if not sentence:
                    continue
                try:
                    # Generate audio in memory (using io.BytesIO)
                    with NamedTemporaryFile(delete=False, suffix='.wav') as temp_audio_file:
                        model.tts_to_file(sentence, speaker_id, temp_audio_file.name, speed=1.0)

                        audio_segment = AudioSegment.from_wav(temp_audio_file.name)

                        # Apply tone color conversion directly
                        with NamedTemporaryFile(delete=False, suffix='.wav') as output_temp_file:
                            tone_color_converter.convert(
                                audio_src_path=temp_audio_file.name,
                                src_se=source_se,
                                tgt_se=target_se,
                                output_path=output_temp_file.name,
                                message="@MyShell"
                            )

                            # Replace the original audio segment with the tone-converted one
                            audio_segment = AudioSegment.from_wav(output_temp_file.name)
                            audio_segments.append(audio_segment)

                except Exception as e:
                    st.error(f"Error during processing: {e}")
                    st.error("Trying to recover...")

            if audio_segments:
                # Merge audio segments for the current speaker
                merged_audio = audio_segments[0]
                for i in range(1, len(audio_segments)):
                    merged_audio += audio_segments[i]

                # Save the merged audio to a NamedTemporaryFile
                with NamedTemporaryFile(delete=False, suffix='.wav') as output_temp_file:
                    merged_audio.export(output_temp_file.name, format="wav")

                    # Download the audio in Streamlit
                    st.download_button(
                        label="Download Audio",
                        data=open(output_temp_file.name, 'rb'),
                        file_name=f"output_v2_{speaker_key}.wav",
                        mime="audio/wav"
                    )

                # Reset audio segments for the next speaker
                audio_segments = []

        st.success("Speech generation complete!")
        return True
    except Exception as e:
        st.error(f"Error during processing: {e}")
        st.error("Trying to recover...")
        return False

if __name__ == "__main__":
    main()
```

## What it's doing

The top of the file points `ckpt_converter` at the converter checkpoint under `~/AudioGenerator/checkpoint/converter` and picks CUDA if there's a GPU, CPU if not.

`main` is just the UI: a text box, a language dropdown (`EN_NEWEST`, `ES`, `FR`, `ZH`, `JP`, `KR`), an uploader that takes WAV or MP3, and a Generate button. Hit the button without uploading a clip and it nags you.

`generate_speech` is where it happens, in three steps.

First it loads OpenVoice's `ToneColorConverter` from `config.json` and `checkpoint.pth`. If those files aren't where it expects, you get an error telling you so instead of a stack trace.

Second, it reads the reference clip. If it's MP3, pydub converts it to WAV, because that's what the extractor gets fed. Then `se_extractor.get_se` pulls out a speaker embedding, which is basically a numeric fingerprint of what that voice sounds like. That's the target.

Third, it loads the MeloTTS model for the chosen language and loops over every base speaker that model has. For each one it loads that speaker's own embedding from `checkpoint/base_speakers/ses/` as the source. The text gets split on full stops, and every sentence goes through two passes: `model.tts_to_file` speaks it in the base speaker's voice, then `tone_color_converter.convert` re-colours that audio from the source embedding to the target one. The converted sentences get glued back together with pydub and you get a download button per base speaker, named `output_v2_<speaker>.wav`.

So you don't get one output, you get one for every base speaker in the language, all pushed toward the reference voice. Wasteful if you only want one file, but it means you can listen to all of them and keep whichever sounds closest.

A few things I'd call out if I were reviewing my own code. Splitting on `.` is crude, so anything with "e.g." or a decimal number gets chopped in odd places. The comment says "Generate audio in memory (using io.BytesIO)" and then the code very much writes temp files. And every temp file is created with `delete=False` and never cleaned up, so they just pile up.

## Running it

```bash
streamlit run main.py
```

Open the address it prints, type your text, pick a language, upload a WAV or MP3 of the voice you want, and hit Generate Speech. Then wait, especially on CPU, because it runs TTS and conversion for every sentence times every base speaker.

Things I'd want to try next: fine-tuning OpenVoice for better quality and tone accuracy, and getting emotion into the output, because right now it copies how someone sounds, not how they feel.
