---
title: "Getting the Point of a Video Without Watching It"
date: 2024-06-04
description: "A small Streamlit app that pulls the audio out of a video, transcribes it with Whisper, summarises it with BART and asks Gemini for keynotes."
tags:
  - Python
  - Streamlit
  - AI
  - Video Summarization
  - Google Cloud AI
  - Whisper
  - BART
---

Long videos are annoying when all you want is the five things they actually said. Lectures, webinars, podcasts, whatever. So I wrote a thing that takes a video and gives me back a transcript, a summary, and a list of keynotes.

It's a single Streamlit script. The pipeline is:

1. MoviePy pulls the audio out of the uploaded video.
2. Whisper turns the audio into text.
3. BART summarises the text.
4. Gemini Pro writes keynotes from the text.

## Setup

Usual virtual environment so it doesn't mess with anything else:

```bash
python3 -m venv my_video_env
source my_video_env/bin/activate
```

Then:

```bash
pip install streamlit transformers moviepy gTTS langchain langchain_google_genai pillow requests toml
```

Streamlit is the UI, and it's the reason this is one file instead of a Flask app plus templates. Transformers runs Whisper and BART. MoviePy handles the video. LangChain and `langchain_google_genai` talk to Gemini. `toml` reads the config. gTTS, Pillow and Requests are in there too, even though this script never imports them. It does use `torch`, which isn't in the list, so you'll need that too.

## The API key

Only one this time, for Google Cloud. Sign up at [https://cloud.google.com/](https://cloud.google.com/), enable the AI Platform API, create a service account, get a key.

It goes in a `secrets.toml` in the project folder:

```toml
[google]
api_key = "YOUR_GOOGLE_API_KEY"
```

## The whole app

```python
import streamlit as st
import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline
from transformers import pipeline as transformers_pipeline
from langchain_core.messages import HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from io import BytesIO
from moviepy.editor import VideoFileClip
import os
import toml
import tempfile

# --- Streamlit UI ---
st.title("Video to Keynotes Generator")

# --- Load Configuration ---
config = toml.load("secrets.toml")  # Load the TOML file

# --- File Upload ---
uploaded_file = st.file_uploader("Upload a video file", type=["mp4", "avi", "mov"])
if uploaded_file is not None:
    # --- Video to Audio ---
    video_bytes = uploaded_file.read()

    # Create a temporary file for the video
    with tempfile.NamedTemporaryFile(delete=False) as temp_file:
        temp_file.write(video_bytes)
        temp_file_path = temp_file.name

    video_clip = VideoFileClip(temp_file_path)
    audio_stream = video_clip.audio
    audio_path = "temp_audio.wav"  # Temporary audio file
    audio_stream.write_audiofile(audio_path)

    # --- Audio Transcription ---
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    model_id = "openai/whisper-large-v3"
    
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        model_id, torch_dtype=torch_dtype, low_cpu_mem_usage=True, use_safetensors=True
    )
    model.to(device)
    processor = AutoProcessor.from_pretrained(model_id)
    pipe = pipeline(
        "automatic-speech-recognition",
        model=model,
        tokenizer=processor.tokenizer,
        feature_extractor=processor.feature_extractor,
        max_new_tokens=438,
        chunk_length_s=30,
        batch_size=16,
        return_timestamps=True,
        torch_dtype=torch_dtype,
        device=device,
    )
    
    result = pipe(audio_path)
    transcript = result["text"]

    st.subheader("Transcript")
    st.markdown(f"<pre>{transcript}</pre>", unsafe_allow_html=True)  # Use markdown for better formatting

    # --- Summarization ---
    summarizer = transformers_pipeline("summarization", model="facebook/bart-large-cnn")
    chunk_size = 1000
    max_length = 100  # You can adjust max_length as needed
    min_length = 30

    def summarize_chunks(text):
        """Summarizes text by splitting it into chunks and summarizing each chunk."""
        chunks = [text[i:i+chunk_size] for i in range(0, len(text), chunk_size)]
        summaries = []
        for chunk in chunks:
            summary = summarizer(chunk, max_length=max_length, min_length=min_length, do_sample=False)[0]['summary_text']
            summaries.append(summary)
        return summaries

    summaries = summarize_chunks(transcript)
    combined_summary = "\n\n".join(summaries)

    st.subheader("Summary")
    st.markdown(f"<pre>{combined_summary}</pre>", unsafe_allow_html=True)  # Use markdown for better formatting

    # --- Keynotes Generation (using Gemini) ---
    GOOGLE_API_KEY = config["google"]["api_key"]  # Access the API key from config.toml

    def generate_keynotes_from_chunk(transcript_chunk):
        """Generates keynotes from a single chunk of transcript text."""
        try:
            llm = ChatGoogleGenerativeAI(
                model="gemini-pro",
                google_api_key=GOOGLE_API_KEY,
                max_output_tokens=100)
        except ValueError as e:
            st.error(f"Error initializing Gemini model: {e}")
            return None

        message = HumanMessage(
            content=f"Generate keynotes from the following transcript chunk, also don't use any beautifers like bold, italics, underscore, etc. Keep it plain text:\n\n{transcript_chunk}, also only accept the family friendly parts from the transcript and generate keynotes according to it. skip all unwanted and illegal parts for filtering"
        )
        try:
            response = llm.invoke([message])
            keynotes = response.content
            return keynotes
        except Exception as e:
            st.error(f"Error generating keynotes: {e}")
            return None

    chunk_size = 250
    transcript_chunks = [transcript[i:i+chunk_size] for i in range(0, len(transcript), chunk_size)]

    all_keynotes = []
    for chunk in transcript_chunks:
        keynotes = generate_keynotes_from_chunk(chunk)
        if keynotes:
            all_keynotes.append(keynotes)

    # --- Display Keynotes in a Formatted Way ---
    st.subheader("Keynotes")
    for i, keynotes in enumerate(all_keynotes):
        st.write(keynotes)
        st.write("---")  # Add a separator between keynotes

    # --- Cleanup ---
    os.remove(audio_path)
    os.remove(temp_file_path)  # Delete the temporary file
```

## What each part is doing

The uploader takes mp4, avi or mov. Streamlit hands you bytes, but MoviePy wants a file path, so the bytes get written to a `NamedTemporaryFile` with `delete=False` (otherwise it disappears before MoviePy can open it). MoviePy loads that, grabs the audio track and writes it to `temp_audio.wav`.

Transcription is `openai/whisper-large-v3` through the Hugging Face pipeline. If there's a GPU it runs on `cuda:0` in float16, otherwise CPU in float32. It processes the audio in 30 second chunks, 16 at a time. The transcript gets dumped on the page in a `<pre>` block so it keeps its line breaks.

Summarisation is `facebook/bart-large-cnn`. BART can't take a whole lecture in one go, so I slice the transcript into 1000 character pieces, summarise each one to somewhere between 30 and 100 tokens, and join them with blank lines. It's slicing by characters, not sentences, so a chunk can start or end halfway through a word. Lazy, but simple.

Keynotes come from `gemini-pro`, capped at 100 output tokens. The transcript gets cut again, into 250 character chunks this time, and each chunk goes to Gemini with a prompt asking for plain text keynotes. No bold or italics, because Gemini loves markdown and I wanted plain text. The prompt also tells it to keep only the family friendly parts and skip anything unwanted or illegal, which is my entire content moderation strategy. If Gemini fails to load or throws on a chunk, the error shows up in the UI and that chunk gets skipped instead of killing the whole run.

The keynotes go on the page one chunk at a time with a `---` between them, and then both temp files get deleted.

A couple of things bug me looking back. It creates a fresh Gemini client for every single chunk, which is pointless. And 250 characters is tiny, so a long video means a lot of Gemini calls and a pile of keynotes that repeat each other.

## Running it

Save it as `main.py` and run:

```bash
streamlit run main.py
```

Streamlit opens it in your browser. Upload a video and you get the transcript, then the summary, then the keynotes.

The summary and the keynotes are basically two answers to the same question. BART gives you a squashed version of what was said, Gemini gives you a list. If I touched it again I'd try other models for both steps and see which actually pulls out the right points, then put it on Streamlit Cloud so other people could use it.
