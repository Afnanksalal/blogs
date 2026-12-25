---
title: "I Made a Video Generator Out of Flask, Stable Diffusion and a Robot Voice"
date: 2024-06-03
description: "Text or an image goes in, three Stable Diffusion frames and a gTTS voiceover come out, glued into a video with MoviePy. All in one Flask app."
tags:
  - Python
  - Flask
  - Google Cloud AI
  - Hugging Face
  - Video Generation
  - Stable Diffusion
---

I wanted to see if I could make a "video generator" with nothing fancy. No video model. Just stuff I could already call from Python.

The idea:

- You give it some text, or you upload an image.
- If it's an image, Gemini Pro Vision tells me what's in it and writes a short description.
- Stable Diffusion makes three images from that description.
- gTTS reads the description out loud.
- MoviePy glues the three images and the audio into an MP4.

Flask holds it all together. That's the whole thing. Calling it a video generator is generous, it's a slideshow with a voiceover, but it does spit out a video file.

## Setup

Virtual environment first, because I don't want this fighting my other Python projects:

```bash
python3 -m venv my_video_env
```

```bash
source my_video_env/bin/activate
```

Then the libraries:

```bash
pip install flask moviepy gTTS langchain langchain_google_genai pillow requests
```

Flask for the web part, MoviePy for the video, gTTS for the voice, LangChain plus `langchain_google_genai` to talk to Gemini, Pillow to open the images, and Requests to hit the Hugging Face API. The code also uses `python-dotenv`, which isn't in that list, so install that too.

## API keys

Two keys. One from Google Cloud ([https://cloud.google.com/](https://cloud.google.com/)), where you enable the AI Platform API and create a service account. One from Hugging Face ([https://huggingface.co/](https://huggingface.co/)), where you grab an API token for the Stable Diffusion model on the [model hub](https://huggingface.co/models).

They go in a `.env` file in the project folder:

```
GOOGLE_API_KEY=YOUR_GOOGLE_API_KEY
HUG_API_KEY=YOUR_HUGGING_FACE_API_KEY
```

And get loaded with:

```python
from dotenv import load_dotenv
load_dotenv() 
```

## The pages

Four HTML templates, all Bootstrap, all with the same header and footer copy-pasted because I didn't bother with Jinja inheritance.

`index.html` is the landing page. Two cards, "Text to Video" and "Image to Video", each with a Proceed button. There's a Font Awesome script tag at the bottom; swap `your-fontawesome-kit-id` for your actual kit ID or the icons won't show.

```html
<!DOCTYPE html>
<html>
<head>
  <title>Video Generator</title>
  <link rel="stylesheet" href="https://stackpath.bootstrapcdn.com/bootstrap/4.5.2/css/bootstrap.min.css">
  <link rel="stylesheet" href="/static/css/style.css">
</head>
<body>
  <header class="container-fluid bg-white py-3">
    <div class="container d-flex justify-content-between align-items-center">
      <h1>Video Generator</h1>
      <nav class="d-flex">
        <a href="/" class="mr-3 text-dark">Get Started</a>
        <a href="#" class="text-dark">Help</a>
      </nav>
    </div>
  </header>
  <main class="container py-5">
    <h3 class="text-center mb-5">Which content would you like to repurpose into videos?</h3>
    <div class="row options">
      <div class="col-md-6 mb-4">
        <div class="option bg-white rounded shadow p-4">
          <div class="icon text-center text-primary mb-3">
            <i class="fas fa-file-alt fa-3x"></i> 
          </div>
          <h4 class="text-center">Text to Video</h4>
          <p class="text-muted text-center">Enter the content and let AI create engaging videos.</p>
          <a href="text-to-video"><button class="btn btn-primary btn-block" >Proceed</button></a>
          <ul class="recommendations list-unstyled mt-3 text-muted">
            <li><i class="fas fa-check-circle mr-2"></i> Educational videos</li>
            <li><i class="fas fa-check-circle mr-2"></i> Coaching videos</li>
            <li><i class="fas fa-check-circle mr-2"></i> Step-by-step guides</li>
          </ul>
        </div>
      </div>
      <div class="col-md-6 mb-4">
        <div class="option bg-white rounded shadow p-4">
          <div class="icon text-center text-primary mb-3">
            <i class="far fa-image fa-3x"></i>
          </div>
          <h4 class="text-center">Image to Video</h4>
          <p class="text-muted text-center">Turn your static images into dynamic video experiences.</p>
          <a href="image-to-video"><button class="btn btn-primary btn-block" >Proceed</button></a>
          <ul class="recommendations list-unstyled mt-3 text-muted">
            <li><i class="fas fa-check-circle mr-2"></i> Marketing and Promotion</li>
            <li><i class="fas fa-check-circle mr-2"></i> Social Proof</li>
            <li><i class="fas fa-check-circle mr-2"></i> Community Engagement</li>
          </ul>
        </div>
      </div>
    </div>
  </main>
  <footer class="container-fluid bg-white py-3 mt-5">
    <div class="container text-center">
      <p class="mb-0">© 2024 Video Generator. All rights reserved.</p>
      <nav class="nav justify-content-center">
        <a href="#" class="nav-link text-muted">Terms of Service</a>
        <a href="#" class="nav-link text-muted">Privacy Policy</a>
        <a href="#" class="nav-link text-muted">Contact Us</a>
      </nav>
    </div>
  </footer>
  <script src="https://kit.fontawesome.com/your-fontawesome-kit-id.js"></script> </body>
</html>
```

Yes, there's a Terms of Service link that goes nowhere. It felt official.

`text-to-video.html` is one textarea called `textInput` that POSTs to `/text-to-video`:

```html
<!DOCTYPE html>
<html>
<head>
  <title>Video Generator</title>
  <link rel="stylesheet" href="https://stackpath.bootstrapcdn.com/bootstrap/4.5.2/css/bootstrap.min.css">
  <link rel="stylesheet" href="/static/css/style.css">
</head>
<body>
  <header class="container-fluid bg-white py-3">
    <div class="container d-flex justify-content-between align-items-center">
      <h1>Video Generator</h1>
      <nav class="d-flex">
        <a href="/" class="mr-3 text-dark">Get Started</a>
        <a href="#" class="text-dark">Help</a>
      </nav>
    </div>
  </header>
  <main class="container py-5">
    <div class="row options">
      <div class="col-md-6 mx-auto mb-4">
        <div class="option bg-white rounded shadow p-4">
          <h3 class="text-center mb-3">Enter your text:</h3>
          <form action="/text-to-video" method="post"> 
            <div class="form-group">
              <textarea class="form-control" name="textInput" rows="5" placeholder="Describe the scene you want to create..." required></textarea>
            </div>
            <button type="submit" class="btn btn-primary btn-block">Generate Video</button>
          </form>
        </div>
      </div> 
    </div>
  </main>
  <footer class="container-fluid bg-white py-3 mt-5">
    <div class="container text-center">
      <p class="mb-0">© 2024 Video Generator. All rights reserved.</p>
      <nav class="nav justify-content-center"> 
        <a href="#" class="nav-link text-muted">Terms of Service</a>
        <a href="#" class="nav-link text-muted">Privacy Policy</a>
        <a href="#" class="nav-link text-muted">Contact Us</a>
      </nav>   
    </div>
  </footer>
</body>
</html>
```

`image-to-video.html` is a file upload that POSTs to `/image-to-video`. The `enctype="multipart/form-data"` part matters. Forget it and Flask never sees the file.

```html
<!DOCTYPE html>
<html>
<head>
  <title>Video Generator</title>
  <link rel="stylesheet" href="https://stackpath.bootstrapcdn.com/bootstrap/4.5.2/css/bootstrap.min.css">
  <link rel="stylesheet" href="/static/css/style.css">
</head>
<body>
  <header class="container-fluid bg-white py-3">
    <div class="container d-flex justify-content-between align-items-center">
      <h1>Video Generator</h1>
      <nav class="d-flex">
        <a href="/" class="mr-3 text-dark">Get Started</a>
        <a href="#" class="text-dark">Help</a>
      </nav>
    </div>
  </header>
  <main class="container py-5">
    <div class="row options">
      <div class="col-md-6 mx-auto mb-4"> 
        <div class="option bg-white rounded shadow p-4">
          <div class="icon text-center text-primary mb-3">
            <i class="fas fa-file-alt fa-3x"></i> 
            <h3 class="text-center mb-5">Upload your image</h3>
            <form action="/image-to-video" method="post" enctype="multipart/form-data">
              <label for="file-input" class="btn btn-primary btn-block">Choose File</label>
              <input type="file" name="file" id="file-input">
              <input type="submit" class="btn btn-primary btn-block" value="Generate Video">
              </form>
            <ul class="recommendations list-unstyled mt-3 text-muted">
            </ul>
          </div>
        </div>
      </div>
    </div>
  </main>
  <footer class="container-fluid bg-white py-3 mt-5">
    <div class="container text-center">
      <p class="mb-0">© 2024 Video Generator. All rights reserved.</p>
      <nav class="nav justify-content-center">
        <a href="#" class="nav-link text-muted">Terms of Service</a>
        <a href="#" class="nav-link text-muted">Privacy Policy</a>
        <a href="#" class="nav-link text-muted">Contact Us</a>
      </nav>
    </div>
  </footer>
  <script src="https://kit.fontawesome.com/your-fontawesome-kit-id.js"></script>
</body>
</html>
```

`player.html` shows the video, a download button, and whatever Gemini said about the image through `{{ object_detected }}` and `{{ object_description }}`:

```html
<!DOCTYPE html>
<html>
<head>
  <title>Video Generator - Video Player</title>
  <link rel="stylesheet" href="https://stackpath.bootstrapcdn.com/bootstrap/4.5.2/css/bootstrap.min.css">
  <link rel="stylesheet" href="/static/css/style.css">
</head>
<body>
  <header class="container-fluid bg-white py-3">
    <div class="container d-flex justify-content-between align-items-center">
      <h1>Video Generator</h1>
      <nav class="d-flex">
        <a href="/" class="mr-3 text-dark">Get Started</a>
        <a href="#" class="text-dark">Help</a>
      </nav>
    </div>
  </header>
  <main class="container py-5">
    <div class="row">
      <div class="col-md-8 mx-auto">
        <h2>Generated Video</h2>
        <video width="100%" controls>
          <source src="/static/output/gen_video.mp4" type="video/mp4">
          Your browser does not support the video tag.
        </video>
        <!-- Download Button -->
        <a href="/static/output/gen_video.mp4" class="btn btn-primary mt-3" download>
          Download Video
        </a>
        <div>
          <h3>Detected Objects:</h3>
          <p>{{ object_detected }}</p>  
        </div>
        <div>
          <h3>Object Description:</h3>
          <p>{{ object_description }}</p>
        </div>
      </div>
    </div>
  </main>
  <footer class="container-fluid bg-white py-3 mt-5">
    <div class="container text-center">
      <p class="mb-0">© 2024 Video Generator. All rights reserved.</p>
      <nav class="nav justify-content-center">
        <a href="#" class="nav-link text-muted">Terms of Service</a>
        <a href="#" class="nav-link text-muted">Privacy Policy</a>
        <a href="#" class="nav-link text-muted">Contact Us</a>
      </nav>
    </div>
  </footer>
</body>
</html>
```

## main.py

Here's the whole backend in one go:

```python
from flask import Flask, render_template, request, redirect, url_for
import os
import requests
import io
from PIL import Image, UnidentifiedImageError
from gtts import gTTS
from moviepy.editor import ImageSequenceClip, AudioFileClip, concatenate_videoclips
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI

app = Flask(__name__)

# Load API keys
load_dotenv()

# Set the API keys
GOOGLE_API_KEY = os.environ.get('GOOGLE_API_KEY')
hug_api_key = os.environ.get("HUG_API_KEY")

API_URL = "https://api-inference.huggingface.co/models/stabilityai/stable-diffusion-2-1"
headers = {"Authorization": f"Bearer {hug_api_key}"}

# Initialize model to get inference from the image
llm = ChatGoogleGenerativeAI(model="gemini-pro-vision", google_api_key=GOOGLE_API_KEY, max_output_tokens=100)

# Configure allowed upload extensions
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}

# Define paths
output_path = os.path.join('static', 'output')
image_save_path = os.path.join(output_path, 'gen_image1.jpg')
image1_save_path = os.path.join(output_path, 'gen_image2.jpg')
image2_save_path = os.path.join(output_path, 'gen_image3.jpg')
audio_save_path = os.path.join(output_path, 'gen_audio.mp3')
video_save_path = os.path.join(output_path, 'gen_video.mp4')


# Function to check allowed file extensions
def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


# Function to detect object from the image
def detect_object(img_path):
    message = HumanMessage(content=[
        {
            "type": "text",
            "text": "detect the object in the image, just return the detected objects name, for example if it's a laptop return laptop, don't make things up"
        },
        {
            "type": "image_url",
            "image_url": img_path
        },
    ])
    response = llm.invoke([message])
    return response.content


# Function to get inference from the image
def get_inference(img_path):
    message = HumanMessage(content=[
        {
            "type": "text",
            "text": "what's in this image, give a short detail on the image"
        },
        {
            "type": "image_url",
            "image_url": img_path
        },
    ])
    response = llm.invoke([message])
    return response.content


# Function to generate image from response
def query(payload):
    response = requests.post(API_URL, headers=headers, json=payload)
    if response.status_code != 200:
        print(f"Error: API request failed with status code {response.status_code}")
        print(f"Response: {response.text}")
    return response.content


def generate_image(detect_object):
    try:
        print(f"Generating images for: {detect_object}")

        # First image
        image_bytes = query({"inputs": detect_object})
        print(f"First image bytes length: {len(image_bytes)}")
        if len(image_bytes) < 100:
            print(f"Error: Received invalid image data for the first image.")
            return

        try:
            image = Image.open(io.BytesIO(image_bytes))
            image.save(image_save_path)
        except UnidentifiedImageError as e:
            print(f"Error: Cannot identify the first image file. Details: {e}")
            return

        # Second image
        image_bytes = query({"inputs": f'dramatic,{detect_object}'})
        print(f"Second image bytes length: {len(image_bytes)}")
        if len(image_bytes) < 100:
            print(f"Error: Received invalid image data for the second image.")
            return

        try:
            image1 = Image.open(io.BytesIO(image_bytes))
            image1.save(image1_save_path)
        except UnidentifiedImageError as e:
            print(f"Error: Cannot identify the second image file. Details: {e}")
            return

        # Third image
        image_bytes = query({"inputs": f'A photorealistic,{detect_object}'})
        print(f"Third image bytes length: {len(image_bytes)}")
        if len(image_bytes) < 100:
            print(f"Error: Received invalid image data for the third image.")
            return

        try:
            image2 = Image.open(io.BytesIO(image_bytes))
            image2.save(image2_save_path)
        except UnidentifiedImageError as e:
            print(f"Error: Cannot identify the third image file. Details: {e}")
            return

    except Exception as e:
        print(f"Unexpected error occurred: {e}")


# Function to convert text to speech
def generate_audio(object_description):
    tts = gTTS(object_description, lang='en')
    tts.save(audio_save_path)


# Function for generating video
def generate_video():
    # Check if images exist
    if not (os.path.exists(image_save_path) and os.path.exists(image1_save_path) and os.path.exists(image2_save_path)):
        print("Error: One or more image files are missing.")
        return None

    # Load audio
    audio = AudioFileClip(audio_save_path)
    # Split audio
    avg_duration = audio.duration / 3
    audio1 = audio.subclip(0, avg_duration)
    audio2 = audio.subclip(avg_duration, 2 * avg_duration)
    audio3 = audio.subclip(2 * avg_duration, audio.duration)
    # Load images
    image1 = ImageSequenceClip([image_save_path], durations=[audio1.duration])  # Set duration for each image
    image2 = ImageSequenceClip([image1_save_path], durations=[audio2.duration])
    image3 = ImageSequenceClip([image2_save_path], durations=[audio3.duration])
    # Combine images
    final_clip = concatenate_videoclips([image1, image2, image3], method="compose")
    # Set audio to video clips
    final_clip = final_clip.set_audio(audio)
    # Write the final video
    final_clip.write_videofile(video_save_path, fps=1)
    return video_save_path


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/text-to-video', methods=['GET', 'POST'])
def text_to_video():
    if request.method == 'POST':
        # Get the text data from the request
        text_data = request.form['textInput']  # Assuming the text input has id "textInput"

        # Process the text data
        object_description = text_data  # Use the text as the description
        generate_image(object_description)
        generate_audio(object_description)
        video_save_path = generate_video()
        return redirect(url_for('videoplayer', source='text'))

    return render_template('text-to-video.html')


@app.route('/image-to-video', methods=['GET', 'POST'])
def image_to_video():
    if request.method == 'POST':
        # Check if the post request has the file part
        if 'file' not in request.files:
            return "No file part"
        file = request.files['file']
        # If user does not select file, browser also
        # submit an empty part without filename
        if file.filename == '':
            return "No selected file"
        if file and allowed_file(file.filename):
            file_path = os.path.join(app.static_folder, 'uploads', 'temp_image.jpg')
            file.save(file_path)
            # Process image with AI functions
            object_detected = detect_object(file_path)
            object_description = get_inference(file_path)

            # Save detected objects to gen_keyword.txt
            keywords_file_path = os.path.join(app.static_folder, 'output', 'gen_keyword.txt')
            with open(keywords_file_path, 'w') as f:
                for obj in object_detected:
                    f.write(obj)

            description_file_path = os.path.join(app.static_folder, 'output', 'gen_desc.txt')
            with open(description_file_path, 'w') as f:
                for obj in object_description:
                    f.write(obj)

            generate_image(object_description)
            generate_audio(object_description)
            video_save_path = generate_video()
            return redirect(url_for('videoplayer', source='image'))

    return render_template('image-to-video.html')


@app.route('/videoplayer')
def videoplayer():
    # Read detected keywords from gen_keywords.txt
    keywords_file_path = os.path.join(app.static_folder, 'output', 'gen_keyword.txt')
    try:
        with open(keywords_file_path, 'r') as f:
            object_detected = f.read()
    except FileNotFoundError:
        object_detected = "No objects detected"

    description_file_path = os.path.join(app.static_folder, 'output', 'gen_desc.txt')
    try:
        with open(description_file_path, 'r') as f:
            object_description = f.read()
    except FileNotFoundError:
        object_description = "No description available"

    return render_template('player.html', object_detected=object_detected, object_description=object_description)


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=80)
```

## How it actually works

The Gemini side is two prompts against `gemini-pro-vision`, capped at 100 output tokens. `detect_object` asks for just the object's name ("if it's a laptop return laptop, don't make things up", because it absolutely will make things up). `get_inference` asks for a short description of the image. Both write their answers to text files in `static/output` so the player page can read them back later.

`generate_image` is where the "video" part gets faked. It hits the Hugging Face Stable Diffusion 2.1 endpoint three times with the same description: once as-is, once with `dramatic,` stuck in front, once with `A photorealistic,`. Three slightly different pictures of the same thing. That's my scene variety.

The checks in there exist because the API doesn't always give you an image. Sometimes it gives you an error body. So if the response is under 100 bytes, or Pillow can't open it, I print the error and bail. Crude, but it beats crashing on garbage bytes.

`generate_audio` is gTTS reading the description in English. It sounds exactly like you expect.

`generate_video` checks all three images exist, loads the MP3, cuts it into three equal chunks, and shows each image for the length of one chunk. Then it concatenates the three clips, puts the full audio back on top, and writes the MP4 at 1 fps. One frame per second is plenty when the picture never moves.

The routes are boring. `/text-to-video` uses your text as the description and skips Gemini entirely. `/image-to-video` saves the upload as `temp_image.jpg`, runs both Gemini prompts, then does the same image, audio and video steps. Both redirect to `/videoplayer`, which reads the two text files and renders the player.

Looking at it now, there are things I'd fix. Every output goes to the same fixed filename, so two people using it at once would overwrite each other's video. The text route never writes the description files, so the player shows whatever the last image upload left behind. Those `for obj in ...: f.write(obj)` loops are writing a string one character at a time, which works, but why.

## Running it

From the folder with `main.py`:

```bash
flask run
```

or

```bash
python main.py
```

`flask run` gives you the dev server on `http://127.0.0.1:5000/`. `python main.py` goes through the `app.run` at the bottom, which binds to port 80 on all interfaces, so open `http://127.0.0.1/` instead (and you might need admin rights for port 80).

Pick Text to Video or Image to Video, hit Proceed, give it text or an image, click Generate Video, and wait. It redirects you to the player when it's done.

What comes out is three AI images, a robot voice, and a 1 fps MP4. If I picked it back up, background music and some transitions between the images would be the first things I'd add, then actually deploying it somewhere so other people could use it.
