---
title: "Turning a Stack of DICOM Slices Into a 3D Lung"
date: 2024-06-05
description: "A small Streamlit app that takes CT slices, cuts the lungs out with lungmask, and renders them as a see-through 3D mesh in Plotly."
tags:
  - Python
  - Streamlit
  - DICOM
  - 3D Visualization
  - Lung Segmentation
  - Medical Imaging
  - U-Net
  - Deep Learning
---

CT scans come as a pile of 2D slices. Looking at them one at a time is like trying to understand a sculpture from a single photo. I wanted to upload the slices, strip out everything that isn't lung, and get a 3D model I could spin around in the browser.

The whole thing ended up being one Python file. Streamlit for the UI, `lungmask` for the segmentation, scikit-image to turn the volume into a mesh, and Plotly to draw it.

## The pieces

DICOM (Digital Imaging and Communications in Medicine) is the standard format medical images ship in. Every scanner and hospital system speaks it, which is great for them and slightly annoying for me, because you need something like SimpleITK to read it.

Segmentation just means separating the lungs from the rest of the body in the image. Basically cutting a lung shape out of a picture. Without it, the 3D render would be ribs, skin, the table the patient is lying on, all of it.

Installing everything:

```bash
pip install streamlit numpy scikit-image plotly lungmask SimpleITK
```

## The code

All of it lives in `main.py`:

```python
import streamlit as st
import numpy as np
from skimage import measure
import plotly.graph_objects as go
from lungmask import LMInferer
import SimpleITK as sitk
import tempfile
import os

# --- Load Lung Data from Uploaded DICOM Files ---
def load_dicom_files(uploaded_files):
    """Loads a list of DICOM files and stacks the lungs after segmentation."""
    inferer = LMInferer()
    modified_image_masks = []
    for uploaded_file in uploaded_files:
        try:
            # Save uploaded file to a temporary file
            with tempfile.NamedTemporaryFile(delete=False) as temp_file:
                temp_file.write(uploaded_file.getbuffer())
                temp_filename = temp_file.name
            
            # Read the DICOM data from the temporary file
            input_image = sitk.ReadImage(temp_filename)
            segmentation = inferer.apply(input_image)  # Apply lungmask

            # Create a mask where lungs are True, background is False
            lung_mask = segmentation != 0

            # Apply mask to the original image array
            image_array = sitk.GetArrayFromImage(input_image)
            image_array[~lung_mask] = 0  # Set background pixels to black

            modified_image_masks.append(image_array)
        
        except Exception as e:
            st.warning(f"Warning: Failed to process file {uploaded_file.name}: {e}")
        
        finally:
            # Delete the temporary file
            if os.path.exists(temp_filename):
                os.remove(temp_filename)

    if not modified_image_masks:
        raise ValueError("No valid DICOM files uploaded")

    volume = np.stack(modified_image_masks, axis=0)
    print(volume.shape)
    volume = volume.reshape(volume.shape[0], volume.shape[2], volume.shape[3])
    print(volume.shape)
    volume = volume.transpose(2, 1, 0)
    print(volume.shape)
    return volume

# --- Streamlit UI ---
st.title("3D Lung Visualization (DICOM Upload)")

# --- DICOM File Upload ---
uploaded_files = st.file_uploader("Upload DICOM Files", type=["dcm"], accept_multiple_files=True)

if uploaded_files:
    try:
        # --- Load Lung Data ---
        lung_data = load_dicom_files(uploaded_files)

        # --- 3D Visualization ---
        verts, faces, _, _ = measure.marching_cubes(lung_data)
        mesh_plot_lung = go.Mesh3d(
            x=verts[:, 0], y=verts[:, 1], z=verts[:, 2],
            i=faces[:, 0], j=faces[:, 1], k=faces[:, 2],
            opacity=0.2, color='blue'  # Adjust color and opacity as needed
        )

        lung_fig = go.Figure(data=[mesh_plot_lung])
        lung_fig.update_layout(scene_aspectmode='data')
        st.plotly_chart(lung_fig, use_container_width=True)
    except Exception as e:
        st.error(f"An error occurred: {e}")
else:
    st.info("Please upload DICOM files to visualize the lungs.")
```

## Loading and masking the slices

`load_dicom_files` does the real work. Streamlit hands you uploaded files as in-memory objects, not paths, and SimpleITK wants a path. So each upload gets written to a temp file first, read with `sitk.ReadImage`, and the temp file is deleted in the `finally` block whether it worked or not.

Then `inferer.apply(input_image)` runs lungmask on it. What comes back is a label image where anything non-zero is lung. `segmentation != 0` turns that into a True/False mask, and `image_array[~lung_mask] = 0` blacks out everything outside it. If one file is broken, it shows a warning and moves on to the next instead of killing the whole run.

The bit at the end is all about array shapes. Each slice comes out of SimpleITK with an extra dimension of 1, so stacking them gives a 4D array. The `reshape` drops that extra axis, and the `transpose(2, 1, 0)` reorders the axes so the volume comes out the right way round for plotting. Those three `print(volume.shape)` calls are leftover debugging. Yes, I left them in.

## From volume to mesh

`measure.marching_cubes` takes the 3D array and pulls out a surface: a list of vertices and a list of triangles connecting them. Think of it as carving the outer shell out of the block of voxels.

Plotly's `Mesh3d` draws that. `x/y/z` are the vertex coordinates, `i/j/k` say which three vertices make each face. I set `opacity=0.2` so you can see through the outer surface into the structure behind it, which looks a lot better than a solid blue blob. `scene_aspectmode='data'` keeps the proportions true to the data so the lungs don't get squashed.

The UI side is tiny. A file uploader that only takes `.dcm` and accepts multiple files, the chart, an error message if anything blows up, and a hint to upload files when nothing's there yet.

## Lungmask, briefly

I didn't train anything here. `lungmask` is a library built specifically to segment lungs in CT images, and under the hood it uses a U-Net trained on lung scans.

The way U-Net finally made sense to me: a classifier tells you "there's a cat in this picture", a segmentation network draws the outline of the cat. U-Net does that with an encoder that shrinks the image down while pulling out features, and a decoder that scales it back up into a pixel map. Skip connections pass detail from the encoder straight across to the decoder, so the fine spatial information that gets lost while shrinking comes back for the output. That's why the edges come out clean.

For me the point was that I didn't have to hand-segment hundreds of slices. One line of code and the lungs were cut out.

## Running it

```bash
streamlit run main.py
```

It opens at something like `http://localhost:8501/`. Drop in your DICOM files, wait for lungmask to chew through them, and you get a rotating, see-through 3D lung.

There's plenty I didn't do. The colour and opacity are hardcoded, there are no controls in the UI, and it doesn't measure anything like lung volume even though the mask is right there. Volume rendering instead of a surface mesh would also look a lot more detailed. Still, a folder of flat grey slices going in and a lung I can rotate in a browser tab coming out, from one Python file, is a trade I'll take.
