# Multimedia Deepfake Detection System

An AI-powered **image deepfake detection** web application built with
**PyTorch, ResNet18, Flask, and HTML/CSS/JavaScript**.

> **Current scope:** The working MVP analyzes uploaded images. Video and
> audio deepfake detection are planned extensions and are not
> implemented in the current version.

## Overview

The application allows a user to upload an image and receive a
model-generated assessment indicating whether it is classified as
**Genuine** or **Potentially Manipulated**.

The backend validates the uploaded image, preprocesses it, runs
inference using a fine-tuned ResNet18 model, and returns the prediction
to the frontend.

This is an academic and portfolio project. Its output is an automated
model prediction, **not proof that an image is authentic or
manipulated**.

## Features

-   Image upload and preview through a responsive web interface
-   Image validation for supported formats and file size
-   Flask REST API for image analysis
-   ResNet18-based binary image classifier implemented with PyTorch
-   Prediction result and confidence score
-   Loading, validation, error, and result states

## Technology Stack

  Component             Technologies
  --------------------- --------------------------------
  Frontend              HTML, CSS, JavaScript
  Backend               Python, Flask, Flask-CORS
  Deep learning         PyTorch, Torchvision, ResNet18
  Image processing      Pillow, NumPy
  Model training        Google Colab
  Dataset preparation   Python scripts

## Project Structure

``` text
Multimedia-Deepfake-Detection/
├── backend/
│   ├── app.py
│   ├── routes/
│   │   └── analysis.py
│   ├── services/
│   │   ├── image_validator.py
│   │   └── prediction_service.py
│   ├── models/          # trained model files are not included
│   ├── uploads/
│   └── requirements.txt
├── frontend/
│   ├── index.html
│   ├── about.html
│   ├── assets/
│   ├── css/
│   └── js/
├── dataset/
│   ├── scripts/
│   └── reports/
├── training/
│   ├── Stage4_ResNet18_Training_Colab.ipynb
│   └── COLAB_TRAINING_GUIDE.md
├── .gitignore
├── LICENSE
└── README.md
```

*The exact contents may evolve as the project is developed.*

## Dataset and Model Training

The model was trained using the RVF10k image dataset prepared for this
project.

Dataset preparation included: - Image validation and duplicate
screening - Resizing images to 224 × 224 pixels - RGB conversion and
normalization - Train, validation, and test splitting (70%, 15%, and
15%) - Training a ResNet18 binary classifier

Prepared dataset summary:

  Split             Images
  ------------ -----------
  Training           4,525
  Validation           970
  Testing              970
  **Total**      **6,465**

Reported evaluation on the held-out test split: - Accuracy: **96.08%** -
Fake-class F1-score: **96.19%** - ROC-AUC: **0.9929**

These are results on this particular prepared test split. They do not
guarantee performance on real-world images or every type of
manipulation.

## Setup and Run Locally

### 1. Clone the repository

``` bash
git clone https://github.com/pranjali26-11/Multimedia-Deepfake-Detection.git
cd Multimedia-Deepfake-Detection
```

### 2. Create and activate a virtual environment

**Windows PowerShell:**

``` powershell
python -m venv backend\.venv
backend\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, use Command Prompt:

``` bat
backend\.venv\Scripts\activate.bat
```

### 3. Install dependencies

``` bash
pip install -r backend/requirements.txt
```

If PyTorch is not included in the requirements file, install a
compatible PyTorch and Torchvision build for your system using the
official PyTorch installation instructions.

### 4. Add the trained model files

Trained model weights are not committed to this repository.

Place the compatible checkpoint and metadata in:

``` text
backend/models/
├── deepfake_model.pth
└── model_metadata.json
```

The application needs these files to perform real predictions. Obtain
them from the project owner or a published model release. Do not use a
placeholder checkpoint.

### 5. Start the backend

From the repository root:

``` bash
python backend/app.py
```

Backend address:

``` text
http://127.0.0.1:5000/
```

Health endpoint:

``` text
http://127.0.0.1:5000/api/health
```

Open the frontend as directed by the application setup.

## API

The Flask backend provides an image-analysis API through the analysis
route. Refer to `backend/routes/analysis.py` for the exact endpoint,
request field name, and response schema.

## Limitations and Responsible Use

-   The current implementation supports **images only**.
-   Video and audio analysis are not currently available.
-   Prediction confidence is a model score, not necessarily a calibrated
    probability.
-   Results may be affected by image quality, compression, image source,
    and manipulation methods not represented in the training data.
-   Do not use the result as the sole basis for legal, journalistic,
    employment, or other high-impact decisions. Verify important content
    independently.

## Future Enhancements

-   Video deepfake detection through frame analysis
-   Audio deepfake and voice-cloning detection
-   Multimodal analysis combining image, video, and audio results
-   Broader evaluation across additional datasets and real-world media

## License

This project is licensed under the MIT License. See the
[LICENSE](LICENSE) file for details.

## Author

**Pranjali Kharade**\
Computer Science and Engineering

------------------------------------------------------------------------

If you find this project useful, feel free to star the repository.
