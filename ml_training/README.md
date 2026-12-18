# AI Fake News & Deepfake Detector — `ml_training`

Modular training, evaluation, and testing pipelines for **Image**, **Video**, **Audio**, and **Fake News** detection. Kept strictly isolated from `backend/` (FastAPI + Firebase + Supabase) and `frontend/`.

> **Security & Data Rules**
> - Never store Firebase service-account keys or `.env` secrets inside `ml_training/`.
> - No dummy datasets or fake training data are generated. Place your real datasets in `ml_training/datasets/` before running training.

## Folder Structure

```text
ml_training/
├── datasets/
│   ├── image/
│   │   ├── Train/ (Real/, Fake/)
│   │   ├── Validation/ (Real/, Fake/)
│   │   └── Test/ (Real/, Fake/)
│   ├── video/
│   │   ├── real/
│   │   └── fake/
│   ├── audio/
│   │   ├── real/
│   │   └── fake/
│   └── news/
│       ├── Fake.csv
│       └── True.csv
├── models/
│   ├── image_model/
│   ├── video_model/
│   ├── audio_model/
│   └── news_model/
├── training/
│   ├── train_image.py
│   ├── train_video.py
│   ├── train_audio.py
│   └── train_news.py
├── testing/
│   ├── test_image.py
│   ├── test_video.py
│   ├── test_audio.py
│   └── test_news.py
├── utils/
│   ├── preprocessing.py
│   └── evaluation.py
├── results/
├── config.py
├── requirements.txt
└── README.md
```

## Windows PowerShell Setup

From `c:\Users\HP\OneDrive\Desktop\ai-fake-news-deepfake-detector`:

```powershell
# Activate the isolated training environment
.\ml_training\.venv\Scripts\Activate.ps1

# Install / verify dependencies (already installed in ml_training\.venv)
.\ml_training\.venv\Scripts\python.exe -m pip install --upgrade pip
.\ml_training\.venv\Scripts\pip.exe install -r ml_training\requirements.txt
```

## Training & Testing Commands (PowerShell)

### 1. Image Deepfake Detection (ViT)

Place images in `ml_training\datasets\image\Train\{Real,Fake}`, `Validation\{Real,Fake}`, and `Test\{Real,Fake}`:

```powershell
.\ml_training\.venv\Scripts\python.exe ml_training\training\train_image.py --epochs 3
.\ml_training\.venv\Scripts\python.exe ml_training\testing\test_image.py
.\ml_training\.venv\Scripts\python.exe ml_training\testing\test_image.py --image path\to\sample.jpg
```

### 2. Video Deepfake Detection (Xception + LSTM)

Place videos in `ml_training\datasets\video\real` and `ml_training\datasets\video\fake`:

```powershell
.\ml_training\.venv\Scripts\python.exe ml_training\training\train_video.py --warmup-epochs 8 --fine-tune-epochs 12
.\ml_training\.venv\Scripts\python.exe ml_training\testing\test_video.py
.\ml_training\.venv\Scripts\python.exe ml_training\testing\test_video.py --video path\to\sample.mp4
```

### 3. Audio Deepfake Detection (Wav2Vec2 Binary REAL/FAKE)

Place audio clips in `ml_training\datasets\audio\real` and `ml_training\datasets\audio\fake`:

```powershell
.\ml_training\.venv\Scripts\python.exe ml_training\training\train_audio.py --epochs 6
.\ml_training\.venv\Scripts\python.exe ml_training\testing\test_audio.py
.\ml_training\.venv\Scripts\python.exe ml_training\testing\test_audio.py --audio path\to\sample.wav
```

### 4. Fake News Detection (TF-IDF + Logistic Regression & Optional DistilBERT/BERT)

Place `Fake.csv` and `True.csv` in `ml_training\datasets\news\`:

```powershell
.\ml_training\.venv\Scripts\python.exe ml_training\training\train_news.py --model-type tfidf
# Optional: train both TF-IDF + Logistic Regression and DistilBERT
.\ml_training\.venv\Scripts\python.exe ml_training\training\train_news.py --model-type both --backbone distilbert-base-uncased --epochs 2
.\ml_training\.venv\Scripts\python.exe ml_training\testing\test_news.py
.\ml_training\.venv\Scripts\python.exe ml_training\testing\test_news.py --text "News article text here"
```

All trained models are saved under `ml_training\models\{image_model,video_model,audio_model,news_model}\`, and evaluation reports (metrics JSON, classification report CSV, confusion matrix PNG, and predictions CSV) are saved under `ml_training\results\`.
