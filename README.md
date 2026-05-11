# Emotion-Based Music Player

## Real-time Emotion Detection + Spotify Music Player

[![Python](https://img.shields.io/badge/Python-3.11-blue.svg)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.20-orange.svg)](https://www.tensorflow.org/)
[![React](https://img.shields.io/badge/React-18-blue.svg)](https://reactjs.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115-green.svg)](https://fastapi.tiangolo.com/)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

## Project Overview

The **Emotion-Based Music Player** is an intelligent system that detects your facial expression using a webcam and automatically plays mood-matching music from Spotify. It combines **Computer Vision**, **Deep Learning**, and **Spotify API** integration to create a seamless, hands-free music experience.

### Key Features

- **Real-time Face Detection** - Uses OpenCV Haar Cascade to detect faces in live video feed
- **Emotion Recognition** - CNN-MLP deep learning model classifies 3 emotions: Happy, Sad, Angry
- **Automatic Spotify Playback** - Plays emotion-specific playlists via Spotify Web API
- **Real-time Performance** - 30-40 FPS processing with <100ms latency
- **Web Dashboard** - Modern React-based interface with emotion history and Spotify controls
- **30-Day Validation** - Proven stability with 0% performance degradation

### Model Performance

| Metric | Value |
|--------|-------|
| **Validation Accuracy** | 76.64% |
| **30-Day Mean Accuracy** | 79.33% |
| **Model Size** | 2.1 MB |
| **Inference Speed** | 30-35 ms |
| **Parameters** | 132,467 |

---

## System Architecture

```
┌─────────────┐    ┌─────────────┐    ┌─────────────┐    ┌─────────────┐
│   Webcam    │───▶│    Face     │───▶│  Emotion    │───▶│   Spotify   │
│   Capture   │    │  Detection  │    │  Model      │    │    API      │
│  (30 FPS)   │    │  (OpenCV)   │    │  (CNN-MLP)  │    │  Playback   │
└─────────────┘    └─────────────┘    └──────┬──────┘    └─────────────┘
                                              │
                                              ▼
                                      ┌─────────────┐
                                      │   Frontend  │
                                      │   Display   │
                                      │   (React)   │
                                      └─────────────┘
```

---

## Tech Stack

### Backend
| Technology | Version | Purpose |
|------------|---------|---------|
| Python | 3.11 | Runtime environment |
| TensorFlow | 2.20.0 | Deep learning framework |
| OpenCV | 4.10.0 | Face detection & preprocessing |
| FastAPI | 0.115.8 | API server |
| Spotipy | 2.23.0 | Spotify API wrapper |

### Frontend
| Technology | Version | Purpose |
|------------|---------|---------|
| React | 18.2.0 | UI framework |
| Vite | 5.1.4 | Build tool |
| Tailwind CSS | 3.4.1 | Styling |
| Zustand | 4.5.0 | State management |

---

## Project Structure

```
emotion_bases_music_player/
├── models/
│   ├── saved_models/
│   │   └── emotion_model.h5      # Trained model weights
│   └── cnn_mlp_model.py          # Model architecture
├── src/
│   ├── data/                      # Data loaders
│   ├── inference/                 # Face detection & prediction
│   └── training/                  # Training scripts
├── webapp/
│   └── spotify_integration/       # Spotify client
├── config/
│   ├── model_config.yaml          # Model configuration
│   └── spotify_config.yaml        # Spotify credentials
├── dataset/                       # Training data (22,322 images)
├── main.py                        # FastAPI backend
├── app_single.py                  # Single-file application
├── requirements.txt               # Python dependencies
└── launch_player.py               # Desktop application

emotion-music-frontend/
├── src/
│   ├── components/                # React components
│   ├── pages/                     # Page components
│   ├── services/                  # API services
│   ├── store/                     # State management
│   └── hooks/                     # Custom hooks
├── package.json                   # Node dependencies
└── index.html                     # Entry point
```

---

## Installation & Setup

### Prerequisites

| Requirement | Minimum |
|-------------|---------|
| **Python** | 3.11 |
| **Node.js** | 18.x |
| **RAM** | 8 GB |
| **Camera** | 720p webcam |
| **Spotify** | Premium account (for auto-play) |

### Step 1: Clone the Repository

```bash
git clone https://github.com/your-username/emotion-based-music-player.git
cd emotion-based-music-player
```

### Step 2: Backend Setup

```bash
# Navigate to backend folder
cd emotion_bases_music_player

# Create virtual environment
python3 -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Set up Spotify credentials
cp config/spotify_config.yaml.example config/spotify_config.yaml
# Edit config/spotify_config.yaml with your Client ID and Secret
```

### Step 3: Spotify API Configuration

1. Go to [Spotify Developer Dashboard](https://developer.spotify.com/dashboard)
2. Create a new application
3. Copy **Client ID** and **Client Secret**
4. Add Redirect URI: `http://localhost:8000/callback`
5. Update `config/spotify_config.yaml`:

```yaml
spotify:
  client_id: "your_client_id"
  client_secret: "your_client_secret"
  redirect_uri: "http://localhost:8000/callback"
  scope: "user-read-playback-state user-modify-playback-state playlist-read-private"
```

### Step 4: Authenticate with Spotify

```bash
python auth_spotify.py
```

### Step 5: Frontend Setup

```bash
# Navigate to frontend folder
cd ../emotion-music-frontend

# Install dependencies
npm install

# Create environment file
echo "VITE_API_URL=http://localhost:8000/api" > .env.local
```

---

## Running the Application

### Option 1: Run Backend Only (API Server)

```bash
cd emotion_bases_music_player
source .venv/bin/activate
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

Access:
- **API:** http://localhost:8000
- **API Docs:** http://localhost:8000/docs

### Option 2: Run Frontend Only

```bash
cd emotion-music-frontend
npm run dev
```

Access: **http://localhost:3000**

### Option 3: Run Both (Full Application)

**Terminal 1 - Backend:**
```bash
cd /Users/bharadwaj/Desktop/emotion_bases_music_player
source .venv/bin/activate
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

**Terminal 2 - Frontend:**
```bash
cd /Users/bharadwaj/Desktop/emotion-music-frontend
npm run dev
```

Then open: **http://localhost:3000**

### Option 4: Single-File Application (Simplest)

```bash
cd emotion_bases_music_player
source .venv/bin/activate
python app_single.py
```

Then open: **http://localhost:8000**

### Option 5: Desktop Application (No Web Interface)

```bash
cd emotion_bases_music_player
source .venv/bin/activate
python launch_player.py
```

---

## How to Use

1. **Start Camera** - Click "Start Camera" and allow camera access
2. **Start Detection** - Click "Start Auto Detection" (detects every 5 seconds)
3. **Connect Spotify** - Click "Connect Spotify" and authorize the app
4. **Make Faces** - Express emotions (smile, frown, scowl)
5. **Enjoy Music** - Spotify automatically plays matching playlists

### Controls

| Key | Action |
|-----|--------|
| `q` | Quit (desktop app) |
| `s` | Manually switch playlist (desktop app) |

---

## Dataset Information

### Dataset Distribution (After Augmentation)

| Emotion | Training | Validation | Total |
|---------|----------|------------|-------|
| Happy | 7,489 | 1,500 | 8,989 |
| Sad | 8,160 | 1,500 | 9,660 |
| Angry | 6,673 | 1,500 | 8,173 |
| **Total** | **22,322** | **4,500** | **26,822** |

**Balance Ratio:** 0.82 (Well Balanced)

---

## Model Performance

### Training Results

| Metric | Training | Validation |
|--------|----------|------------|
| Accuracy | 78.80% | **76.64%** |
| Precision | 81.18% | 78.23% |
| Recall | 75.99% | 74.89% |

### 30-Day Validation Results

| Metric | Value |
|--------|-------|
| Mean Accuracy | 79.33% |
| Standard Deviation | 4.35% |
| Degradation | 0.00% |
| Per-Class (Happy) | 85.2% |
| Per-Class (Sad) | 74.8% |
| Per-Class (Angry) | 75.3% |

---

## Docker Deployment

### Build and Run with Docker

```bash
# Backend Docker
cd emotion_bases_music_player
docker build -t emotion-backend .
docker run -p 8000:8000 emotion-backend

# Frontend Docker
cd emotion-music-frontend
docker build -t emotion-frontend .
docker run -p 3000:80 emotion-frontend
```

### Docker Compose (Both Services)

```bash
# From project root
docker-compose up -d
```

---

## 🔧 Troubleshooting

### Common Issues

| Issue | Solution |
|-------|----------|
| `ModuleNotFoundError: No module named 'cv2'` | Run `pip install opencv-python` in virtual environment |
| `404 Not Found` on API calls | Ensure backend is running on port 8000 |
| Spotify 403 error | Your account needs Premium for playback control |
| White screen on frontend | Clear browser cache or use incognito mode |
| `invalid_client` error | Check your Spotify Client ID and Secret in config |

### Check Services

```bash
# Check backend health
curl http://localhost:8000/health

# Check frontend
curl http://localhost:3000 | head -10
```

---

## Commands Quick Reference

### Backend Commands

| Action | Command |
|--------|---------|
| Install dependencies | `pip install -r requirements.txt` |
| Run API server | `uvicorn main:app --reload --port 8000` |
| Run desktop app | `python launch_player.py` |
| Run single file | `python app_single.py` |
| Authenticate Spotify | `python auth_spotify.py` |
| Train model | `python -m src.training.train` |
| Run validation | `python src/training/validate_30day.py` |

### Frontend Commands

| Action | Command |
|--------|---------|
| Install dependencies | `npm install` |
| Run dev server | `npm run dev` |
| Build for production | `npm run build` |
| Preview build | `npm run preview` |

### Docker Commands

| Action | Command |
|--------|---------|
| Build backend | `docker build -t emotion-backend .` |
| Build frontend | `docker build -t emotion-frontend .` |
| Run backend | `docker run -p 8000:8000 emotion-backend` |
| Run frontend | `docker run -p 3000:80 emotion-frontend` |

---

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/emotion/detect` | POST | Detect emotion from base64 image |
| `/api/emotion/history` | GET | Get detection history |
| `/api/spotify/status` | GET | Check Spotify connection |
| `/api/spotify/login` | GET | Get Spotify auth URL |
| `/api/spotify/play` | POST | Play playlist by emotion |
| `/api/spotify/pause` | POST | Pause playback |
| `/api/spotify/resume` | POST | Resume playback |
| `/health` | GET | Health check |

---

## Contributors

- **Bharadwaj K** - Project Lead & Backend Development
- **Sakshi Agrawal** - Frontend Development & UI/UX Design

---

## License

This project is licensed under the MIT License.

---

## Acknowledgments

- [TensorFlow](https://www.tensorflow.org/) for deep learning framework
- [OpenCV](https://opencv.org/) for computer vision tools
- [Spotify](https://developer.spotify.com/) for Web API
- [React](https://reactjs.org/) for frontend framework

---

## Contact

For questions or feedback, please reach out to:
- **Email:** bharadwaj.k@example.com
- **GitHub:** [@yourusername](https://github.com/yourusername)

---

### Quick Start One-Liners

**Run Everything (Two Terminals):**

```bash
# Terminal 1 - Backend
cd emotion_bases_music_player && source .venv/bin/activate && uvicorn main:app --reload --port 8000

# Terminal 2 - Frontend
cd emotion-music-frontend && npm run dev
```

**Then open:** http://localhost:3000

---

*Built with 🎵 and 🧠 for the Deep Learning Project*
