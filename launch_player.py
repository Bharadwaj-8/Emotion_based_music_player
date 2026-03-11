# launch_player.py
import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from webapp.emotion_player import EmotionMusicPlayer

# Use the correct model path
player = EmotionMusicPlayer(model_path="models/saved_models/emotion_model.h5")
player.run_webcam_player()