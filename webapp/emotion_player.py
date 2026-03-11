# # webapp/emotion_player.py
# import sys
# import os
# sys.path.append(os.path.dirname(os.path.dirname(__file__)))

# import cv2
# import numpy as np
# import time
# from collections import Counter
# import yaml
# import tensorflow as tf

# # Import Spotify modules
# from webapp.spotify_integration.spotify_client import SpotifyClient  
# from webapp.spotify_integration.playlist_mapper import PlaylistMapper

# # Import your model components
# from models.hybrid_cnn_transformer import LightweightCNNMLP
# from src.inference.face_detector import FaceDetector
# from src.inference.emotion_predictor import EmotionPredictor

# class EmotionMusicPlayer:
#     def __init__(self, model_path='models/saved_models/emotion_model.h5', config_path='config/model_config.yaml'):
#         """Initialize the emotion music player"""
#         print(f"Using TensorFlow {tf.__version__}")
        
#         # Load config to get number of classes
#         try:
#             with open(config_path, 'r') as f:
#                 self.config = yaml.safe_load(f)
#                 self.num_classes = self.config['model']['num_classes']
#                 self.input_size = tuple(self.config['model']['input_size'])
#                 if len(self.input_size) == 2:
#                     self.input_size = self.input_size + (3,)  # Add channels for RGB
#         except Exception as e:
#             print(f"⚠️ Could not load config: {e}, using defaults")
#             self.num_classes = 3
#             self.input_size = (224, 224, 3)
        
#         # Load your trained model
#         print(f"Loading model from {model_path}...")
#         self.model = self.load_model(model_path)
        
#         # Print model info for debugging
#         if self.model:
#             print(f"✅ Model loaded successfully!")
#             print(f"Model input shape: {self.model.input_shape}")
#             print(f"Model output shape: {self.model.output_shape}")
        
#         # Initialize face detector and emotion predictor - pass the loaded model
#         self.face_detector = FaceDetector()
#         if self.model:
#             self.emotion_predictor = EmotionPredictor(model=self.model)
#         else:
#             self.emotion_predictor = None
#             print("⚠️ No model loaded, emotion prediction disabled")
        
#         # Initialize Spotify client
#         self.spotify = SpotifyClient()
#         self.playlist_mapper = PlaylistMapper()
        
#         # Emotion tracking
#         self.current_emotion = None
#         self.emotion_history = []
#         self.last_playlist_time = 0
#         self.playlist_cooldown = 30
        
#         # Emotion labels
#         self.emotion_labels = ['angry', 'happy', 'sad']
    
#     def load_model(self, model_path):
#         """Load the trained TensorFlow model."""
#         if not os.path.exists(model_path):
#             print(f"❌ Model file not found: {model_path}")
#             print(f"Current directory: {os.getcwd()}")
#             print("Please check the path or train the model first: python run.py --train")
#             return None

#         try:
#             print(f"Loading model from {model_path}...")
            
#             # For .h5 files, use load_model directly
#             model = tf.keras.models.load_model(model_path)
#             return model
            
#         except Exception as e:
#             print(f"❌ Error loading model directly: {e}")
            
#             # Fallback: Try building architecture and loading weights
#             try:
#                 print("Attempting to load as weights into architecture...")
                
#                 # Build the model architecture
#                 model_builder = LightweightCNNMLP(config_path='config/model_config.yaml')
#                 model = model_builder.build_model()
                
#                 # Load weights
#                 model.load_weights(model_path)
#                 print("✅ Model weights loaded successfully!")
#                 return model
                
#             except Exception as e2:
#                 print(f"❌ Fallback also failed: {e2}")
#                 return None
    
#     def preprocess_face(self, face_img):
#         """Preprocess face image for model input"""
#         try:
#             # Get model's expected input shape
#             expected_shape = self.model.input_shape
#             expected_height, expected_width = expected_shape[1], expected_shape[2]
#             expected_channels = expected_shape[-1]
            
#             # Resize to model input size
#             face_img = cv2.resize(face_img, (expected_width, expected_height))
            
#             # Convert BGR to RGB
#             face_img = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
            
#             # Handle channel mismatch
#             if expected_channels == 1:
#                 # Model expects grayscale
#                 face_img = cv2.cvtColor(face_img, cv2.COLOR_RGB2GRAY)
#                 face_img = np.expand_dims(face_img, axis=-1)
            
#             # Normalize to [0, 1]
#             face_img = face_img.astype(np.float32) / 255.0
            
#             # Add batch dimension
#             face_img = np.expand_dims(face_img, axis=0)
            
#             return face_img
            
#         except Exception as e:
#             print(f"Error preprocessing face: {e}")
#             return None
    
#     def detect_emotion_from_frame(self, frame):
#         """Detect emotion from video frame"""
#         if self.model is None or self.emotion_predictor is None:
#             return None, 0, None
            
#         # Detect faces
#         faces = self.face_detector.detect_faces(frame)
        
#         if len(faces) > 0:
#             # Get the largest face
#             face = max(faces, key=lambda f: (f[2] - f[0]) * (f[3] - f[1]))
            
#             # Extract and preprocess face
#             x1, y1, x2, y2 = map(int, face)
#             # Add padding around face
#             padding = 20
#             x1 = max(0, x1 - padding)
#             y1 = max(0, y1 - padding)
#             x2 = min(frame.shape[1], x2 + padding)
#             y2 = min(frame.shape[0], y2 + padding)
            
#             face_img = frame[y1:y2, x1:x2]
            
#             # Preprocess for model
#             processed_face = self.preprocess_face(face_img)
            
#             if processed_face is not None:
#                 try:
#                     # Use emotion predictor
#                     emotion_label, confidence, _ = self.emotion_predictor.predict(processed_face)
                    
#                     # Convert emotion label to index
#                     if emotion_label in self.emotion_labels:
#                         emotion_idx = self.emotion_labels.index(emotion_label)
#                     else:
#                         emotion_idx = 1  # Default to happy
                    
#                     return emotion_idx, confidence, (x1, y1, x2, y2)
                    
#                 except Exception as e:
#                     print(f"Prediction error: {e}")
#                     return 1, 0.5, (x1, y1, x2, y2)
        
#         return None, 0, None
    
#     def update_emotion_history(self, emotion):
#         """Track emotion over time to avoid flickering"""
#         if emotion is not None and 0 <= emotion < len(self.emotion_labels):
#             emotion_name = self.emotion_labels[emotion]
#             self.emotion_history.append(emotion_name)
            
#             if len(self.emotion_history) > 10:
#                 self.emotion_history.pop(0)
            
#             # Get most common emotion in history
#             if self.emotion_history:
#                 emotion_counts = Counter(self.emotion_history)
#                 stable_emotion = emotion_counts.most_common(1)[0][0]
                
#                 if stable_emotion != self.current_emotion:
#                     self.current_emotion = stable_emotion
#                     return True
        
#         return False
    
#     def play_music_for_emotion(self, emotion):
#         """Play music based on detected emotion"""
#         if not self.spotify or not self.spotify.is_authenticated():
#             print("⚠️ Spotify not authenticated. Run auth_spotify.py first.")
#             return False
        
#         current_time = time.time()
#         if current_time - self.last_playlist_time < self.playlist_cooldown:
#             return False
        
#         try:
#             # First try: Use predefined playlists
#             playlist_uri = self.playlist_mapper.get_playlist_for_emotion(emotion)
            
#             if playlist_uri:
#                 playlist_id = playlist_uri.split(':')[-1]
#                 print(f"🎵 Playing predefined {emotion} playlist...")
#                 success = self.spotify.play_playlist(playlist_id)
#                 if success:
#                     self.last_playlist_time = current_time
#                     return True
            
#             # Second try: Search for songs and create playlist
#             print(f"🔍 Searching for {emotion} songs...")
#             track_uris = self.spotify.search_songs_by_emotion(emotion, limit=10)
            
#             if track_uris:
#                 playlist = self.spotify.create_emotion_playlist(emotion, track_uris)
                
#                 if playlist:
#                     print(f"✅ Created playlist: {playlist['name']}")
                    
#                     # Try to play (requires Premium)
#                     success = self.spotify.play_playlist(playlist['id'])
#                     if success:
#                         print(f"🎵 Now playing: {emotion} songs")
#                     else:
#                         print(f"📱 Open Spotify and play: {playlist['external_urls']['spotify']}")
                    
#                     self.last_playlist_time = current_time
#                     return True
#             else:
#                 print(f"No tracks found for {emotion}")
                
#         except Exception as e:
#             print(f"❌ Error playing music: {e}")
        
#         return False
    
#     def run_webcam_player(self):
#         """Run real-time emotion detection and music playback"""
#         if self.model is None:
#             print("❌ Cannot start: Model not loaded")
#             print("Please check your model path and file.")
#             return
            
#         cap = cv2.VideoCapture(0)
        
#         if not cap.isOpened():
#             print("❌ Could not open webcam")
#             print("Please check your camera connection and permissions.")
#             return
        
#         print("\n" + "="*50)
#         print("🎥 Webcam opened successfully")
#         print("✨ Emotion-based music player started!")
#         print("Controls:")
#         print("  'q' - Quit")
#         print("  's' - Manually switch playlist")
#         print("="*50 + "\n")
        
#         frame_count = 0
#         process_every_n_frames = 5
        
#         while True:
#             ret, frame = cap.read()
#             if not ret:
#                 print("❌ Failed to capture frame")
#                 break
            
#             # Flip frame horizontally for mirror effect
#             frame = cv2.flip(frame, 1)
            
#             # Process every few frames for performance
#             if frame_count % process_every_n_frames == 0:
#                 emotion, confidence, face_box = self.detect_emotion_from_frame(frame)
                
#                 if emotion is not None and face_box:
#                     emotion_changed = self.update_emotion_history(emotion)
                    
#                     # Draw face box
#                     x1, y1, x2, y2 = face_box
#                     cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    
#                     # Display emotion and confidence
#                     if 0 <= emotion < len(self.emotion_labels):
#                         emotion_name = self.emotion_labels[emotion]
#                         text = f"{emotion_name}: {confidence:.2f}"
#                         cv2.putText(frame, text, (x1, y1-10), 
#                                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
                        
#                         # Trigger music change if emotion changed
#                         if emotion_changed and self.current_emotion:
#                             print(f"\n😊 Emotion changed to: {self.current_emotion}")
#                             self.play_music_for_emotion(self.current_emotion)
            
#             # Display instructions and current emotion
#             cv2.putText(frame, "Q: Quit | S: Switch playlist", (10, 30), 
#                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
#             if self.current_emotion:
#                 cv2.putText(frame, f"Current: {self.current_emotion}", (10, 60),
#                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
#             # Show frame
#             cv2.imshow('Emotion Music Player', frame)
            
#             # Handle key presses
#             key = cv2.waitKey(1) & 0xFF
#             if key == ord('q'):
#                 print("\n👋 Quitting...")
#                 break
#             elif key == ord('s') and self.current_emotion:
#                 print("\n🔄 Manual playlist switch")
#                 self.play_music_for_emotion(self.current_emotion)
            
#             frame_count += 1
        
#         # Clean up
#         cap.release()
#         cv2.destroyAllWindows()
#         print("\n👋 Goodbye!")

# if __name__ == "__main__":
#     # Update the default path to your actual model location
#     player = EmotionMusicPlayer(model_path='models/saved_models/emotion_model.h5')
#     player.run_webcam_player()

# webapp/emotion_player.py
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

import cv2
import numpy as np
import time
from collections import Counter
import yaml
import tensorflow as tf

# Import Spotify modules
from webapp.spotify_integration.spotify_client import SpotifyClient  
from webapp.spotify_integration.playlist_mapper import PlaylistMapper

# Import your model components
from models.hybrid_cnn_transformer import LightweightCNNMLP
from src.inference.face_detector import FaceDetector
from src.inference.emotion_predictor import EmotionPredictor

class EmotionMusicPlayer:
    def __init__(self, model_path='models/saved_models/emotion_model.h5', config_path='config/model_config.yaml'):
        """Initialize the emotion music player"""
        print(f"Using TensorFlow {tf.__version__}")
        
        # Load config to get number of classes
        try:
            with open(config_path, 'r') as f:
                self.config = yaml.safe_load(f)
                self.num_classes = self.config['model']['num_classes']
                self.input_size = tuple(self.config['model']['input_size'])
                if len(self.input_size) == 2:
                    self.input_size = self.input_size + (3,)  # Add channels for RGB
        except Exception as e:
            print(f"⚠️ Could not load config: {e}, using defaults")
            self.num_classes = 3
            self.input_size = (224, 224, 3)
        
        # Load your trained model
        print(f"Loading model from {model_path}...")
        self.model = self.load_model(model_path)
        
        # Print model info for debugging
        if self.model:
            print(f"✅ Model loaded successfully!")
            print(f"Model input shape: {self.model.input_shape}")
            print(f"Model output shape: {self.model.output_shape}")
        
        # Initialize face detector and emotion predictor - pass the loaded model
        self.face_detector = FaceDetector()
        if self.model:
            self.emotion_predictor = EmotionPredictor(model=self.model)
        else:
            self.emotion_predictor = None
            print("⚠️ No model loaded, emotion prediction disabled")
        
        # Initialize Spotify client
        self.spotify = SpotifyClient()
        self.playlist_mapper = PlaylistMapper()
        
        # Emotion tracking
        self.current_emotion = None
        self.emotion_history = []
        self.last_playlist_time = 0
        self.playlist_cooldown = 30
        
        # Emotion labels
        self.emotion_labels = ['angry', 'happy', 'sad']
    
    def load_model(self, model_path):
        """Load the trained TensorFlow model."""
        if not os.path.exists(model_path):
            print(f"❌ Model file not found: {model_path}")
            print(f"Current directory: {os.getcwd()}")
            print("Please check the path or train the model first: python run.py --train")
            return None

        try:
            print(f"Loading model from {model_path}...")
            
            # For .h5 files, use load_model directly
            model = tf.keras.models.load_model(model_path)
            return model
            
        except Exception as e:
            print(f"❌ Error loading model directly: {e}")
            
            # Fallback: Try building architecture and loading weights
            try:
                print("Attempting to load as weights into architecture...")
                
                # Build the model architecture
                model_builder = LightweightCNNMLP(config_path='config/model_config.yaml')
                model = model_builder.build_model()
                
                # Load weights
                model.load_weights(model_path)
                print("✅ Model weights loaded successfully!")
                return model
                
            except Exception as e2:
                print(f"❌ Fallback also failed: {e2}")
                return None
    
    def preprocess_face(self, face_img):
        """Preprocess face image for model input"""
        try:
            # Get model's expected input shape
            expected_shape = self.model.input_shape
            expected_height, expected_width = expected_shape[1], expected_shape[2]
            expected_channels = expected_shape[-1]
            
            # Resize to model input size
            face_img = cv2.resize(face_img, (expected_width, expected_height))
            
            # Convert BGR to RGB
            face_img = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
            
            # Handle channel mismatch
            if expected_channels == 1:
                # Model expects grayscale
                face_img = cv2.cvtColor(face_img, cv2.COLOR_RGB2GRAY)
                face_img = np.expand_dims(face_img, axis=-1)
            
            # Normalize to [0, 1]
            face_img = face_img.astype(np.float32) / 255.0
            
            # Add batch dimension
            face_img = np.expand_dims(face_img, axis=0)
            
            return face_img
            
        except Exception as e:
            print(f"Error preprocessing face: {e}")
            return None
    
    def detect_emotion_from_frame(self, frame):
        """Detect emotion from video frame"""
        if self.model is None or self.emotion_predictor is None:
            return None, 0, None
            
        # Detect faces
        faces = self.face_detector.detect_faces(frame)
        
        if len(faces) > 0:
            # Get the largest face
            face = max(faces, key=lambda f: (f[2] - f[0]) * (f[3] - f[1]))
            
            # Extract and preprocess face
            x1, y1, x2, y2 = map(int, face)
            # Add padding around face
            padding = 20
            x1 = max(0, x1 - padding)
            y1 = max(0, y1 - padding)
            x2 = min(frame.shape[1], x2 + padding)
            y2 = min(frame.shape[0], y2 + padding)
            
            face_img = frame[y1:y2, x1:x2]
            
            # Preprocess for model
            processed_face = self.preprocess_face(face_img)
            
            if processed_face is not None:
                try:
                    # Use emotion predictor
                    emotion_label, confidence, _ = self.emotion_predictor.predict(processed_face)
                    
                    # Convert emotion label to index
                    if emotion_label in self.emotion_labels:
                        emotion_idx = self.emotion_labels.index(emotion_label)
                    else:
                        emotion_idx = 1  # Default to happy
                    
                    return emotion_idx, confidence, (x1, y1, x2, y2)
                    
                except Exception as e:
                    print(f"Prediction error: {e}")
                    return 1, 0.5, (x1, y1, x2, y2)
        
        return None, 0, None
    
    def update_emotion_history(self, emotion):
        """Track emotion over time to avoid flickering"""
        if emotion is not None and 0 <= emotion < len(self.emotion_labels):
            emotion_name = self.emotion_labels[emotion]
            self.emotion_history.append(emotion_name)
            
            if len(self.emotion_history) > 10:
                self.emotion_history.pop(0)
            
            # Get most common emotion in history
            if self.emotion_history:
                emotion_counts = Counter(self.emotion_history)
                stable_emotion = emotion_counts.most_common(1)[0][0]
                
                if stable_emotion != self.current_emotion:
                    self.current_emotion = stable_emotion
                    return True
        
        return False
    
    def play_music_for_emotion(self, emotion):
        """Play music based on detected emotion"""
        if not self.spotify or not self.spotify.is_authenticated():
            print("⚠️ Spotify not authenticated. Run auth_spotify.py first.")
            return False
        
        current_time = time.time()
        if current_time - self.last_playlist_time < self.playlist_cooldown:
            return False
        
        try:
            # Strategy 1: Use predefined playlists from mapper
            playlist_id = self.playlist_mapper.get_playlist_for_emotion(emotion)
            
            if playlist_id:
                playlist_url = self.playlist_mapper.get_playlist_url(emotion)
                print(f"\n🎵 Found {emotion} playlist!")
                print(f"📱 Click to play: {playlist_url}")
                
                # Try to play via API (Premium only)
                try:
                    if self.spotify.play_playlist(playlist_id):
                        print(f"🎵 Now playing: {emotion} playlist (Premium)")
                    else:
                        print(f"ℹ️ Auto-play requires Premium - use the link above")
                except Exception as e:
                    print(f"ℹ️ Use the link above to play")
                
                self.last_playlist_time = current_time
                return True
            
            # Strategy 2: Search for public playlists
            print(f"\n🔍 Searching for public {emotion} playlists...")
            public_playlists = self.spotify.search_playlists_by_emotion(emotion, limit=3)
            
            if public_playlists:
                print(f"✅ Found {len(public_playlists)} playlists:")
                for i, p in enumerate(public_playlists, 1):
                    print(f"   {i}. {p['name']} (by {p['owner']})")
                    print(f"      {p['url']}")
                
                # Use the first playlist
                playlist = public_playlists[0]
                playlist_id = playlist['id']
                
                print(f"\n🎵 Selected: {playlist['name']}")
                print(f"📱 {playlist['url']}")
                
                # Save this playlist to mapper for future use
                self.playlist_mapper.add_playlist_for_emotion(emotion, playlist_id)
                
                # Try to play
                try:
                    if self.spotify.play_playlist(playlist_id):
                        print(f"🎵 Now playing: {emotion} playlist (Premium)")
                except:
                    pass
                
                self.last_playlist_time = current_time
                return True
            
            # Strategy 3: Show song suggestions
            print(f"\n🔍 Try searching Spotify for these {emotion} songs:")
            songs = self.playlist_mapper.get_songs_for_emotion(emotion, count=5)
            for i, song in enumerate(songs, 1):
                print(f"   {i}. {song}")
            
            self.last_playlist_time = current_time
            return False
            
        except Exception as e:
            print(f"❌ Error in play_music_for_emotion: {e}")
            return False
    
    def run_webcam_player(self):
        """Run real-time emotion detection and music playback"""
        if self.model is None:
            print("❌ Cannot start: Model not loaded")
            print("Please check your model path and file.")
            return
            
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            print("❌ Could not open webcam")
            print("Please check your camera connection and permissions.")
            return
        
        print("\n" + "="*50)
        print("🎥 Webcam opened successfully")
        print("✨ Emotion-based music player started!")
        print("Controls:")
        print("  'q' - Quit")
        print("  's' - Manually switch playlist")
        print("="*50 + "\n")
        
        frame_count = 0
        process_every_n_frames = 5
        
        while True:
            ret, frame = cap.read()
            if not ret:
                print("❌ Failed to capture frame")
                break
            
            # Flip frame horizontally for mirror effect
            frame = cv2.flip(frame, 1)
            
            # Process every few frames for performance
            if frame_count % process_every_n_frames == 0:
                emotion, confidence, face_box = self.detect_emotion_from_frame(frame)
                
                if emotion is not None and face_box:
                    emotion_changed = self.update_emotion_history(emotion)
                    
                    # Draw face box
                    x1, y1, x2, y2 = face_box
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    
                    # Display emotion and confidence
                    if 0 <= emotion < len(self.emotion_labels):
                        emotion_name = self.emotion_labels[emotion]
                        text = f"{emotion_name}: {confidence:.2f}"
                        cv2.putText(frame, text, (x1, y1-10), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
                        
                        # Trigger music change if emotion changed
                        if emotion_changed and self.current_emotion:
                            print(f"\n😊 Emotion changed to: {self.current_emotion}")
                            self.play_music_for_emotion(self.current_emotion)
            
            # Display instructions and current emotion
            cv2.putText(frame, "Q: Quit | S: Switch playlist", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            if self.current_emotion:
                cv2.putText(frame, f"Current: {self.current_emotion}", (10, 60),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            # Show frame
            cv2.imshow('Emotion Music Player', frame)
            
            # Handle key presses
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                print("\n👋 Quitting...")
                break
            elif key == ord('s') and self.current_emotion:
                print("\n🔄 Manual playlist switch")
                self.play_music_for_emotion(self.current_emotion)
            
            frame_count += 1
        
        # Clean up
        cap.release()
        cv2.destroyAllWindows()
        print("\n👋 Goodbye!")

if __name__ == "__main__":
    # Update the default path to your actual model location
    player = EmotionMusicPlayer(model_path='models/saved_models/emotion_model.h5')
    player.run_webcam_player()