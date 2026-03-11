"""
Real-time emotion detection from webcam
"""

import cv2
import numpy as np
import sys
import os
from datetime import datetime
import argparse

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

from src.inference.face_detector import FaceDetector
from src.inference.emotion_predictor import EmotionPredictor

class RealTimeEmotionDetector:
    """Real-time emotion detection from webcam"""
    
    def __init__(self, model_path='models/saved_models/best_model.h5',  # Updated default path
                 model_type='full',  # ADD THIS parameter
                 detection_method='haar',
                 use_smoothing=True):
        """
        Initialize real-time emotion detector
        
        Args:
            model_path: Path to trained model
            model_type: Type of model ('full', 'lightweight', 'simple')  # ADD THIS
            detection_method: 'haar' or 'dnn'
            use_smoothing: Whether to use temporal smoothing
        """
        self.face_detector = FaceDetector(method=detection_method)
        # Pass model_type to EmotionPredictor
        self.emotion_predictor = EmotionPredictor(model_path, model_type=model_type)
        self.use_smoothing = use_smoothing
        
        self.cap = None
        self.is_running = False
        self.current_emotion = None
        self.emotion_history = []
        self.frame_count = 0
        
    def start_webcam(self, camera_id=0, width=640, height=480):
        """Start webcam capture"""
        self.cap = cv2.VideoCapture(camera_id)
        
        # Set resolution
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        
        if not self.cap.isOpened():
            raise Exception("Could not open webcam")
        
        self.is_running = True
        print(f"Webcam started successfully ({width}x{height})")
        
    def stop_webcam(self):
        """Stop webcam capture"""
        self.is_running = False
        if self.cap:
            self.cap.release()
        cv2.destroyAllWindows()
        print("Webcam stopped")
        
    def process_frame(self, frame):
        """
        Process single frame: detect faces and predict emotions
        
        Args:
            frame: Input frame
            
        Returns:
            processed_frame: Frame with annotations
            results: List of detection results
        """
        # Detect faces
        faces, gray = self.face_detector.detect(frame)
        
        results = []
        for face_coords in faces:
            # Extract face region
            face_input, face_roi = self.face_detector.extract_face_region(
                frame, face_coords, gray
            )
            
            # Predict emotion
            if self.use_smoothing:
                emotion, confidence, probs = self.emotion_predictor.predict_smooth(face_input)
            else:
                emotion, confidence, probs = self.emotion_predictor.predict(face_input)
            
            # Store result
            result = {
                'face_coords': face_coords,
                'emotion': emotion,
                'confidence': float(confidence),
                'probabilities': probs.tolist() if hasattr(probs, 'tolist') else probs,
                'timestamp': datetime.now()
            }
            results.append(result)
            
            # Draw on frame
            frame = self.face_detector.draw_face_box(
                frame, face_coords, emotion, confidence
            )
        
        # Update current emotion (use first face if multiple)
        if results:
            self.current_emotion = results[0]['emotion']
            self.emotion_history.append({
                'timestamp': datetime.now(),
                'emotion': self.current_emotion,
                'num_faces': len(results)
            })
        else:
            self.current_emotion = None
        
        return frame, results
    
    def add_overlay_info(self, frame, results):
        """Add performance info and stats to frame"""
        h, w = frame.shape[:2]
        
        # Add FPS and performance info
        face_stats = self.face_detector.get_performance_stats()
        emotion_stats = self.emotion_predictor.get_performance_stats()
        
        if face_stats:
            fps_text = f"FPS: {face_stats.get('fps', 0):.1f}"
            cv2.putText(frame, fps_text, (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        
        # Add emotion info
        if results:
            emotion = results[0]['emotion']
            confidence = results[0]['confidence']
            emoji = self.emotion_predictor.get_emotion_emoji(emotion)
            
            emotion_text = f"{emoji} {emotion} ({confidence:.2f})"
            cv2.putText(frame, emotion_text, (10, 60),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, 
                       self.emotion_predictor.get_emotion_color(emotion), 2)
        
        # Add face count
        face_count = len(results)
        cv2.putText(frame, f"Faces: {face_count}", (10, 90),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        
        # Add timestamp
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        cv2.putText(frame, timestamp, (w - 200, h - 20),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        
        return frame
    
    def run(self, callback=None):
        """Main loop for real-time emotion detection"""
        if not self.cap:
            self.start_webcam()
        
        print("\nReal-time emotion detection started.")
        print("Controls:")
        print("  'q' - Quit")
        print("  's' - Save screenshot")
        print("  'r' - Reset history")
        print("-" * 40)
        
        screenshot_count = 0
        
        while self.is_running:
            # Read frame
            ret, frame = self.cap.read()
            if not ret:
                print("Failed to grab frame")
                break
            
            self.frame_count += 1
            
            # Process frame
            processed_frame, results = self.process_frame(frame)
            
            # Add overlay info
            processed_frame = self.add_overlay_info(processed_frame, results)
            
            # Call callback if provided
            if callback and results:
                callback(results[0])
            
            # Display frame
            cv2.imshow('Emotion-Based Music Player - Real Time Detection', processed_frame)
            
            # Handle keyboard input
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                # Save screenshot
                screenshot_count += 1
                filename = f"screenshot_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
                cv2.imwrite(filename, processed_frame)
                print(f"Screenshot saved: {filename}")
            elif key == ord('r'):
                # Reset history
                self.emotion_predictor.reset_history()
                self.emotion_history = []
                print("History reset")
        
        self.stop_webcam()
        
    def get_emotion_stats(self):
        """Get statistics about detected emotions"""
        if not self.emotion_history:
            return {}
        
        emotions = [h['emotion'] for h in self.emotion_history if h['emotion']]
        total = len(emotions)
        
        if total == 0:
            return {}
        
        stats = {}
        for emotion in set(emotions):
            count = emotions.count(emotion)
            stats[emotion] = {
                'count': count,
                'percentage': (count / total) * 100
            }
        
        return stats
    
    def print_session_summary(self):
        """Print summary of detection session"""
        print("\n" + "="*50)
        print("SESSION SUMMARY")
        print("="*50)
        print(f"Total frames processed: {self.frame_count}")
        
        # Emotion statistics
        stats = self.get_emotion_stats()
        if stats:
            print("\nEmotion Distribution:")
            for emotion, data in stats.items():
                print(f"  {emotion}: {data['count']} times ({data['percentage']:.1f}%)")
        
        # Performance statistics
        face_stats = self.face_detector.get_performance_stats()
        emotion_stats = self.emotion_predictor.get_performance_stats()
        
        print("\nPerformance:")
        if face_stats:
            print(f"  Face Detection FPS: {face_stats.get('fps', 0):.1f}")
            print(f"  Detection Time: {face_stats.get('mean_detection_ms', 0):.1f}ms")
        if emotion_stats:
            print(f"  Inference FPS: {emotion_stats.get('fps', 0):.1f}")
            print(f"  Inference Time: {emotion_stats.get('mean_inference_ms', 0):.1f}ms")

def main():
    parser = argparse.ArgumentParser(description='Run real-time emotion detection')
    parser.add_argument('--model', type=str, default='models/saved_models/best_model.h5',  # Updated path
                       help='Path to trained model')
    parser.add_argument('--model_type', type=str, default='full',  # ADD THIS
                       choices=['full', 'lightweight', 'simple'],
                       help='Model type: full, lightweight, or simple')
    parser.add_argument('--method', type=str, default='haar',
                       choices=['haar', 'dnn'],
                       help='Face detection method')
    parser.add_argument('--no-smoothing', action='store_true',
                       help='Disable temporal smoothing')
    parser.add_argument('--camera', type=int, default=0,  # ADD THIS
                       help='Camera device ID')
    args = parser.parse_args()
    
    detector = RealTimeEmotionDetector(
        model_path=args.model,
        model_type=args.model_type,  # Pass model_type
        detection_method=args.method,
        use_smoothing=not args.no_smoothing
    )
    
    # Define callback for emotion updates
    def on_emotion_detected(result):
        print(f"\rDetected: {result['emotion']} ({result['confidence']:.2f})", end="")
    
    try:
        # Pass camera ID to run method
        detector.start_webcam(camera_id=args.camera)
        detector.run(callback=on_emotion_detected)
    except KeyboardInterrupt:
        print("\n\nStopping...")
    finally:
        detector.stop_webcam()
        detector.print_session_summary()

if __name__ == "__main__":
    main()