"""
Face detection module using OpenCV
"""

import cv2
import numpy as np

class FaceDetector:
    """Face detection using OpenCV Haar Cascade or DNN"""
    
    def __init__(self, method='haar', min_face_size=(50, 50)):
        """
        Initialize face detector
        
        Args:
            method: 'haar' for Haar Cascade, 'dnn' for Deep Neural Network
            min_face_size: Minimum face size to detect (width, height)
        """
        self.method = method
        self.min_face_size = min_face_size
        
        # Initialize face detector based on method
        if method == 'haar':
            # Load Haar Cascade for face detection
            cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
            self.face_cascade = cv2.CascadeClassifier(cascade_path)
            
            if self.face_cascade.empty():
                print("⚠️ Could not load Haar Cascade, trying alternative path...")
                # Alternative path for some systems
                alt_path = '/usr/local/share/opencv4/haarcascades/haarcascade_frontalface_default.xml'
                self.face_cascade = cv2.CascadeClassifier(alt_path)
            
        elif method == 'dnn':
            # Load DNN model for face detection (more accurate but slower)
            self.net = cv2.dnn.readNetFromCaffe(
                'models/deploy.prototxt',  # You'll need these files
                'models/res10_300x300_ssd_iter_140000.caffemodel'
            )
        else:
            raise ValueError(f"Unknown method: {method}. Use 'haar' or 'dnn'")
        
        print(f"✅ FaceDetector initialized with {method} method")
    
    def detect_faces(self, image):
        """
        Detect faces in an image
        
        Args:
            image: BGR image from OpenCV
            
        Returns:
            List of face bounding boxes [x1, y1, x2, y2]
        """
        if image is None:
            return []
        
        if self.method == 'haar':
            return self._detect_faces_haar(image)
        else:
            return self._detect_faces_dnn(image)
    
    def _detect_faces_haar(self, image):
        """Detect faces using Haar Cascade"""
        # Convert to grayscale for Haar cascade
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Detect faces
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=self.min_face_size,
            flags=cv2.CASCADE_SCALE_IMAGE
        )
        
        # Convert from (x, y, w, h) to (x1, y1, x2, y2)
        face_boxes = []
        for (x, y, w, h) in faces:
            face_boxes.append([x, y, x + w, y + h])
        
        return face_boxes
    
    def _detect_faces_dnn(self, image):
        """Detect faces using DNN (more accurate)"""
        h, w = image.shape[:2]
        
        # Create blob from image
        blob = cv2.dnn.blobFromImage(
            cv2.resize(image, (300, 300)),
            1.0,
            (300, 300),
            (104.0, 177.0, 123.0)
        )
        
        # Pass blob through network
        self.net.setInput(blob)
        detections = self.net.forward()
        
        face_boxes = []
        for i in range(detections.shape[2]):
            confidence = detections[0, 0, i, 2]
            
            # Filter by confidence
            if confidence > 0.5:
                # Get bounding box coordinates
                x1 = int(detections[0, 0, i, 3] * w)
                y1 = int(detections[0, 0, i, 4] * h)
                x2 = int(detections[0, 0, i, 5] * w)
                y2 = int(detections[0, 0, i, 6] * h)
                
                # Ensure coordinates are within image bounds
                x1 = max(0, min(x1, w))
                y1 = max(0, min(y1, h))
                x2 = max(0, min(x2, w))
                y2 = max(0, min(y2, h))
                
                # Check minimum size
                if (x2 - x1) >= self.min_face_size[0] and (y2 - y1) >= self.min_face_size[1]:
                    face_boxes.append([x1, y1, x2, y2])
        
        return face_boxes
    
    def get_largest_face(self, faces):
        """
        Get the largest face from list of faces
        
        Args:
            faces: List of face bounding boxes
            
        Returns:
            Largest face bounding box or None
        """
        if not faces:
            return None
        
        return max(faces, key=lambda f: (f[2] - f[0]) * (f[3] - f[1]))
    
    def draw_faces(self, image, faces, color=(0, 255, 0), thickness=2):
        """
        Draw face bounding boxes on image
        
        Args:
            image: Image to draw on
            faces: List of face bounding boxes
            color: BGR color tuple
            thickness: Line thickness
            
        Returns:
            Image with drawn faces
        """
        for (x1, y1, x2, y2) in faces:
            cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness)
        return image
    
    def extract_face(self, image, face_box, target_size=(224, 224)):
        """
        Extract and resize face from image
        
        Args:
            image: Original image
            face_box: Face bounding box [x1, y1, x2, y2]
            target_size: Desired output size (width, height)
            
        Returns:
            Extracted and resized face image
        """
        x1, y1, x2, y2 = map(int, face_box)
        face_img = image[y1:y2, x1:x2]
        
        if target_size:
            face_img = cv2.resize(face_img, target_size)
        
        return face_img
    
    def get_face_center(self, face_box):
        """
        Get center point of face
        
        Args:
            face_box: Face bounding box [x1, y1, x2, y2]
            
        Returns:
            (cx, cy) center coordinates
        """
        x1, y1, x2, y2 = face_box
        cx = (x1 + x2) // 2
        cy = (y1 + y2) // 2
        return (cx, cy)
    
    def get_face_roi(self, image, face_box, padding=0.2):
        """
        Get region of interest around face with padding
        
        Args:
            image: Original image
            face_box: Face bounding box [x1, y1, x2, y2]
            padding: Padding as fraction of face size
            
        Returns:
            Expanded ROI coordinates [x1, y1, x2, y2]
        """
        x1, y1, x2, y2 = face_box
        h, w = image.shape[:2]
        
        # Calculate padding
        face_w = x2 - x1
        face_h = y2 - y1
        pad_w = int(face_w * padding)
        pad_h = int(face_h * padding)
        
        # Apply padding
        x1 = max(0, x1 - pad_w)
        y1 = max(0, y1 - pad_h)
        x2 = min(w, x2 + pad_w)
        y2 = min(h, y2 + pad_h)
        
        return [x1, y1, x2, y2]
    
    def is_face_centered(self, face_box, frame_shape, threshold=0.3):
        """
        Check if face is centered in frame
        
        Args:
            face_box: Face bounding box
            frame_shape: (height, width) of frame
            threshold: How close to center (0-1, lower = stricter)
            
        Returns:
            bool: True if face is centered
        """
        h, w = frame_shape[:2]
        cx, cy = self.get_face_center(face_box)
        
        # Frame center
        frame_cx = w // 2
        frame_cy = h // 2
        
        # Normalized distance from center
        dx = abs(cx - frame_cx) / w
        dy = abs(cy - frame_cy) / h
        
        return dx < threshold and dy < threshold
    
    def get_face_size_score(self, face_box, frame_shape, target_ratio=0.3):
        """
        Get score for face size (0-1, higher = better)
        
        Args:
            face_box: Face bounding box
            frame_shape: (height, width) of frame
            target_ratio: Ideal face size relative to frame
            
        Returns:
            Score between 0 and 1
        """
        h, w = frame_shape[:2]
        face_w = face_box[2] - face_box[0]
        face_h = face_box[3] - face_box[1]
        
        face_ratio = max(face_w / w, face_h / h)
        
        # Score based on how close to target ratio
        score = 1 - min(abs(face_ratio - target_ratio), target_ratio) / target_ratio
        return max(0, min(1, score))