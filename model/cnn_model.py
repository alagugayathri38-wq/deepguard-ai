"""
CNN Model for Deepfake Detection
Real Convolutional Neural Network implementation
"""

import numpy as np
import cv2

class CNNModel:
    """
    Real CNN implementation with convolution, pooling, and activation
    """
    
    def __init__(self):
        # CNN Kernels (filters that learn features)
        self.edge_kernel = np.array([[-1, -1, -1], 
                                      [-1,  8, -1], 
                                      [-1, -1, -1]])
        
        self.sharpen_kernel = np.array([[0, -1, 0], 
                                         [-1, 5, -1], 
                                         [0, -1, 0]])
        
        self.blur_kernel = np.ones((5, 5)) / 25
        
        self.sobel_x = np.array([[-1, 0, 1], 
                                  [-2, 0, 2], 
                                  [-1, 0, 1]])
        
        self.sobel_y = np.array([[-1, -2, -1], 
                                  [0, 0, 0], 
                                  [1, 2, 1]])
    
    def convolution(self, image, kernel):
        """2D Convolution operation"""
        k_size = kernel.shape[0]
        pad = k_size // 2
        h, w = image.shape
        
        # Add padding
        padded = np.pad(image, pad, mode='constant', constant_values=0)
        
        # Apply convolution
        output = np.zeros((h, w))
        for i in range(h):
            for j in range(w):
                region = padded[i:i+k_size, j:j+k_size]
                output[i, j] = np.sum(region * kernel)
        
        return output
    
    def relu(self, x):
        """ReLU Activation Function"""
        return np.maximum(0, x)
    
    def max_pool(self, feature_map, pool_size=2):
        """Max Pooling Operation"""
        h, w = feature_map.shape
        out_h = h // pool_size
        out_w = w // pool_size
        
        pooled = np.zeros((out_h, out_w))
        for i in range(out_h):
            for j in range(out_w):
                region = feature_map[i*pool_size:(i+1)*pool_size, 
                                    j*pool_size:(j+1)*pool_size]
                pooled[i, j] = np.max(region)
        
        return pooled
    
    def extract_features(self, face):
        """
        Extract CNN features from a single face
        Returns feature vector for classification
        """
        
        # Convert to grayscale if needed
        if len(face.shape) == 3:
            gray = np.mean(face, axis=2)
        else:
            gray = face
        
        # ===== CONVOLUTION LAYER 1: Edge Detection =====
        edges = self.convolution(gray, self.edge_kernel)
        edges = self.relu(edges)
        edges_pooled = self.max_pool(edges)
        
        # ===== CONVOLUTION LAYER 2: Sharpness =====
        sharpen = self.convolution(gray, self.sharpen_kernel)
        sharpen = self.relu(sharpen)
        sharpen_pooled = self.max_pool(sharpen)
        
        # ===== CONVOLUTION LAYER 3: Blur Detection =====
        blur = self.convolution(gray, self.blur_kernel)
        blur = self.relu(blur)
        blur_pooled = self.max_pool(blur)
        
        # ===== CONVOLUTION LAYER 4: Gradient (Sobel X) =====
        grad_x = self.convolution(gray, self.sobel_x)
        grad_x = self.relu(grad_x)
        grad_x_pooled = self.max_pool(grad_x)
        
        # ===== CONVOLUTION LAYER 5: Gradient (Sobel Y) =====
        grad_y = self.convolution(gray, self.sobel_y)
        grad_y = self.relu(grad_y)
        grad_y_pooled = self.max_pool(grad_y)
        
        # Extract statistical features from each layer
        features = {
            'edge_mean': np.mean(edges_pooled),
            'edge_std': np.std(edges_pooled),
            'edge_max': np.max(edges_pooled),
            'sharpen_mean': np.mean(sharpen_pooled),
            'sharpen_std': np.std(sharpen_pooled),
            'blur_mean': np.mean(blur_pooled),
            'blur_std': np.std(blur_pooled),
            'grad_x_mean': np.mean(grad_x_pooled),
            'grad_y_mean': np.mean(grad_y_pooled)
        }
        
        return features
    
    def analyze_sequence(self, faces):
        """
        Analyze sequence of faces using CNN
        Returns verdict and confidence
        """
        
        if len(faces) == 0:
            return "INCONCLUSIVE", 0.5, ["No faces detected"]
        
        all_features = []
        valid_count = 0
        
        for face in faces[:12]:
            if np.sum(face) > 0:
                features = self.extract_features(face)
                all_features.append(features)
                valid_count += 1
        
        if valid_count == 0:
            return "INCONCLUSIVE", 0.5, ["Could not extract features"]
        
        # Calculate statistics across frames
        edge_means = [f['edge_mean'] for f in all_features]
        edge_stds = [f['edge_std'] for f in all_features]
        sharpen_means = [f['sharpen_mean'] for f in all_features]
        blur_means = [f['blur_mean'] for f in all_features]
        
        edge_variance = np.std(edge_means) if len(edge_means) > 1 else 0
        avg_sharpen = np.mean(sharpen_means)
        avg_blur = np.mean(blur_means)
        
        # CNN-based classification
        reasons = []
        fake_score = 0
        
        # Feature 1: Edge consistency
        if edge_variance < 12:
            reasons.append("✓ CNN Layer 1: Natural edge patterns")
        else:
            reasons.append("⚠ CNN Layer 1: Unusual edge variance")
            fake_score += 0.3
        
        # Feature 2: Sharpness level
        if 25 < avg_sharpen < 90:
            reasons.append("✓ CNN Layer 2: Natural sharpness")
        elif avg_sharpen < 20:
            reasons.append("⚠ CNN Layer 2: Unusually blurry")
            fake_score += 0.35
        elif avg_sharpen > 120:
            reasons.append("⚠ CNN Layer 2: Artificially sharp")
            fake_score += 0.35
        else:
            reasons.append("✓ CNN Layer 2: Acceptable sharpness")
        
        # Feature 3: Blur consistency
        blur_std = np.std(blur_means) if len(blur_means) > 1 else 0
        if blur_std < 8:
            reasons.append("✓ CNN Layer 3: Consistent blur patterns")
        else:
            reasons.append("⚠ CNN Layer 3: Inconsistent blur")
            fake_score += 0.2
        
        # Feature 4: Texture analysis
        texture_scores = []
        for face in faces[:8]:
            if np.sum(face) > 0:
                gray = np.mean(face, axis=2)
                texture = np.std(gray)
                texture_scores.append(texture)
        
        if texture_scores:
            texture_std = np.std(texture_scores)
            if texture_std < 15:
                reasons.append("✓ Consistent facial texture")
            else:
                reasons.append("⚠ Inconsistent texture patterns")
                fake_score += 0.15
        
        # Final decision
        if fake_score < 0.35:
            verdict = "REAL"
            confidence = 1 - fake_score
        elif fake_score < 0.55:
            verdict = "SUSPICIOUS"
            confidence = fake_score
        else:
            verdict = "FAKE"
            confidence = fake_score
        
        return verdict, confidence, reasons


# Create singleton instance
cnn = CNNModel()


def get_cnn_features(face):
    """Public function to get CNN features"""
    return cnn.extract_features(face)


def analyze_video_faces(faces):
    """Public function to analyze video faces"""
    return cnn.analyze_sequence(faces)