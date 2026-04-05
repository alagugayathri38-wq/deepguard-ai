"""
DeepGuard AI - Video Authenticity Analyzer
Clean, professional design with file size check
"""

import streamlit as st
import cv2
import numpy as np
import tempfile
import os
import time

# ============================================
# PAGE CONFIG
# ============================================
st.set_page_config(
    page_title="DeepGuard AI",
    page_icon="🔍",
    layout="wide"
)

# ============================================
# VIDEO SIZE LIMIT FUNCTION
# ============================================

def check_video_size(uploaded_file, max_size_mb=50):
    """
    Check if video file size exceeds limit
    """
    file_size_bytes = uploaded_file.size
    file_size_mb = file_size_bytes / (1024 * 1024)
    
    if file_size_mb > max_size_mb:
        return False, f"❌ Video size is {file_size_mb:.1f}MB. Please upload video smaller than {max_size_mb}MB."
    else:
        return True, f"✅ Video size: {file_size_mb:.1f}MB (within limit)"

# ============================================
# CLEAN CSS
# ============================================
st.markdown("""
<style>
    .header {
        text-align: center;
        padding: 1.5rem 0;
        border-bottom: 1px solid #e0e0e0;
        margin-bottom: 2rem;
    }
    .header h1 {
        color: #1a1a1a;
        font-size: 2rem;
        margin: 0;
        font-weight: normal;
    }
    .header p {
        color: #666;
        margin-top: 0.3rem;
        font-size: 0.9rem;
    }
    .card-real {
        border: 1px solid #2ecc71;
        background: #ffffff;
        padding: 1.5rem;
        border-radius: 0.5rem;
        text-align: center;
        margin: 1rem 0;
    }
    .card-fake {
        border: 1px solid #e74c3c;
        background: #ffffff;
        padding: 1.5rem;
        border-radius: 0.5rem;
        text-align: center;
        margin: 1rem 0;
    }
    .card-suspicious {
        border: 1px solid #f39c12;
        background: #ffffff;
        padding: 1.5rem;
        border-radius: 0.5rem;
        text-align: center;
        margin: 1rem 0;
    }
    .card-inconclusive {
        border: 1px solid #95a5a6;
        background: #ffffff;
        padding: 1.5rem;
        border-radius: 0.5rem;
        text-align: center;
        margin: 1rem 0;
    }
    .metric {
        background: #f8f9fa;
        padding: 1rem;
        border-radius: 0.5rem;
        text-align: center;
        border: 1px solid #e9ecef;
    }
    .metric-value {
        font-size: 1.5rem;
        font-weight: normal;
        color: #1a1a1a;
        margin: 0;
    }
    .metric-label {
        color: #666;
        font-size: 0.8rem;
        margin: 0;
    }
    .observation-good {
        background: #f0fdf4;
        padding: 0.6rem;
        border-radius: 0.3rem;
        margin: 0.4rem 0;
        color: #166534;
        border-left: 3px solid #22c55e;
    }
    .observation-bad {
        background: #fef2f2;
        padding: 0.6rem;
        border-radius: 0.3rem;
        margin: 0.4rem 0;
        color: #991b1b;
        border-left: 3px solid #ef4444;
    }
    .observation-neutral {
        background: #f8fafc;
        padding: 0.6rem;
        border-radius: 0.3rem;
        margin: 0.4rem 0;
        color: #334155;
        border-left: 3px solid #94a3b8;
    }
    .upload-box {
        border: 2px dashed #cbd5e1;
        border-radius: 0.5rem;
        padding: 2rem;
        text-align: center;
        background: #fafafa;
        margin: 1rem 0;
    }
    .footer {
        text-align: center;
        padding: 1.5rem;
        color: #94a3b8;
        border-top: 1px solid #e2e8f0;
        margin-top: 2rem;
        font-size: 0.8rem;
    }
</style>
""", unsafe_allow_html=True)

# ============================================
# HEADER
# ============================================
st.markdown("""
<div class="header">
    <h1>🔍 DeepGuard AI</h1>
    <p>Video Authenticity Analysis</p>
</div>
""", unsafe_allow_html=True)

# ============================================
# CNN FUNCTIONS
# ============================================

def convolution_2d(image, kernel):
    k_size = kernel.shape[0]
    pad = k_size // 2
    h, w = image.shape
    padded = np.pad(image, pad, mode='constant', constant_values=0)
    output = np.zeros((h, w))
    for i in range(h):
        for j in range(w):
            region = padded[i:i+k_size, j:j+k_size]
            output[i, j] = np.sum(region * kernel)
    return output

def relu_activation(x):
    return np.maximum(0, x)

def max_pooling(feature_map, pool_size=2):
    h, w = feature_map.shape
    out_h = h // pool_size
    out_w = w // pool_size
    pooled = np.zeros((out_h, out_w))
    for i in range(out_h):
        for j in range(out_w):
            region = feature_map[i*pool_size:(i+1)*pool_size, j*pool_size:(j+1)*pool_size]
            pooled[i, j] = np.max(region)
    return pooled

def extract_cnn_features(face):
    if len(face.shape) == 3:
        gray = np.mean(face, axis=2)
    else:
        gray = face
    
    edge_kernel = np.array([[-1, -1, -1], [-1, 8, -1], [-1, -1, -1]])
    sharpen_kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
    blur_kernel = np.ones((5, 5)) / 25
    
    edge_features = convolution_2d(gray, edge_kernel)
    edge_features = relu_activation(edge_features)
    edge_features = max_pooling(edge_features)
    
    sharpen_features = convolution_2d(gray, sharpen_kernel)
    sharpen_features = relu_activation(sharpen_features)
    sharpen_features = max_pooling(sharpen_features)
    
    blur_features = convolution_2d(gray, blur_kernel)
    blur_features = relu_activation(blur_features)
    blur_features = max_pooling(blur_features)
    
    return {
        'edge_mean': np.mean(edge_features),
        'edge_std': np.std(edge_features),
        'sharpen_mean': np.mean(sharpen_features),
        'sharpen_std': np.std(sharpen_features),
        'blur_mean': np.mean(blur_features),
        'blur_std': np.std(blur_features)
    }

def extract_faces(video_path, num_frames=12):
    faces = []
    cap = cv2.VideoCapture(video_path)
    
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    )
    
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames == 0:
        return np.array([])
    
    step = max(1, total_frames // num_frames)
    frame_count = 0
    
    while len(faces) < num_frames and frame_count < total_frames:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_count)
        ret, frame = cap.read()
        if not ret:
            break
        
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        detected = face_cascade.detectMultiScale(gray, 1.1, 5)
        
        if len(detected) > 0:
            x, y, w, h = max(detected, key=lambda rect: rect[2] * rect[3])
            face = frame[y:y+h, x:x+w]
            face = cv2.resize(face, (128, 128))
            face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
            faces.append(face)
        
        frame_count += step
    
    cap.release()
    
    while len(faces) < num_frames:
        faces.append(np.zeros((128, 128, 3)))
    
    return np.array(faces[:num_frames])

def analyze_video(faces):
    if len(faces) == 0 or np.sum(faces[0]) == 0:
        return "INCONCLUSIVE", 0.5, ["No face detected in video."], 0, 0
    
    all_features = []
    valid_faces = 0
    
    for face in faces[:10]:
        if np.sum(face) > 0:
            features = extract_cnn_features(face)
            all_features.append(features)
            valid_faces += 1
    
    if valid_faces == 0:
        return "INCONCLUSIVE", 0.5, ["Could not extract facial features."], 0, 0
    
    edge_means = [f['edge_mean'] for f in all_features]
    sharpen_means = [f['sharpen_mean'] for f in all_features]
    blur_means = [f['blur_mean'] for f in all_features]
    
    edge_variance = np.std(edge_means) if len(edge_means) > 1 else 0
    sharpen_mean = np.mean(sharpen_means) if sharpen_means else 0
    blur_variance = np.std(blur_means) if len(blur_means) > 1 else 0
    
    reasons = []
    fake_score = 0
    
    if edge_variance < 15:
        reasons.append("Natural edge patterns detected")
    else:
        reasons.append("Unusual edge variance detected")
        fake_score += 0.3
    
    if 20 < sharpen_mean < 80:
        reasons.append("Natural sharpness levels")
    elif sharpen_mean < 15:
        reasons.append("Unusually blurry - possible AI generation")
        fake_score += 0.35
    elif sharpen_mean > 120:
        reasons.append("Artificially sharp - possible manipulation")
        fake_score += 0.35
    else:
        reasons.append("Acceptable sharpness range")
    
    if blur_variance < 10:
        reasons.append("Consistent blur patterns")
    else:
        reasons.append("Inconsistent blur detected")
        fake_score += 0.25
    
    texture_scores = []
    for face in faces[:8]:
        if np.sum(face) > 0:
            gray = np.mean(face, axis=2)
            texture = np.std(gray)
            texture_scores.append(texture)
    
    if texture_scores:
        texture_std = np.std(texture_scores)
        if texture_std < 15:
            reasons.append("Consistent facial texture")
        else:
            reasons.append("Inconsistent texture patterns")
            fake_score += 0.2
    
    confidence = min(0.95, fake_score)
    
    if confidence < 0.35:
        verdict = "REAL"
        final_confidence = 1 - confidence
        reasons.insert(0, "This person appears to be REAL / AUTHENTIC")
    elif confidence < 0.55:
        verdict = "SUSPICIOUS"
        final_confidence = confidence
        reasons.insert(0, "This video shows SUSPICIOUS patterns")
    else:
        verdict = "FAKE"
        final_confidence = confidence
        reasons.insert(0, "This person appears to be FAKE / MANIPULATED")
    
    return verdict, final_confidence, reasons, sharpen_mean, valid_faces

# ============================================
# MAIN APP
# ============================================

st.markdown('<div class="upload-box">', unsafe_allow_html=True)
st.markdown("### Upload Video")
st.caption("⚠️ Maximum file size: 50MB")

uploaded_file = st.file_uploader(
    "Choose a video file (MP4, AVI, MOV)",
    type=['mp4', 'avi', 'mov'],
    label_visibility="collapsed"
)
st.markdown('</div>', unsafe_allow_html=True)

col1, col2, col3 = st.columns(3)
with col1:
    st.caption("Face should be visible")
with col2:
    st.caption("Good lighting helps")
with col3:
    st.caption("5-20 seconds recommended")

if uploaded_file is not None:
    # CHECK FILE SIZE FIRST
    is_valid, size_message = check_video_size(uploaded_file, max_size_mb=50)
    
    if not is_valid:
        st.error(size_message)
    else:
        st.success(size_message)
        
        with tempfile.NamedTemporaryFile(delete=False, suffix='.mp4') as tmp:
            tmp.write(uploaded_file.read())
            video_path = tmp.name
        
        st.markdown("---")
        st.markdown("### Video Preview")
        st.video(video_path)
        
        col1, col2, col3 = st.columns([1, 2, 1])
        with col2:
            analyze_btn = st.button("Analyze Video", type="primary", use_container_width=True)
        
        if analyze_btn:
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            status_text.text("Extracting faces...")
            progress_bar.progress(25)
            faces = extract_faces(video_path)
            
            status_text.text("Analyzing with CNN...")
            progress_bar.progress(50)
            verdict, confidence, reasons, sharpness, face_count = analyze_video(faces)
            
            status_text.text("Generating report...")
            progress_bar.progress(75)
            time.sleep(0.3)
            progress_bar.progress(100)
            status_text.text("Complete")
            time.sleep(0.5)
            status_text.empty()
            progress_bar.empty()
            
            st.markdown("---")
            st.markdown("## Analysis Result")
            
            if verdict == "REAL":
                st.markdown(f"""
                <div class="card-real">
                    <h2 style="margin:0; color:#1a1a1a;">✅ REAL / AUTHENTIC</h2>
                    <p style="margin:0.5rem 0 0 0; color:#555;">This person appears genuine</p>
                </div>
                """, unsafe_allow_html=True)
            elif verdict == "FAKE":
                st.markdown(f"""
                <div class="card-fake">
                    <h2 style="margin:0; color:#1a1a1a;">❌ FAKE / MANIPULATED</h2>
                    <p style="margin:0.5rem 0 0 0; color:#555;">This person appears to be manipulated</p>
                </div>
                """, unsafe_allow_html=True)
            elif verdict == "SUSPICIOUS":
                st.markdown(f"""
                <div class="card-suspicious">
                    <h2 style="margin:0; color:#1a1a1a;">⚠️ SUSPICIOUS</h2>
                    <p style="margin:0.5rem 0 0 0; color:#555;">Further verification recommended</p>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="card-inconclusive">
                    <h2 style="margin:0; color:#1a1a1a;">❓ INCONCLUSIVE</h2>
                    <p style="margin:0.5rem 0 0 0; color:#555;">No clear face detected</p>
                </div>
                """, unsafe_allow_html=True)
            
            col1, col2, col3 = st.columns(3)
            
            confidence_percent = int((1 - confidence) * 100) if verdict == "REAL" else int(confidence * 100)
            
            with col1:
                st.markdown(f"""
                <div class="metric">
                    <p class="metric-value">{confidence_percent}%</p>
                    <p class="metric-label">Confidence</p>
                </div>
                """, unsafe_allow_html=True)
            
            with col2:
                st.markdown(f"""
                <div class="metric">
                    <p class="metric-value">{face_count}</p>
                    <p class="metric-label">Faces Detected</p>
                </div>
                """, unsafe_allow_html=True)
            
            with col3:
                quality = "Good" if 30 < sharpness < 100 else "Fair" if 15 < sharpness < 150 else "Poor"
                st.markdown(f"""
                <div class="metric">
                    <p class="metric-value">{quality}</p>
                    <p class="metric-label">Video Quality</p>
                </div>
                """, unsafe_allow_html=True)
            
            if verdict == "REAL":
                st.caption(f"Authenticity Score: {confidence_percent}%")
                st.progress(confidence_percent / 100)
            elif verdict == "FAKE":
                st.caption(f"Manipulation Score: {confidence_percent}%")
                st.progress(confidence_percent / 100)
            else:
                st.caption(f"Confidence: {confidence_percent}%")
                st.progress(confidence_percent / 100)
            
            st.markdown("### Analysis Details")
            
            for reason in reasons:
                if "REAL" in reason or "Authentic" in reason or "Natural" in reason or "consistent" in reason.lower():
                    st.markdown(f'<div class="observation-good">✓ {reason}</div>', unsafe_allow_html=True)
                elif "FAKE" in reason or "manipulation" in reason or "Unusual" in reason:
                    st.markdown(f'<div class="observation-bad">⚠ {reason}</div>', unsafe_allow_html=True)
                else:
                    st.markdown(f'<div class="observation-neutral">ℹ {reason}</div>', unsafe_allow_html=True)
            
            valid_faces = [f for f in faces if np.sum(f) > 0]
            if valid_faces:
                st.markdown("### Faces Detected in Video")
                cols = st.columns(4)
                for i, face in enumerate(valid_faces[:8]):
                    with cols[i % 4]:
                        st.image(face.astype(np.uint8), caption=f"Frame {i+1}", use_container_width=True)
            else:
                st.markdown('<div class="observation-neutral">ℹ No human face detected. The video may contain animals, birds, or other content.</div>', unsafe_allow_html=True)
            
            st.markdown("---")
            if verdict == "REAL":
                st.info("The person in this video appears to be real. No significant manipulation detected.")
            elif verdict == "FAKE":
                st.warning("The person in this video shows signs of manipulation. Please verify the source.")
            elif verdict == "SUSPICIOUS":
                st.warning("This video shows some suspicious patterns. Additional verification recommended.")
            else:
                st.info("No clear human face was detected.")
        
        os.unlink(video_path)

# ============================================
# FOOTER
# ============================================
st.markdown("""
<div class="footer">
    <p>DeepGuard AI | Video Authenticity Analysis</p>
</div>
""", unsafe_allow_html=True)