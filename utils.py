"""
Utility functions for AI Fitness Tracker.
Provides angle calculations, coordinate extraction, body orientation analysis,
velocity tracking, and enhanced YOLO pose drawing.
"""

import numpy as np
import cv2


# ─────────────────────────────────────────────
# Angle & Distance Calculations
# ─────────────────────────────────────────────

def calculate_angle(a, b, c):
    """Calculate the angle between three points (a, b, c) with b as vertex."""
    a = np.array(a[:2], dtype=np.float64)
    b = np.array(b[:2], dtype=np.float64)
    c = np.array(c[:2], dtype=np.float64)
    
    ba = a - b
    bc = c - b
    
    norm_ba = np.linalg.norm(ba)
    norm_bc = np.linalg.norm(bc)
    
    if norm_ba < 1e-6 or norm_bc < 1e-6:
        return 0.0
    
    cosine = np.dot(ba, bc) / (norm_ba * norm_bc)
    cosine = np.clip(cosine, -1.0, 1.0)
    angle = np.degrees(np.arccos(cosine))
    
    return angle


def calculate_angle_with_confidence(a, b, c, keypoints=None) -> tuple:
    """Calculate angle and return (angle, confidence) based on keypoint visibility."""
    angle = calculate_angle(a, b, c)
    
    # If we have raw keypoint data with confidence scores (YOLO format: x, y, conf)
    confidence = 1.0
    if keypoints is not None:
        confs = []
        for pt in [a, b, c]:
            if len(pt) >= 3:
                confs.append(float(pt[2]))
        if confs:
            confidence = min(confs)  # Weakest link
    
    return angle, confidence


def get_distance(p1, p2):
    """Calculate Euclidean distance between two points."""
    return np.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)


def normalize_skeleton(keypoints, user_ratios=None):
    """
    Normalize skeleton: center at hips and scale by torso height.
    Optionally applies user-specific ratios to personalize the skeleton.
    """
    if keypoints is None or len(keypoints) == 0:
        return None
        
    # Get hip center for translation normalization
    l_hip = keypoints[11][:2]
    r_hip = keypoints[12][:2]
    hip_center = (l_hip + r_hip) / 2
    
    # Get torso height for scale normalization
    l_shoulder = keypoints[5][:2]
    r_shoulder = keypoints[6][:2]
    shoulder_center = (l_shoulder + r_shoulder) / 2
    
    torso_height = np.linalg.norm(shoulder_center - hip_center)
    if torso_height < 1e-6:
        torso_height = 1.0 # Avoid division by zero
        
    # Standardize: (Points - HipCenter) / TorsoHeight
    coords = keypoints[:, :2].copy()
    normalized = (coords - hip_center) / torso_height
    
    # ─── Skeleton Personalization ───
    if user_ratios:
        # If user has unique ratios, we "warp" the space to normalize their morphology
        # This ensures that "Down" position for a long-legged person looks similar to a short-legged one
        t_ratio = user_ratios.get("thigh_ratio", 1.0)
        c_ratio = user_ratios.get("calf_ratio", 1.0)
        
        # Adjust Legs (indices 13-16: knees and ankles)
        # We scale the vertical distance from hip to knee/ankle
        for idx in [13, 14]: # Knees
            normalized[idx][1] /= t_ratio # Normalize Y by thigh length
        for idx in [15, 16]: # Ankles
            normalized[idx][1] /= (t_ratio + c_ratio) # Normalize Y by total leg length

    # Flatten for similarity calculation
    return normalized.flatten()


def get_cosine_similarity(vec1, vec2):
    """Calculate cosine similarity between two vectors using numpy."""
    if vec1 is None or vec2 is None:
        return 0.0
    
    # Cosine Similarity = (A . B) / (||A|| * ||B||)
    norm1 = np.linalg.norm(vec1)
    norm2 = np.linalg.norm(vec2)
    
    if norm1 < 1e-6 or norm2 < 1e-6:
        return 0.0
        
    return np.dot(vec1, vec2) / (norm1 * norm2)


def get_body_ratio(keypoints):
    """Calculate user-specific body ratios (e.g., thigh-to-torso) for adaptation."""
    if keypoints is None or len(keypoints) == 0:
        return None
        
    l_hip = keypoints[11][:2]
    l_knee = keypoints[13][:2]
    l_ankle = keypoints[15][:2]
    l_sh = keypoints[5][:2]
    
    thigh_len = np.linalg.norm(l_hip - l_knee)
    calf_len = np.linalg.norm(l_knee - l_ankle)
    torso_len = np.linalg.norm(l_sh - l_hip)
    
    if torso_len < 1e-6:
        return {"thigh_ratio": 1.0, "calf_ratio": 1.0}
        
    return {
        "thigh_ratio": thigh_len / torso_len,
        "calf_ratio": calf_len / torso_len
    }



# ─────────────────────────────────────────────
# YOLO Keypoint Mapping & Extraction
# ─────────────────────────────────────────────

YOLO_LANDMARKS = {
    "nose": 0,
    "left_eye": 1, "right_eye": 2,
    "left_ear": 3, "right_ear": 4,
    "left_shoulder": 5, "right_shoulder": 6,
    "left_elbow": 7, "right_elbow": 8,
    "left_wrist": 9, "right_wrist": 10,
    "left_hip": 11, "right_hip": 12,
    "left_knee": 13, "right_knee": 14,
    "left_ankle": 15, "right_ankle": 16,
}


def get_yolo_coords(keypoints, name):
    """Extract [x, y, confidence] from YOLO keypoint array."""
    idx = YOLO_LANDMARKS.get(name)
    if idx is None:
        return [0.0, 0.0, 0.0]
    kp = keypoints[idx]
    if len(kp) >= 3:
        return [float(kp[0]), float(kp[1]), float(kp[2])]
    return [float(kp[0]), float(kp[1]), 0.0]


def get_bilateral_coords(keypoints, landmark_base):
    """Average left and right side coordinates for symmetry analysis.
    e.g., landmark_base='shoulder' returns average of left_shoulder and right_shoulder.
    """
    left = get_yolo_coords(keypoints, f"left_{landmark_base}")
    right = get_yolo_coords(keypoints, f"right_{landmark_base}")
    
    # Only average if both have reasonable confidence
    if left[2] > 0.3 and right[2] > 0.3:
        return [
            (left[0] + right[0]) / 2,
            (left[1] + right[1]) / 2,
            (left[2] + right[2]) / 2,
        ]
    elif left[2] > right[2]:
        return left
    else:
        return right


# ─────────────────────────────────────────────
# Body Orientation Analysis
# ─────────────────────────────────────────────

def get_body_orientation(keypoints) -> str:
    """Determine if the person is standing, lying, or bent.
    
    Returns: 'standing', 'lying', 'bent', or 'unknown'
    """
    shoulder = get_bilateral_coords(keypoints, "shoulder")
    hip = get_bilateral_coords(keypoints, "hip")
    ankle = get_bilateral_coords(keypoints, "ankle")
    
    if shoulder[2] < 0.3 or hip[2] < 0.3:
        return "unknown"
    
    # Vertical span vs horizontal span
    vertical_span = abs(shoulder[1] - ankle[1]) if ankle[2] > 0.3 else abs(shoulder[1] - hip[1])
    horizontal_span = abs(shoulder[0] - ankle[0]) if ankle[2] > 0.3 else abs(shoulder[0] - hip[0])
    
    if vertical_span < 1e-6 and horizontal_span < 1e-6:
        return "unknown"
    
    ratio = horizontal_span / max(vertical_span, 1e-6)
    
    if ratio > 1.5:
        return "lying"  # Horizontal (push-ups, planks)
    elif ratio < 0.6:
        # Check if bent
        if ankle[2] > 0.3:
            hip_angle = calculate_angle(shoulder, hip, ankle)
            if hip_angle < 140:
                return "bent"
        return "standing"
    else:
        return "bent"


# ─────────────────────────────────────────────
# Velocity Tracking
# ─────────────────────────────────────────────

class VelocityTracker:
    """Track joint movement velocity between frames for motion classification."""
    
    def __init__(self, smoothing_window=5):
        self.prev_keypoints = None
        self.velocities = {}
        self.smoothing_window = smoothing_window
        self.history = {}  # Per-joint velocity history
    
    def update(self, keypoints):
        """Calculate per-joint velocities from frame-to-frame motion."""
        if self.prev_keypoints is None:
            self.prev_keypoints = keypoints.copy()
            return {}
        
        velocities = {}
        for name, idx in YOLO_LANDMARKS.items():
            curr = keypoints[idx]
            prev = self.prev_keypoints[idx]
            
            if len(curr) >= 3 and curr[2] > 0.3 and len(prev) >= 3 and prev[2] > 0.3:
                dx = float(curr[0] - prev[0])
                dy = float(curr[1] - prev[1])
                vel = np.sqrt(dx**2 + dy**2)
                
                # Smooth velocity
                if name not in self.history:
                    self.history[name] = []
                self.history[name].append(vel)
                if len(self.history[name]) > self.smoothing_window:
                    self.history[name].pop(0)
                
                velocities[name] = sum(self.history[name]) / len(self.history[name])
        
        self.prev_keypoints = keypoints.copy()
        self.velocities = velocities
        return velocities
    
    def get_overall_velocity(self) -> float:
        """Get average velocity across all tracked joints."""
        if not self.velocities:
            return 0.0
        return sum(self.velocities.values()) / len(self.velocities)
    
    def get_upper_body_velocity(self) -> float:
        """Get average velocity of upper body joints."""
        upper = ["left_wrist", "right_wrist", "left_elbow", "right_elbow", "left_shoulder", "right_shoulder"]
        vals = [self.velocities.get(j, 0) for j in upper]
        return sum(vals) / max(len(vals), 1)
    
    def get_lower_body_velocity(self) -> float:
        """Get average velocity of lower body joints."""
        lower = ["left_knee", "right_knee", "left_ankle", "right_ankle", "left_hip", "right_hip"]
        vals = [self.velocities.get(j, 0) for j in lower]
        return sum(vals) / max(len(vals), 1)
    
    def reset(self):
        """Reset tracking state."""
        self.prev_keypoints = None
        self.velocities = {}
        self.history = {}


# ─────────────────────────────────────────────
# Enhanced YOLO Pose Drawing
# ─────────────────────────────────────────────

# Skeleton connections for YOLO 17-keypoint model
YOLO_SKELETON = [
    (5, 6),   # shoulders
    (5, 7),   # left shoulder → left elbow
    (7, 9),   # left elbow → left wrist
    (6, 8),   # right shoulder → right elbow
    (8, 10),  # right elbow → right wrist
    (11, 12), # hips
    (5, 11),  # left shoulder → left hip
    (6, 12),  # right shoulder → right hip
    (11, 13), # left hip → left knee
    (13, 15), # left knee → left ankle
    (12, 14), # right hip → right knee
    (14, 16), # right knee → right ankle
    (0, 5),   # nose → left shoulder (approximate)
    (0, 6),   # nose → right shoulder (approximate)
]

# Color palette for confidence-based drawing
CONFIDENCE_COLORS = {
    "high": (0, 255, 100),    # Green
    "medium": (0, 200, 255),  # Yellow/Orange
    "low": (0, 100, 255),     # Red
}

JOINT_NAMES = {
    0: "Nose", 5: "L.Shldr", 6: "R.Shldr", 7: "L.Elbow", 8: "R.Elbow",
    9: "L.Wrist", 10: "R.Wrist", 11: "L.Hip", 12: "R.Hip",
    13: "L.Knee", 14: "R.Knee", 15: "L.Ankle", 16: "R.Ankle",
}


def _get_conf_color(conf: float) -> tuple:
    """Get color based on confidence level."""
    if conf >= 0.8:
        return CONFIDENCE_COLORS["high"]
    elif conf >= 0.5:
        return CONFIDENCE_COLORS["medium"]
    else:
        return CONFIDENCE_COLORS["low"]


def draw_yolo_pose(image, keypoints, conf_threshold=0.4, show_labels=False, 
                   show_confidence=True, exercise_name=None):
    """Draw enhanced YOLO-style pose estimation with confidence coloring."""
    h, w = image.shape[:2]
    
    # Draw skeleton connections first (behind joints)
    for start_idx, end_idx in YOLO_SKELETON:
        if start_idx >= len(keypoints) or end_idx >= len(keypoints):
            continue
        kp_s = keypoints[start_idx]
        kp_e = keypoints[end_idx]
        
        if len(kp_s) < 3 or len(kp_e) < 3:
            continue
        if kp_s[2] < conf_threshold or kp_e[2] < conf_threshold:
            continue
        
        avg_conf = (kp_s[2] + kp_e[2]) / 2
        color = _get_conf_color(avg_conf)
        
        pt1 = (int(kp_s[0]), int(kp_s[1]))
        pt2 = (int(kp_e[0]), int(kp_e[1]))
        
        # Thicker lines for higher confidence
        thickness = 3 if avg_conf >= 0.8 else 2
        cv2.line(image, pt1, pt2, color, thickness, cv2.LINE_AA)
    
    # Draw joints
    for idx, kp in enumerate(keypoints):
        if len(kp) < 3 or kp[2] < conf_threshold:
            continue
        
        x, y, conf = int(kp[0]), int(kp[1]), float(kp[2])
        color = _get_conf_color(conf)
        
        # Outer ring + filled center
        radius = 6 if conf >= 0.8 else 4
        cv2.circle(image, (x, y), radius + 2, (0, 0, 0), -1, cv2.LINE_AA)  # Black outline
        cv2.circle(image, (x, y), radius, color, -1, cv2.LINE_AA)
        
        # Optional: joint labels
        if show_labels and idx in JOINT_NAMES:
            label = JOINT_NAMES[idx]
            if show_confidence:
                label += f" {conf:.0%}"
            cv2.putText(image, label, (x + 8, y - 5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1, cv2.LINE_AA)
    
    return image


def draw_hud(image, exercise_name, rep_count, quality_score, confidence, 
             feedback, calories, fps=None):
    """Draw a professional HUD overlay on the frame."""
    h, w = image.shape[:2]
    
    # Top bar background
    overlay = image.copy()
    cv2.rectangle(overlay, (0, 0), (w, 100), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.7, image, 0.3, 0, image)
    
    # Exercise name (large, centered)
    text_exercise = f"{exercise_name}"
    text_size = cv2.getTextSize(text_exercise, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)[0]
    text_x = (w - text_size[0]) // 2
    cv2.putText(image, text_exercise, (text_x, 30), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 200, 255), 2, cv2.LINE_AA)
    
    # Rep count (left)
    cv2.putText(image, "REPS", (15, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1, cv2.LINE_AA)
    cv2.putText(image, str(rep_count), (15, 90), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3, cv2.LINE_AA)
    
    # Quality score (middle-left)
    quality_color = (0, 255, 100) if quality_score >= 80 else (0, 200, 255) if quality_score >= 60 else (0, 100, 255)
    cv2.putText(image, "FORM", (120, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1, cv2.LINE_AA)
    cv2.putText(image, f"{quality_score}%", (120, 90), cv2.FONT_HERSHEY_SIMPLEX, 1.0, quality_color, 2, cv2.LINE_AA)
    
    # Confidence bar (right side)
    bar_x = w - 210
    bar_w = 180
    bar_h = 18
    bar_y = 55
    
    cv2.putText(image, "CONFIDENCE", (bar_x, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (180, 180, 180), 1, cv2.LINE_AA)
    cv2.rectangle(image, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (60, 60, 60), -1)
    
    conf_w = int(bar_w * min(confidence, 1.0))
    conf_color = (0, 255, 100) if confidence >= 0.95 else (0, 200, 255) if confidence >= 0.80 else (0, 100, 255)
    cv2.rectangle(image, (bar_x, bar_y), (bar_x + conf_w, bar_y + bar_h), conf_color, -1)
    cv2.putText(image, f"{confidence:.0%}", (bar_x + bar_w + 5, bar_y + 14), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.45, conf_color, 1, cv2.LINE_AA)
    
    # Calories (far right)
    cal_x = w - 210
    cv2.putText(image, "CALORIES", (cal_x, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (180, 180, 180), 1, cv2.LINE_AA)
    cv2.putText(image, f"{calories:.1f}", (cal_x + 80, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    
    # Bottom feedback bar
    overlay2 = image.copy()
    cv2.rectangle(overlay2, (0, h - 40), (w, h), (0, 0, 0), -1)
    cv2.addWeighted(overlay2, 0.7, image, 0.3, 0, image)
    
    cv2.putText(image, feedback, (15, h - 12), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 200), 2, cv2.LINE_AA)
    
    # FPS indicator (top right)
    if fps is not None:
        cv2.putText(image, f"FPS: {fps:.0f}", (w - 100, 20), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1, cv2.LINE_AA)
    
    return image


def compute_avg_confidence(keypoints, conf_threshold=0.3) -> float:
    """Compute average confidence of visible keypoints."""
    confs = []
    for kp in keypoints:
        if len(kp) >= 3 and kp[2] > conf_threshold:
            confs.append(float(kp[2]))
    return sum(confs) / max(len(confs), 1)
