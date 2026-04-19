"""
Exercise Logic for AI Fitness Tracker.
Contains the ActivityDiscovery engine and all exercise trackers.

The ActivityDiscovery engine uses multi-signal analysis:
  1. Body orientation (standing/lying/bent)
  2. Key joint angle analysis
  3. Motion velocity from VelocityTracker
  4. Wrist/shoulder spatial relationships
  5. Temporal voting with confidence threshold
"""

from utils import (
    calculate_angle, calculate_angle_with_confidence, get_yolo_coords,
    get_bilateral_coords, get_body_orientation, get_distance,
    VelocityTracker, compute_avg_confidence, normalize_skeleton,
    get_cosine_similarity, get_body_ratio,
)
from exercise_guides import get_calories_per_rep
import numpy as np


# ═══════════════════════════════════════════════
# ACTIVITY DISCOVERY ENGINE (Multi-Signal)
# ═══════════════════════════════════════════════

class PoseSimilarityEngine:
    """
    Engine to compare normalized poses against a library of canonical exercises.
    Acts as a 'weighted similarity' classifier.
    """
    
    def __init__(self):
        # Canonical pose signatures (placeholders for robust detection)
        # Note: In a production system, these would be averaged from many high-quality examples.
        self.templates = {
            "Squat (Down)": None, 
            "Push-up (Down)": None,
            "Jumping Jack (Up)": None,
            "Bicep Curl (Up)": None,
            "Lunge (Down)": None,
        }
        self.last_pose_vec = None
        
        # Dynamic Learning State
        self.user_ratios = None
        self.standing_templates = [] # Collection of normalized standing skeletons
        self.is_calibrated = False
        self.calibration_frames = 0
        self.baseline_pose = None

    def classify(self, keypoints) -> dict:
        """Calculate similarity scores for all supported exercises."""
        pose_vec = normalize_skeleton(keypoints, user_ratios=self.user_ratios)
        if pose_vec is None:
            return {}
            
        self.last_pose_vec = pose_vec
        scores = {}
        
        # 1. Self-Learning (Live Calibration)
        orientation = get_body_orientation(keypoints)
        kp_conf = compute_avg_confidence(keypoints)
        
        # Only calibrate on High-Confidence Standing poses
        if not self.is_calibrated and orientation == "standing" and kp_conf > 0.6:
            self.calibration_frames += 1
            self.standing_templates.append(pose_vec)
            
            # Learn body ratios
            ratios = get_body_ratio(keypoints)
            if ratios:
                if not self.user_ratios: self.user_ratios = ratios
                else: 
                    # Smooth ratios
                    self.user_ratios["thigh_ratio"] = (self.user_ratios["thigh_ratio"] * 0.9) + (ratios["thigh_ratio"] * 0.1)
            
            if self.calibration_frames >= 15:
                # Build master baseline
                self.baseline_pose = np.mean(self.standing_templates, axis=0)
                self.is_calibrated = True
                print(f"[!] Engine Calibrated: ThighRatio={self.user_ratios['thigh_ratio']:.2f}")

        # 2. Heuristic-based "Dynamic Similarity" with Personalization
        # SQUATS: Adjust knee target based on thigh ratio
        if orientation in ("standing", "bent"):
            knee_angle = calculate_angle(get_bilateral_coords(keypoints, "hip"), 
                                       get_bilateral_coords(keypoints, "knee"), 
                                       get_bilateral_coords(keypoints, "ankle"))
            
            # Personalization: If user has long thighs, the target angle might be different
            target_angle = 80 if (self.user_ratios and self.user_ratios["thigh_ratio"] > 1.2) else 90
            scores["Squats"] = max(0, 1.0 - (abs(knee_angle - target_angle) / 100))
            
        # PUSH-UPS: Lying + Low Elbows
        if orientation == "lying":
            l_sh = get_yolo_coords(keypoints, "left_shoulder")
            l_el = get_yolo_coords(keypoints, "left_elbow")
            l_wr = get_yolo_coords(keypoints, "left_wrist")
            elbow_angle = calculate_angle(l_sh, l_el, l_wr)
            scores["Push-ups"] = max(0, 1.0 - (abs(elbow_angle - 90) / 90))

        # JUMPING JACKS: Arms spread + Hands high
        if orientation == "standing":
            l_wr = get_yolo_coords(keypoints, "left_wrist")
            r_wr = get_yolo_coords(keypoints, "right_wrist")
            l_sh = get_yolo_coords(keypoints, "left_shoulder")
            r_sh = get_yolo_coords(keypoints, "right_shoulder")
            
            hands_up_score = 1.0 if (l_wr[1] < l_sh[1] and r_wr[1] < r_sh[1]) else 0.0
            width_score = abs(l_wr[0] - r_wr[0]) / max(abs(l_sh[0] - r_sh[0]), 1)
            scores["Jumping Jacks"] = (hands_up_score * 0.6) + (min(width_score, 2.0) / 2.0 * 0.4)

        # 3. Baseline Consistency (Standing Score)
        if self.is_calibrated and self.baseline_pose is not None:
            baseline_sim = get_cosine_similarity(pose_vec, self.baseline_pose)
            scores["Standing"] = baseline_sim
        else:
            scores["Standing"] = 1.0 if orientation == "standing" else 0.0

        return scores


class ActivityDiscovery:
    """
    Autonomous Engine to discover which exercise is being performed.
    Uses PoseSimilarityEngine for robust detection.
    """

    SUPPORTED_EXERCISES = [
        "Squats", "Push-ups", "Lunges", "Plank", "Jumping Jacks",
        "Bicep Curls", "Sit-ups", "Burpees", "Mountain Climbers",
        "High Knees", "Shadow Boxing", "Shoulder Press",
        "Yoga (Tree)", "Yoga (Warrior)", "Deadlifts", "Calf Raises",
    ]

    def __init__(self):
        self.buffer = []
        self.max_buffer = 15           # Faster response
        self.last_detection = "Unknown"
        self.velocity_tracker = VelocityTracker(smoothing_window=5)
        self.similarity_engine = PoseSimilarityEngine()
        self.frame_count = 0
        self.detection_confidence = 0.0

    def reset(self):
        self.buffer = []
        self.last_detection = "Unknown"
        self.velocity_tracker.reset()
        self.frame_count = 0
        self.detection_confidence = 0.0

    def process(self, keypoints) -> str:
        self.frame_count += 1
        self.velocity_tracker.update(keypoints)

        # 1. Get Similarity Scores
        scores = self.similarity_engine.classify(keypoints)
        
        # 2. Add Velocity Context (e.g. if moving fast, it's more likely an active exercise)
        overall_vel = self.velocity_tracker.get_overall_velocity()
        
        # 3. Decision Logic (Prioritize active exercises over 'Standing' state)
        if not scores:
            self.buffer.append("Unknown")
        else:
            # Check if any supported exercise has a decent score
            active_exercises = {k: v for k, v in scores.items() if k not in ["Standing", "Unknown"]}
            best_exercise = max(active_exercises, key=active_exercises.get) if active_exercises else None
            
            # If an exercise is detected with > 0.45 score, prioritize it over Standing
            if best_exercise and active_exercises[best_exercise] > 0.45:
                best = best_exercise
                best_score = active_exercises[best_exercise]
            else:
                best = max(scores, key=scores.get)
                best_score = scores[best]

            # High threshold for "Locking in", lower for "Maintaining"
            threshold = 0.55 if self.last_detection == "Unknown" else 0.4
            
            if best_score >= threshold:
                self.buffer.append(best)
            else:
                self.buffer.append("Unknown")

        # Maintain buffer
        if len(self.buffer) > self.max_buffer:
            self.buffer.pop(0)

        # Voting with higher weight on recent frames
        if len(self.buffer) < 5:
            return "Unknown"

        counts = {}
        for i, x in enumerate(self.buffer):
            if x != "Unknown":
                # Weight recent frames more
                weight = 1.0 + (i / len(self.buffer))
                counts[x] = counts.get(x, 0) + weight

        if not counts:
            self.detection_confidence = 0.0
            return "Unknown"

        winner = max(counts, key=counts.get)
        total_weight = sum(counts.values())
        self.detection_confidence = counts[winner] / total_weight

        if self.detection_confidence >= 0.5:
            self.last_detection = winner
            return winner

        return "Unknown"


# ═══════════════════════════════════════════════
# BASE EXERCISE TRACKER
# ═══════════════════════════════════════════════

class ExerciseTracker:
    """Base class for all exercise trackers."""

    def __init__(self):
        self.counter = 0
        self.stage = None
        self.feedback = "Get Ready!"
        self.quality_score = 100
        self.metrics = {}
        # Dynamic Calibration
        self.max_angle = 170
        self.min_angle = 80
        self.calibrated = False
        self.calibration_frames = 0
        # Smoothing
        self.angle_history = []
        self.window_size = 3  # Smaller window for faster response
        # Form tracking
        self.form_scores = []
        self.rep_start_time = None
        self.rep_times = []

    def reset(self):
        self.counter = 0
        self.stage = None
        self.feedback = "Monitoring..."
        self.quality_score = 100
        self.angle_history = []
        self.form_scores = []
        self.calibrated = False
        self.calibration_frames = 0
        self.max_angle = 170
        self.min_angle = 80
        self.rep_times = []
        self.rep_start_time = None

    def get_coords(self, data, name):
        """Extract coordinates from YOLO keypoint data."""
        return get_yolo_coords(data, name)

    def get_bilateral(self, data, name):
        """Get averaged bilateral coordinates."""
        return get_bilateral_coords(data, name)

    def update(self, data):
        """Base update method to be overridden."""
        pass

    def get_smoothed_angle(self, new_angle):
        self.angle_history.append(new_angle)
        if len(self.angle_history) > self.window_size:
            self.angle_history.pop(0)
        return sum(self.angle_history) / len(self.angle_history)

    def calibrate(self, angle):
        """Auto-calibrate min/max angles over first 15 frames."""
        self.calibration_frames += 1
        if self.calibration_frames < 15:
            if angle > self.max_angle:
                self.max_angle = angle
            if angle < self.min_angle:
                self.min_angle = angle
        else:
            self.calibrated = True

    def _score_form(self, angle, ideal_min, ideal_max) -> int:
        """Score form quality based on angle vs ideal range."""
        if ideal_min <= angle <= ideal_max:
            return 100
        deviation = min(abs(angle - ideal_min), abs(angle - ideal_max))
        score = max(0, 100 - int(deviation * 2))
        return score

    def _update_quality(self, form_score: int):
        """Update running quality average."""
        self.form_scores.append(form_score)
        if len(self.form_scores) > 20:
            self.form_scores.pop(0)
        self.quality_score = int(sum(self.form_scores) / len(self.form_scores))

    def get_calories(self) -> float:
        return 0.0


# ═══════════════════════════════════════════════
# EXERCISE TRACKERS (Fixed rep counting)
# ═══════════════════════════════════════════════

class SquatTracker(ExerciseTracker):
    def update(self, data):
        hip = self.get_bilateral(data, "hip")
        knee = self.get_bilateral(data, "knee")
        ankle = self.get_bilateral(data, "ankle")

        raw_angle = calculate_angle(hip, knee, ankle)
        angle = self.get_smoothed_angle(raw_angle)
        
        # Use hip height relative to ankle for depth sensing
        hip_y = hip[1]
        knee_y = knee[1]
        
        # Logic: Squat is 'down' when hips are near knee level
        if angle < 110 or hip_y > knee_y - 20: 
            if self.stage != "down":
                self.stage = "down"
            self.feedback = "Good depth! 🔥" if angle < 95 else "Go lower..."
            self._update_quality(self._score_form(angle, 70, 100))
        elif angle > 150 and self.stage == "down":
            self.stage = "up"
            self.counter += 1
            self.feedback = f"Squat #{self.counter}! Well done."
            self._update_quality(self._score_form(angle, 160, 180))
        else:
            if not self.stage:
                self.feedback = "Ready for squats?"


class PushupTracker(ExerciseTracker):
    def update(self, data):
        shoulder = self.get_bilateral(data, "shoulder")
        elbow = self.get_bilateral(data, "elbow")
        wrist = self.get_bilateral(data, "wrist")

        raw_angle = calculate_angle(shoulder, elbow, wrist)
        angle = self.get_smoothed_angle(raw_angle)
        
        # In pushups, chest drops relative to wrists
        chest_y = shoulder[1]
        wrist_y = wrist[1]
        
        # Logic: Chest is 'down' when depth is sufficient
        if angle < 100 or chest_y > wrist_y - 40:
            if self.stage != "down":
                self.stage = "down"
            self.feedback = "Chest down! 💪" if angle < 85 else "Go lower..."
            self._update_quality(self._score_form(angle, 70, 95))
        elif angle > 150 and self.stage == "down":
            self.stage = "up"
            self.counter += 1
            self.feedback = f"Push-up #{self.counter}! Keep it up."
            self._update_quality(self._score_form(angle, 160, 180))
        else:
            if not self.stage:
                self.feedback = "Get in position for push-ups"


class PlankTracker(ExerciseTracker):
    def __init__(self):
        super().__init__()
        self.hold_frames = 0
        self.total_hold_seconds = 0

    def update(self, data):
        shoulder = self.get_bilateral(data, "shoulder")
        hip = self.get_bilateral(data, "hip")
        ankle = self.get_bilateral(data, "ankle")

        body_angle = calculate_angle(shoulder, hip, ankle)

        if 145 < body_angle < 195:
            self.hold_frames += 1
            form = self._score_form(body_angle, 165, 185)
            self._update_quality(form)
            secs = self.hold_frames / 10  # Approximate for frame-skipped video
            self.total_hold_seconds = secs
            self.counter = int(secs)
            self.feedback = f"Plank: {secs:.1f}s — Hold strong! 🔥"
        elif 130 < body_angle <= 145:
            self.hold_frames += 1
            form = self._score_form(body_angle, 165, 185)
            self._update_quality(form)
            self.feedback = "Plank: Raise your hips slightly"
        elif body_angle <= 130:
            self.feedback = "Plank: Hips too high, lower them"
            self._update_quality(50)
        else:
            self.feedback = "Plank: Lower back is sagging!"
            self._update_quality(40)


class LungeTracker(ExerciseTracker):
    def update(self, data):
        l_hip = self.get_coords(data, "left_hip")
        l_knee = self.get_coords(data, "left_knee")
        l_ankle = self.get_coords(data, "left_ankle")
        r_hip = self.get_coords(data, "right_hip")
        r_knee = self.get_coords(data, "right_knee")
        r_ankle = self.get_coords(data, "right_ankle")

        angle_l = calculate_angle(l_hip, l_knee, l_ankle)
        angle_r = calculate_angle(r_hip, r_knee, r_ankle)

        angle = min(angle_l, angle_r)
        smoothed = self.get_smoothed_angle(angle)

        if self.stage == "down":
            form = self._score_form(smoothed, 80, 100)
        else:
            form = 85
        self._update_quality(form)

        if smoothed < 120:
            self.stage = "down"
            if smoothed < 95:
                self.feedback = "Great lunge depth! 🦵"
            else:
                self.feedback = "Going down... go deeper"
        elif smoothed > 150 and self.stage == "down":
            self.stage = "up"
            self.counter += 1
            self.feedback = f"Lunge #{self.counter}! 🦵"


class BicepCurlTracker(ExerciseTracker):
    def update(self, data):
        l_shoulder = self.get_coords(data, "left_shoulder")
        l_elbow = self.get_coords(data, "left_elbow")
        l_wrist = self.get_coords(data, "left_wrist")
        r_shoulder = self.get_coords(data, "right_shoulder")
        r_elbow = self.get_coords(data, "right_elbow")
        r_wrist = self.get_coords(data, "right_wrist")

        angle_l = calculate_angle(l_shoulder, l_elbow, l_wrist)
        angle_r = calculate_angle(r_shoulder, r_elbow, r_wrist)

        # Use the more curled arm
        angle = min(angle_l, angle_r)
        smoothed = self.get_smoothed_angle(angle)

        if self.stage == "up":
            form = self._score_form(smoothed, 30, 60)
        else:
            form = 85
        self._update_quality(form)

        if smoothed > 145:
            self.stage = "down"
            self.feedback = "Arms extended — curl up!"
        elif smoothed < 60 and self.stage == "down":
            self.stage = "up"
            self.counter += 1
            self.feedback = f"Curl #{self.counter}! 💪"
        elif self.stage == "down" and smoothed < 100:
            self.feedback = "Curling... keep going!"


class JumpingJackTracker(ExerciseTracker):
    def update(self, data):
        l_wrist = self.get_coords(data, "left_wrist")
        r_wrist = self.get_coords(data, "right_wrist")
        l_shoulder = self.get_coords(data, "left_shoulder")
        r_shoulder = self.get_coords(data, "right_shoulder")
        l_ankle = self.get_coords(data, "left_ankle")
        r_ankle = self.get_coords(data, "right_ankle")

        arms_up = l_wrist[1] < l_shoulder[1] and r_wrist[1] < r_shoulder[1]
        arms_down = l_wrist[1] > l_shoulder[1] and r_wrist[1] > r_shoulder[1]

        foot_spread = abs(l_ankle[0] - r_ankle[0])
        shoulder_width = max(abs(l_shoulder[0] - r_shoulder[0]), 1)

        if arms_up:
            if self.stage != "up":
                self.stage = "up"
            if foot_spread > shoulder_width * 1.3:
                self.feedback = "Great form! Arms up, legs wide 🌟"
                self._update_quality(95)
            else:
                self.feedback = "Spread your feet wider!"
                self._update_quality(75)
        elif arms_down and self.stage == "up":
            self.stage = "down"
            self.counter += 1
            self.feedback = f"Jack #{self.counter}! 🌟"
            self._update_quality(90)


class SitupTracker(ExerciseTracker):
    def update(self, data):
        shoulder = self.get_bilateral(data, "shoulder")
        hip = self.get_bilateral(data, "hip")
        knee = self.get_bilateral(data, "knee")

        angle = calculate_angle(shoulder, hip, knee)
        smoothed = self.get_smoothed_angle(angle)

        if self.stage == "up":
            form = self._score_form(smoothed, 40, 70)
        else:
            form = 85
        self._update_quality(form)

        if smoothed < 75:
            self.stage = "up"
            self.feedback = "Good crunch! 🔥"
        elif smoothed > 100 and self.stage == "up":
            self.stage = "down"
            self.counter += 1
            self.feedback = f"Sit-up #{self.counter}! 🔥"


class BurpeeTracker(ExerciseTracker):
    def __init__(self):
        super().__init__()
        self.phase = "standing"

    def update(self, data):
        wrist = self.get_bilateral(data, "wrist")
        shoulder = self.get_bilateral(data, "shoulder")
        hip = self.get_bilateral(data, "hip")

        orientation = get_body_orientation(data)

        if orientation == "lying" and self.phase in ("standing", "down"):
            self.phase = "plank"
            self.feedback = "In plank — push up!"
            self._update_quality(85)
        elif orientation in ("standing", "bent") and self.phase == "plank":
            self.phase = "up"
            self.feedback = "Jump up!"
            self._update_quality(90)
        elif orientation == "standing" and wrist[1] < shoulder[1] and self.phase == "up":
            self.phase = "standing"
            self.counter += 1
            self.feedback = f"Burpee #{self.counter}! 🔥"
            self._update_quality(95)
        elif self.phase == "standing":
            self.feedback = "Start standing, then drop down"


class MountainClimberTracker(ExerciseTracker):
    def update(self, data):
        l_knee = self.get_coords(data, "left_knee")
        r_knee = self.get_coords(data, "right_knee")
        l_hip = self.get_coords(data, "left_hip")
        r_hip = self.get_coords(data, "right_hip")

        hip_y = (l_hip[1] + r_hip[1]) / 2

        left_driven = l_knee[1] < hip_y
        right_driven = r_knee[1] < hip_y

        if left_driven or right_driven:
            if self.stage != "knee_up":
                self.stage = "knee_up"
                self.feedback = "Knee drive! 🏃"
                self._update_quality(90)
        elif not left_driven and not right_driven and self.stage == "knee_up":
            self.stage = "down"
            self.counter += 1
            self.feedback = f"Climb #{self.counter}! 🏃"


class HighKneesTracker(ExerciseTracker):
    def update(self, data):
        l_knee = self.get_coords(data, "left_knee")
        r_knee = self.get_coords(data, "right_knee")
        l_hip = self.get_coords(data, "left_hip")
        r_hip = self.get_coords(data, "right_hip")

        hip_y = (l_hip[1] + r_hip[1]) / 2

        knee_up = l_knee[1] < hip_y or r_knee[1] < hip_y

        if knee_up:
            if self.stage != "up":
                self.stage = "up"
                above_amount = hip_y - min(l_knee[1], r_knee[1])
                if above_amount > 15:
                    self.feedback = "Excellent height! 🔥"
                    self._update_quality(95)
                else:
                    self.feedback = "Higher! Drive those knees up"
                    self._update_quality(70)
        elif not knee_up and self.stage == "up":
            self.stage = "down"
            self.counter += 1
            self.feedback = f"High Knee #{self.counter}! 🔥"


class ShadowBoxingTracker(ExerciseTracker):
    def update(self, data):
        l_wrist = self.get_coords(data, "left_wrist")
        r_wrist = self.get_coords(data, "right_wrist")
        l_shoulder = self.get_coords(data, "left_shoulder")
        r_shoulder = self.get_coords(data, "right_shoulder")

        dist_l = get_distance(l_wrist[:2], l_shoulder[:2])
        dist_r = get_distance(r_wrist[:2], r_shoulder[:2])
        max_dist = max(dist_l, dist_r)

        # Use relative distance to torso height for scale independence
        torso_h = max(abs(l_shoulder[1] - self.get_coords(data, "left_hip")[1]), 1)
        relative_dist = max_dist / torso_h

        if relative_dist > 0.8:
            if self.stage != "punch":
                self.stage = "punch"
                self.feedback = "Punch! 🥊"
                self._update_quality(90)
        elif relative_dist < 0.4 and self.stage == "punch":
            self.stage = "guard"
            self.counter += 1
            self.feedback = f"Punch #{self.counter}! 🥊"


class ShoulderPressTracker(ExerciseTracker):
    def update(self, data):
        shoulder = self.get_bilateral(data, "shoulder")
        elbow = self.get_bilateral(data, "elbow")
        wrist = self.get_bilateral(data, "wrist")

        angle = calculate_angle(shoulder, elbow, wrist)
        smoothed = self.get_smoothed_angle(angle)

        if self.stage == "up":
            form = self._score_form(smoothed, 155, 175)
        else:
            form = 85
        self._update_quality(form)

        if smoothed > 150:
            if self.stage != "up":
                self.stage = "up"
                self.feedback = "Full extension! 💪"
        elif smoothed < 100 and self.stage == "up":
            self.stage = "down"
            self.counter += 1
            self.feedback = f"Press #{self.counter}! 💪"


class YogaTreeTracker(ExerciseTracker):
    def __init__(self):
        super().__init__()
        self.hold_frames = 0

    def update(self, data):
        l_knee = self.get_coords(data, "left_knee")
        r_knee = self.get_coords(data, "right_knee")
        l_ankle = self.get_coords(data, "left_ankle")
        r_ankle = self.get_coords(data, "right_ankle")

        cross_dist_1 = get_distance(l_ankle[:2], r_knee[:2])
        cross_dist_2 = get_distance(r_ankle[:2], l_knee[:2])
        min_cross = min(cross_dist_1, cross_dist_2)

        # Relative to torso height
        torso_h = max(abs(self.get_coords(data, "left_shoulder")[1] -
                         self.get_coords(data, "left_hip")[1]), 1)

        if min_cross < torso_h * 0.5:
            self.hold_frames += 1
            secs = self.hold_frames / 10
            self.counter = int(secs)
            self.feedback = f"Tree Pose: {secs:.1f}s — Great balance! 🌳"
            self._update_quality(90)
        else:
            if self.hold_frames > 0:
                self.feedback = "Tree Pose: Reposition your foot"
            else:
                self.feedback = "Tree Pose: Place foot on inner thigh"
            self._update_quality(60)


class YogaWarriorTracker(ExerciseTracker):
    def __init__(self):
        super().__init__()
        self.hold_frames = 0

    def update(self, data):
        l_shoulder = self.get_coords(data, "left_shoulder")
        r_shoulder = self.get_coords(data, "right_shoulder")
        l_wrist = self.get_coords(data, "left_wrist")
        r_wrist = self.get_coords(data, "right_wrist")
        l_ankle = self.get_coords(data, "left_ankle")
        r_ankle = self.get_coords(data, "right_ankle")

        shoulder_width = max(abs(l_shoulder[0] - r_shoulder[0]), 1)
        foot_spread = abs(l_ankle[0] - r_ankle[0])
        arm_spread = abs(l_wrist[0] - r_wrist[0])

        is_warrior = (foot_spread > shoulder_width * 1.5 and
                      arm_spread > shoulder_width * 1.5)

        if is_warrior:
            self.hold_frames += 1
            secs = self.hold_frames / 10
            self.counter = int(secs)
            self.feedback = f"Warrior: {secs:.1f}s — Strong stance! ⚔️"
            self._update_quality(90)
        else:
            self.feedback = "Warrior: Widen stance, extend arms"
            self._update_quality(60)


class DeadliftTracker(ExerciseTracker):
    def update(self, data):
        shoulder = self.get_bilateral(data, "shoulder")
        hip = self.get_bilateral(data, "hip")
        knee = self.get_bilateral(data, "knee")
        ankle = self.get_bilateral(data, "ankle")

        back_angle = calculate_angle(shoulder, hip, knee)
        knee_angle = calculate_angle(hip, knee, ankle)
        smoothed = self.get_smoothed_angle(back_angle)

        if smoothed < 130:
            self.stage = "down"
            if knee_angle > 140:
                self.feedback = "Hinging at hips — good form! 🏋️"
                self._update_quality(90)
            else:
                self.feedback = "Keep legs straighter — hinge at hips"
                self._update_quality(70)
        elif smoothed > 155 and self.stage == "down":
            self.stage = "up"
            self.counter += 1
            self.feedback = f"Deadlift #{self.counter}! 🏋️"


class CalfRaiseTracker(ExerciseTracker):
    def __init__(self):
        super().__init__()
        self.baseline_ankle_y = None
        self.frames_since_start = 0

    def update(self, data):
        ankle = self.get_bilateral(data, "ankle")

        self.frames_since_start += 1

        if self.baseline_ankle_y is None:
            self.baseline_ankle_y = ankle[1]
            return

        rise = self.baseline_ankle_y - ankle[1]

        if rise > 5:
            if self.stage != "up":
                self.stage = "up"
            self.feedback = "Rising up! Squeeze calves at top"
            self._update_quality(90)
        elif rise < 2 and self.stage == "up":
            self.stage = "down"
            self.counter += 1
            self.feedback = f"Calf Raise #{self.counter}! 🦵"
            self.baseline_ankle_y = ankle[1]


class GenericTracker(ExerciseTracker):
    def __init__(self, name="Exercise"):
        super().__init__()
        self.name = name

    def update(self, data):
        self.feedback = f"Tracking {self.name}... Keep moving!"
        self._update_quality(85)


# ═══════════════════════════════════════════════
# FACTORY
# ═══════════════════════════════════════════════

def get_tracker(exercise_name):
    """Factory to get the appropriate exercise tracker."""
    trackers = {
        "Squats": SquatTracker,
        "Push-ups": PushupTracker,
        "Lunges": LungeTracker,
        "Plank": PlankTracker,
        "Jumping Jacks": JumpingJackTracker,
        "Bicep Curls": BicepCurlTracker,
        "Sit-ups": SitupTracker,
        "Burpees": BurpeeTracker,
        "Mountain Climbers": MountainClimberTracker,
        "High Knees": HighKneesTracker,
        "Shadow Boxing": ShadowBoxingTracker,
        "Yoga (Warrior)": YogaWarriorTracker,
        "Yoga (Tree)": YogaTreeTracker,
        "Calf Raises": CalfRaiseTracker,
        "Deadlifts": DeadliftTracker,
        "Shoulder Press": ShoulderPressTracker,
    }
    tracker_class = trackers.get(exercise_name)
    if tracker_class:
        return tracker_class()
    return GenericTracker(exercise_name)


def get_exercise_list():
    """Return all supported exercise names."""
    return [
        "Squats", "Push-ups", "Lunges", "Plank", "Jumping Jacks",
        "Bicep Curls", "Sit-ups", "Burpees", "Mountain Climbers",
        "High Knees", "Shadow Boxing", "Shoulder Press",
        "Yoga (Warrior)", "Yoga (Tree)", "Calf Raises", "Deadlifts",
    ]
