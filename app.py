"""
Autonomous AI Fitness Tracker — Main Application
Real-time pose detection, auto exercise discovery, Groq LLM-powered analytics.
"""

import cv2
import numpy as np
import gradio as gr
from ultralytics import YOLO
from utils import draw_yolo_pose, draw_hud, compute_avg_confidence, VelocityTracker
from exercises_logic import get_tracker, get_exercise_list, ActivityDiscovery
from exercise_guides import (
    get_all_exercises, get_guide_data, format_guide_markdown,
    get_ai_enhanced_guide, get_ai_form_tips, get_calories_per_rep,
)
from groq_client import generate_workout_summary
import time
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import tempfile
import os

# ─────────────────────────────────────────────
# YOLO Model Initialization
# ─────────────────────────────────────────────

try:
    model = YOLO('yolo11n-pose.pt')
    print("[✓] YOLOv11-Pose loaded")
except:
    try:
        model = YOLO('yolov8n-pose.pt')
        print("[✓] YOLOv8-Pose loaded (fallback)")
    except:
        model = YOLO('yolo11n-pose.pt')
        print("[!] YOLO model loading - will download on first use")


# ─────────────────────────────────────────────
# Global Session State
# ─────────────────────────────────────────────

session_data = {
    "current_exercise": "Monitoring",
    "tracker": None,
    "history": [],
    "discovery_engine": ActivityDiscovery(),
    "is_active": False,
    "start_time": None,
    "exercise_log": {},  # {exercise_name: {reps, quality_scores, duration}}
    "fps_counter": {"frames": 0, "start": time.time(), "fps": 0},
    "ema_keypoints": None,
    "noise_level": 0.0,
}


def _reset_session():
    """Reset session state for a new workout."""
    session_data["current_exercise"] = "Monitoring"
    session_data["tracker"] = None
    session_data["history"] = []
    session_data["discovery_engine"] = ActivityDiscovery()
    session_data["is_active"] = False
    session_data["start_time"] = None
    session_data["exercise_log"] = {}
    session_data["fps_counter"] = {"frames": 0, "start": time.time(), "fps": 0}
    session_data["ema_keypoints"] = None
    session_data["noise_level"] = 0.0


def _update_fps():
    """Track FPS."""
    fc = session_data["fps_counter"]
    fc["frames"] += 1
    elapsed = time.time() - fc["start"]
    if elapsed > 1.0:
        fc["fps"] = fc["frames"] / elapsed
        fc["frames"] = 0
        fc["start"] = time.time()
    return fc["fps"]


# ─────────────────────────────────────────────
# Core Frame Analysis
# ─────────────────────────────────────────────

def analyze_frame(image):
    """
    Analyze a single frame: run YOLO → auto-detect exercise → track reps → draw overlay.
    Returns: (annotated_image, feedback, count, quality, calories, exercise_name, confidence)
    """
    if image is None:
        return None, "No Signal", 0, 0, 0.0, "Unknown", 0.0

    image = np.copy(image)
    image.flags.writeable = True

    fps = _update_fps()

    # Dynamic Confidence Tuning: Monitor background noise/lighting via previous frames
    target_conf = 0.3
    if session_data.get("history") and len(session_data["history"]) > 5:
        avg_recent_conf = sum(h["Confidence"] for h in session_data["history"][-5:]) / 5
        
        # Adaptive Threshold (Noise Monitor)
        if avg_recent_conf < 0.45:
            target_conf = 0.25 # Be more lenient in low light
        elif avg_recent_conf > 0.85:
            target_conf = 0.45 # Be stricter in clear environments to avoid false positives

    # Run YOLO inference
    results = model(image, verbose=False, conf=target_conf, imgsz=320, task='pose')[0]

    feedback = "Position yourself in front of camera"
    count = 0
    quality = 0
    calories = 0.0
    confidence = 0.0

    if results.keypoints is not None and len(results.keypoints.data) > 0:
        raw_keypoints = results.keypoints.data[0].cpu().numpy()  # [17, 3]
        
        # ─── Inertia Control (Temporal Smoothing) ───
        if session_data["ema_keypoints"] is None:
            session_data["ema_keypoints"] = raw_keypoints
            keypoints = raw_keypoints
        else:
            # Calculate movement intensity
            delta = np.mean(np.linalg.norm(raw_keypoints[:, :2] - session_data["ema_keypoints"][:, :2], axis=1))
            
            # Dynamic Alpha: Increase responsiveness (factor 3.0 instead of 2.0)
            alpha = np.clip(delta * 3.0, 0.2, 0.9) 
            
            keypoints = alpha * raw_keypoints + (1.0 - alpha) * session_data["ema_keypoints"]
            session_data["ema_keypoints"] = keypoints
            
            # print(f"[DEBUG] EMA Delta: {delta:.4f} | Alpha: {alpha:.2f}") # Periodic debug if needed

        # Average keypoint confidence
        kp_confidence = compute_avg_confidence(keypoints)

        # 1. Autonomous Discovery
        detected_ex = session_data["discovery_engine"].process(keypoints)
        confidence = session_data["discovery_engine"].detection_confidence
        
        # DEBUG
        if detected_ex != "Unknown":
            print(f"[DEBUG] Detected: {detected_ex} (Conf: {confidence:.2f})")

        # 2. State Management
        if detected_ex != "Unknown" and detected_ex != "Standing": # Don't switch tracker for Standing
            if session_data["current_exercise"] != detected_ex:
                # Log previous exercise
                if session_data["is_active"] and session_data["tracker"]:
                    _log_exercise(session_data["current_exercise"], session_data["tracker"])

                session_data["current_exercise"] = detected_ex
                session_data["tracker"] = get_tracker(detected_ex)
                session_data["tracker"].reset()
                session_data["is_active"] = True

                if session_data["start_time"] is None:
                    session_data["start_time"] = time.time()

        # 3. Track
        if session_data["is_active"] and session_data["tracker"]:
            draw_yolo_pose(image, keypoints, conf_threshold=0.3, show_labels=False)
            session_data["tracker"].update(keypoints)

            feedback = session_data["tracker"].feedback
            count = session_data["tracker"].counter
            quality = session_data["tracker"].quality_score
            cal_rate = get_calories_per_rep(session_data["current_exercise"])
            calories = count * cal_rate

            # Record history
            now = time.time()
            if len(session_data["history"]) == 0 or now - session_data["history"][-1]["Time"] > 0.3:
                session_data["history"].append({
                    "Time": now,
                    "Count": count,
                    "Quality": quality,
                    "Calories": calories,
                    "Exercise": session_data["current_exercise"],
                    "Confidence": confidence,
                })
        else:
            draw_yolo_pose(image, keypoints, conf_threshold=0.3)
            feedback = "Discovering... Start your exercise!"

        # Draw HUD
        draw_hud(
            image,
            exercise_name=session_data["current_exercise"],
            rep_count=count,
            quality_score=quality,
            confidence=confidence,
            feedback=feedback,
            calories=calories,
            fps=fps,
        )

    return image, feedback, count, quality, calories, session_data["current_exercise"], confidence


def _log_exercise(exercise_name, tracker):
    """Log exercise data for the session summary."""
    if exercise_name not in session_data["exercise_log"]:
        session_data["exercise_log"][exercise_name] = {
            "reps": 0, "quality_scores": [], "start_time": time.time(), "end_time": time.time()
        }
    log = session_data["exercise_log"][exercise_name]
    log["reps"] = max(log["reps"], tracker.counter)
    # Filter out initial quality scores if they are zero
    q_scores = [q for q in tracker.form_scores if q > 0]
    if q_scores:
        log["quality_scores"].extend(q_scores)
    log["end_time"] = time.time()


# ─────────────────────────────────────────────
# Webcam Processing
# ─────────────────────────────────────────────

def process_webcam(image):
    """Process webcam frames in real-time."""
    img, fb, c, q, cal, ex, conf = analyze_frame(image)
    return img, fb, c, q, f"{cal:.1f} kcal", ex, f"{conf:.0%}"


# ─────────────────────────────────────────────
# Video File Processing (Real-Time Streaming)
# ─────────────────────────────────────────────

def process_video_file(video_path, progress=gr.Progress()):
    """
    Process a video file with real-time pose overlay.
    Writes annotated video and returns it with summary.
    """
    if video_path is None:
        return None, "Upload a video to start", 0, None, ""

    _reset_session()

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None, "Failed to open video", 0, None, ""

    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Output video
    tmp_file = tempfile.NamedTemporaryFile(suffix='.mp4', delete=False)
    out_path = tmp_file.name
    tmp_file.close()

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(out_path, fourcc, fps, (width, height))

    frame_idx = 0
    # Process at most 12 FPS for high accuracy/speed balance
    skip_rate = max(1, int(fps / 12)) 

    session_data["start_time"] = time.time()

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame_idx += 1

        # Frame skipping for speed
        if frame_idx % skip_rate != 0 and skip_rate > 1:
            out.write(frame)  # Write unprocessed for smooth video
            continue

        # Process frame
        processed, fb, c, q, cal, ex, conf = analyze_frame(frame)

        if processed is not None:
            out.write(processed)
        else:
            out.write(frame)

        # Progress update
        if total_frames > 0:
            pct = frame_idx / total_frames
            # More descriptive progress for 'premium' feel
            progress(pct, desc=f"🤖 AI {ex}: {c} reps | {fb} | {pct:.0%}")

    cap.release()
    out.release()

    # Log final exercise
    if session_data["is_active"] and session_data["tracker"]:
        _log_exercise(session_data["current_exercise"], session_data["tracker"])

    # Generate summary
    total_duration = time.time() - (session_data["start_time"] or time.time())
    summary_data = _build_summary_data(total_duration)
    plot = _build_session_plot()

    # Groq-powered summary
    ai_summary = generate_workout_summary(summary_data)
    
    # Raw metrics for 'every detail'
    raw_metrics = "\n\n### 📊 Raw Performance Metrics\n| Exercise | Reps | Duration | Calories | Form Quality |\n| :--- | :--- | :--- | :--- | :--- |\n"
    for ex in summary_data["exercises"]:
        raw_metrics += f"| {ex['name']} | {ex['reps']} | {ex['duration_seconds']}s | {ex['calories']} | {ex['quality']}% |\n"

    total_reps = sum(e.get("reps", 0) for e in summary_data.get("exercises", []))

    return out_path, f"Analyzed {frame_idx} frames", total_reps, plot, ai_summary + raw_metrics


def _build_summary_data(total_duration: float) -> dict:
    """Build structured summary data for Groq."""
    exercises = []
    total_cal = 0.0

    for name, log in session_data["exercise_log"].items():
        avg_q = int(sum(log["quality_scores"]) / max(len(log["quality_scores"]), 1))
        cal = log["reps"] * get_calories_per_rep(name)
        total_cal += cal
        duration = log["end_time"] - log["start_time"]
        exercises.append({
            "name": name,
            "reps": log["reps"],
            "quality": avg_q,
            "calories": round(cal, 1),
            "duration_seconds": round(duration, 1)
        })

    # Also capture the current tracker if not yet logged
    if session_data["tracker"] and session_data["current_exercise"] != "Monitoring":
        name = session_data["current_exercise"]
        if name not in session_data["exercise_log"]:
            cal = session_data["tracker"].counter * get_calories_per_rep(name)
            total_cal += cal
            exercises.append({
                "name": name,
                "reps": session_data["tracker"].counter,
                "quality": session_data["tracker"].quality_score,
                "calories": round(cal, 1),
            })

    return {
        "exercises": exercises,
        "total_duration_seconds": round(total_duration, 1),
        "total_calories": round(total_cal, 1),
    }


def _build_session_plot():
    """Build Plotly session analytics chart."""
    if not session_data["history"]:
        return None

    df = pd.DataFrame(session_data["history"])
    df["Time"] = df["Time"] - df["Time"].iloc[0]

    fig = go.Figure()

    # Reps over time
    fig.add_trace(go.Scatter(
        x=df["Time"], y=df["Count"], name="Reps",
        line=dict(color="#ff6b35", width=3),
        fill="tozeroy", fillcolor="rgba(255, 107, 53, 0.1)"
    ))

    # Quality over time
    fig.add_trace(go.Scatter(
        x=df["Time"], y=df["Quality"], name="Form Quality",
        line=dict(color="#00d4aa", width=2, dash="dot"),
        yaxis="y2"
    ))

    # Confidence
    fig.add_trace(go.Scatter(
        x=df["Time"], y=df["Confidence"].apply(lambda x: x * 100), name="Detection Confidence",
        line=dict(color="#7b68ee", width=2, dash="dash"),
        yaxis="y2"
    ))

    fig.update_layout(
        title="📊 Performance Data Over Time",
        template="plotly_dark",
        paper_bgcolor='rgba(15, 23, 42, 1)',
        plot_bgcolor='rgba(30, 41, 59, 1)',
        xaxis_title="Time (seconds)",
        yaxis=dict(title="Rep Count", side="left", range=[0, max(df["Count"].max() + 5, 10)]),
        yaxis2=dict(title="Quality / Confidence (%)", side="right", overlaying="y", range=[0, 110]),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        height=450,
        margin=dict(l=50, r=50, t=80, b=50),
    )

    return fig


# ─────────────────────────────────────────────
# Session Stats (Standalone)
# ─────────────────────────────────────────────

def get_stats_report():
    """Generate full session stats with Groq-powered summary."""
    plot = _build_session_plot()

    if session_data["start_time"]:
        duration = time.time() - session_data["start_time"]
    else:
        duration = 0

    # Log current exercise
    if session_data["tracker"] and session_data["current_exercise"] != "Monitoring":
        _log_exercise(session_data["current_exercise"], session_data["tracker"])

    summary_data = _build_summary_data(duration)
    ai_summary = generate_workout_summary(summary_data)

    return plot, ai_summary


# ─────────────────────────────────────────────
# Exercise Guide Handlers
# ─────────────────────────────────────────────

def show_exercise_guide(exercise_name):
    """Show the static guide for a selected exercise."""
    if not exercise_name:
        return "Select an exercise to view its guide."
    return format_guide_markdown(exercise_name)


def show_ai_guide(exercise_name):
    """Generate an AI-enhanced guide using Groq."""
    if not exercise_name:
        return "Select an exercise first."
    return get_ai_enhanced_guide(exercise_name)


def show_ai_tips(exercise_name):
    """Get quick AI form tips."""
    if not exercise_name:
        return "Select an exercise first."
    return get_ai_form_tips(exercise_name)


def get_exercise_info(exercise_name):
    """Get structured info for display."""
    if not exercise_name:
        return "", "", "", ""
    data = get_guide_data(exercise_name)
    muscles = ", ".join(data["muscles_primary"])
    secondary = ", ".join(data["muscles_secondary"]) if data["muscles_secondary"] else "—"
    difficulty = data["difficulty"]
    category = data["category"]
    return (
        f"**Category**: {category} | **Difficulty**: {difficulty}",
        f"**Primary**: {muscles}",
        f"**Secondary**: {secondary}",
        f"Beginner: {data['sets_reps']['beginner']} | Intermediate: {data['sets_reps']['intermediate']} | Advanced: {data['sets_reps']['advanced']}"
    )


# ─────────────────────────────────────────────
# Gradio UI
# ─────────────────────────────────────────────

css = """
.gradio-container {
    background: linear-gradient(135deg, #0f172a 0%, #1e293b 50%, #0f172a 100%);
    color: #f8fafc;
}
.gr-button-primary {
    background: linear-gradient(135deg, #ea580c, #f97316) !important;
    border: none !important;
    border-radius: 10px;
    font-weight: bold;
    font-size: 14px;
    padding: 10px 20px;
    transition: all 0.3s ease;
}
.gr-button-primary:hover {
    transform: translateY(-2px);
    box-shadow: 0 4px 15px rgba(234, 88, 12, 0.4);
}
.gr-button-secondary {
    background: linear-gradient(135deg, #1e40af, #3b82f6) !important;
    border: none !important;
    border-radius: 10px;
    font-weight: bold;
}
h1 { text-align: center; }
.markdown-block { line-height: 1.6; }
"""

with gr.Blocks(css=css, theme=gr.themes.Default(), title="AI Fitness Tracker Pro") as demo:
    gr.Markdown("# 🤖 AI Fitness Tracker Pro")
    gr.Markdown("### Autonomous Exercise Detection • Real-Time Pose Analysis • Groq AI-Powered Coaching")

    with gr.Tabs():

        # ── TAB 1: Live Workout ──
        with gr.TabItem("🚀 Live Workout"):
            gr.Markdown("##### Stream from your webcam — exercises are detected automatically")
            with gr.Row():
                with gr.Column(scale=2):
                    cam_input = gr.Image(sources=["webcam"], streaming=True, label="Live Camera Feed")
                with gr.Column(scale=2):
                    cam_output = gr.Image(label="AI Pose Analysis")
                with gr.Column(scale=1):
                    active_label = gr.Textbox(label="🎯 Detected Exercise", value="Discovering...")
                    conf_display = gr.Textbox(label="📊 Detection Confidence", value="0%")
                    reps = gr.Number(label="🔢 Rep Count", value=0)
                    quality_display = gr.Number(label="⭐ Form Quality", value=0)
                    cals = gr.Textbox(label="🔥 Calories Burned", value="0.0 kcal")
                    fb_box = gr.Textbox(label="💬 AI Feedback", value="Position yourself in view")

            cam_input.stream(
                process_webcam, inputs=[cam_input],
                outputs=[cam_output, fb_box, reps, quality_display, cals, active_label, conf_display]
            )

        # ── TAB 2: Video Analysis ──
        with gr.TabItem("📁 Video Analysis"):
            gr.Markdown("##### Upload a workout video — AI analyzes every frame with real-time pose overlay")
            with gr.Row():
                with gr.Column(scale=1):
                    vid_input = gr.Video(label="Upload Workout Video")
                    analyze_btn = gr.Button("🚀 Analyze Video", variant="primary", size="lg")
                with gr.Column(scale=1):
                    vid_output = gr.Video(label="AI-Annotated Video")

            with gr.Row():
                vid_status = gr.Textbox(label="Status", value="Upload a video to begin")
                vid_reps = gr.Number(label="Total Reps Detected", value=0)

            vid_stats = gr.Plot(label="Session Analytics")
            vid_summary = gr.Markdown(label="AI Workout Summary", value="*Upload and analyze a video to see your AI-powered workout summary*")

            analyze_btn.click(
                process_video_file, inputs=[vid_input],
                outputs=[vid_output, vid_status, vid_reps, vid_stats, vid_summary]
            )

        # ── TAB 3: Exercise Guides ──
        with gr.TabItem("📚 Exercise Guides"):
            gr.Markdown("##### Browse detailed guides for all exercises — powered by Groq AI")

            with gr.Row():
                with gr.Column(scale=1):
                    exercise_selector = gr.Dropdown(
                        choices=get_all_exercises(),
                        label="Select Exercise",
                        value="Squats",
                        interactive=True,
                    )
                    info_display = gr.Markdown(value="")
                    muscles_primary = gr.Markdown(value="")
                    muscles_secondary = gr.Markdown(value="")
                    sets_reps_display = gr.Markdown(value="")

                    gr.Markdown("---")
                    ai_tips_btn = gr.Button("🤖 Get AI Form Tips", variant="secondary")
                    ai_guide_btn = gr.Button("📖 Generate Full AI Guide", variant="primary")

                with gr.Column(scale=2):
                    guide_output = gr.Markdown(
                        value=format_guide_markdown("Squats"),
                        label="Exercise Guide"
                    )

            # Event handlers
            exercise_selector.change(
                show_exercise_guide, inputs=[exercise_selector], outputs=[guide_output]
            )
            exercise_selector.change(
                get_exercise_info, inputs=[exercise_selector],
                outputs=[info_display, muscles_primary, muscles_secondary, sets_reps_display]
            )
            ai_tips_btn.click(
                show_ai_tips, inputs=[exercise_selector], outputs=[guide_output]
            )
            ai_guide_btn.click(
                show_ai_guide, inputs=[exercise_selector], outputs=[guide_output]
            )

        # ── TAB 4: Session Analytics ──
        with gr.TabItem("📊 Session Analytics"):
            gr.Markdown("##### Full workout report with AI-powered insights")
            refresh_btn = gr.Button("📊 Generate Full Report", variant="primary", size="lg")
            analytics_plot = gr.Plot()
            analytics_summary = gr.Markdown(value="*Complete a workout first, then generate your report*")

            refresh_btn.click(
                get_stats_report,
                outputs=[analytics_plot, analytics_summary]
            )


if __name__ == "__main__":
    demo.launch()
