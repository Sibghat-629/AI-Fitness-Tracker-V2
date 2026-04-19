"""
Groq LLM Client for AI Fitness Tracker.
Uses llama-3.3-70b-versatile for workout summaries, exercise guides, and form coaching.
"""

import os
import json
from dotenv import load_dotenv

load_dotenv()

# --- Groq SDK Setup ---
_client = None

def _get_client():
    """Lazy-initialize the Groq client."""
    global _client
    if _client is None:
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key or api_key == "your_groq_api_key_here":
            return None
        try:
            from groq import Groq
            _client = Groq(api_key=api_key)
        except Exception as e:
            print(f"[Groq] Failed to initialize: {e}")
            return None
    return _client


MODEL = "llama-3.3-70b-versatile"


def _call_groq(system_prompt: str, user_prompt: str, max_tokens: int = 1024) -> str:
    """Make a Groq API call with graceful fallback."""
    client = _get_client()
    if client is None:
        return ""
    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            max_tokens=max_tokens,
            temperature=0.7,
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        print(f"[Groq] API call failed: {e}")
        return ""


# ─────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────

def generate_workout_summary(session_data: dict) -> str:
    """
    Generate a comprehensive workout summary from session data.
    
    session_data should contain:
      - exercises: list of dicts with {name, reps, quality, duration_seconds}
      - total_duration_seconds: float
      - total_calories: float
    """
    system_prompt = (
        "You are an elite AI fitness coach. Analyze the workout data provided and generate "
        "a comprehensive, motivating summary. Include:\n"
        "1. Overall workout assessment (intensity, consistency)\n"
        "2. Per-exercise breakdown with form quality analysis\n"
        "3. Calories burned estimation and accuracy notes\n"
        "4. Specific tips to improve weak areas\n"
        "5. A motivational closing statement\n\n"
        "Format with clear sections using markdown. Be specific and data-driven. "
        "Keep the tone encouraging but honest."
    )
    
    user_prompt = f"Workout Session Data:\n```json\n{json.dumps(session_data, indent=2)}\n```"
    
    result = _call_groq(system_prompt, user_prompt, max_tokens=1500)
    
    if not result:
        # Fallback static summary
        exercises = session_data.get("exercises", [])
        total_reps = sum(e.get("reps", 0) for e in exercises)
        total_cal = session_data.get("total_calories", 0)
        duration = session_data.get("total_duration_seconds", 0)
        
        lines = [
            "## 🏋️ Workout Summary",
            f"**Duration**: {duration:.0f}s | **Total Reps**: {total_reps} | **Calories**: {total_cal:.1f} kcal",
            "",
            "### Exercises Performed:",
        ]
        for ex in exercises:
            q = ex.get("quality", 0)
            quality_label = "Excellent" if q >= 90 else "Good" if q >= 70 else "Needs Work"
            lines.append(f"- **{ex.get('name', 'Unknown')}**: {ex.get('reps', 0)} reps — Form: {quality_label} ({q}%)")
        
        lines.append("")
        lines.append("*Set your GROQ_API_KEY in .env for AI-powered detailed analysis!*")
        return "\n".join(lines)
    
    return result


def generate_exercise_guide(exercise_name: str) -> str:
    """Generate a detailed exercise guide/tutorial using Groq."""
    system_prompt = (
        "You are a certified personal trainer and exercise science expert. "
        "Generate a detailed exercise guide that includes:\n"
        "1. **Overview**: What the exercise is and primary benefits\n"
        "2. **Muscles Targeted**: Primary and secondary muscle groups\n"
        "3. **Step-by-Step Instructions**: Numbered steps with precise cues\n"
        "4. **Common Mistakes**: Top 3-5 mistakes and how to fix them\n"
        "5. **Breathing Pattern**: When to inhale/exhale\n"
        "6. **Beginner Modifications**: Easier variations\n"
        "7. **Advanced Progressions**: Harder variations\n"
        "8. **Recommended Sets & Reps**: For beginners, intermediate, advanced\n\n"
        "Format with clear markdown headers. Be precise and safety-conscious."
    )
    
    user_prompt = f"Generate a complete exercise guide for: **{exercise_name}**"
    
    result = _call_groq(system_prompt, user_prompt, max_tokens=1500)
    
    if not result:
        return _get_static_guide(exercise_name)
    
    return result


def generate_form_tips(exercise_name: str, detected_issues: list = None) -> str:
    """Generate real-time form correction tips."""
    system_prompt = (
        "You are a real-time AI fitness coach watching someone exercise. "
        "Provide brief, actionable form tips (2-3 sentences max). "
        "Be specific and encouraging. Focus on the most important correction."
    )
    
    issues_text = ""
    if detected_issues:
        issues_text = f"\nDetected form issues: {', '.join(detected_issues)}"
    
    user_prompt = f"Exercise: {exercise_name}{issues_text}\nGive a quick form tip."
    
    result = _call_groq(system_prompt, user_prompt, max_tokens=200)
    
    if not result:
        tips = {
            "Squats": "Keep your chest up and push knees outward. Drive through your heels.",
            "Push-ups": "Keep your core tight, elbows at 45°. Lower until chest nearly touches ground.",
            "Bicep Curls": "Keep elbows pinned to your sides. Control the negative (lowering) phase.",
            "Jumping Jacks": "Land softly on the balls of your feet. Keep arms fully extended overhead.",
            "Lunges": "Keep front knee over ankle, not past toes. Maintain upright torso.",
            "Plank": "Engage your core, keep hips level. Don't let your lower back sag.",
            "Sit-ups": "Don't pull on your neck. Use your abs, not momentum.",
            "Burpees": "Land softly from the jump. Keep your core tight during the pushup portion.",
        }
        return tips.get(exercise_name, f"Focus on controlled movements for {exercise_name}. Maintain proper form throughout.")
    
    return result


def _get_static_guide(exercise_name: str) -> str:
    """Fallback static guide when Groq API is unavailable."""
    guides = {
        "Squats": """## 🏋️ Squats Guide
**Muscles**: Quadriceps, Glutes, Hamstrings, Core
### Instructions
1. Stand with feet shoulder-width apart, toes slightly out
2. Brace your core and keep chest proud
3. Push hips back and bend knees simultaneously
4. Lower until thighs are parallel to ground (or below)
5. Drive through heels to stand back up
### Common Mistakes
- Knees caving inward → Push knees out over toes
- Rising on toes → Keep weight in heels
- Rounding lower back → Maintain neutral spine
### Recommended
- Beginner: 3×10 | Intermediate: 4×15 | Advanced: 5×20""",

        "Push-ups": """## 💪 Push-ups Guide
**Muscles**: Chest, Triceps, Shoulders, Core
### Instructions
1. Start in a high plank, hands shoulder-width apart
2. Keep body in a straight line from head to heels
3. Lower chest toward ground, elbows at 45°
4. Push back up to full arm extension
### Common Mistakes
- Sagging hips → Squeeze glutes and brace core
- Flaring elbows → Keep them at 45°, not 90°
- Partial range → Touch chest to ground
### Recommended
- Beginner: 3×5 (knees) | Intermediate: 3×15 | Advanced: 4×25""",

        "Bicep Curls": """## 💪 Bicep Curls Guide
**Muscles**: Biceps Brachii, Brachialis, Forearms
### Instructions
1. Stand with feet hip-width apart, arms at sides
2. Hold weights with palms facing forward
3. Curl weights up by bending elbows, squeeze at top
4. Lower slowly with control (3-second negative)
### Common Mistakes
- Swinging body → Keep torso still, isolate biceps
- Moving elbows → Pin elbows to your sides
- Rushing reps → Control both up and down phases
### Recommended
- Beginner: 3×10 | Intermediate: 4×12 | Advanced: 4×15 with drop sets""",

        "Jumping Jacks": """## 🤸 Jumping Jacks Guide
**Muscles**: Full body – Calves, Shoulders, Hip Abductors, Core
### Instructions
1. Stand with feet together, arms at sides
2. Jump feet out wide while raising arms overhead
3. Jump feet back together while lowering arms
4. Maintain a rhythmic pace throughout
### Common Mistakes
- Landing flat-footed → Land on balls of feet
- Half arm extension → Reach fully overhead
- Holding breath → Breathe rhythmically
### Recommended
- Beginner: 3×20 | Intermediate: 3×40 | Advanced: 3×60""",

        "Lunges": """## 🦵 Lunges Guide
**Muscles**: Quadriceps, Glutes, Hamstrings, Calves
### Instructions
1. Stand tall, step forward with one leg
2. Lower until both knees are at 90°
3. Keep front knee over ankle
4. Push back to starting position
### Common Mistakes
- Front knee past toes → Take a longer step
- Leaning forward → Keep torso upright
- Narrow stance → Step wide enough for balance
### Recommended
- Beginner: 3×8 each leg | Intermediate: 3×12 | Advanced: 4×15 with weights""",
    }
    
    if exercise_name in guides:
        return guides[exercise_name]
    
    return f"""## 📖 {exercise_name} Guide
**This is a general guide.** Set your GROQ_API_KEY in .env for a detailed, AI-generated tutorial!

### Basic Tips
- Maintain proper form throughout each rep
- Control the movement — don't use momentum
- Breathe steadily: exhale on effort, inhale on return
- Start with lighter weights/easier variations
- Rest 60-90 seconds between sets

### Recommended
- Beginner: 3×8-10 | Intermediate: 3×12-15 | Advanced: 4×15-20"""
