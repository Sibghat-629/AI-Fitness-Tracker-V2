"""
Exercise Guide System for the AI Fitness Tracker.
Provides structured guide data + Groq-powered AI enhancements.
"""

from groq_client import generate_exercise_guide, generate_form_tips


# ─────────────────────────────────────────────
# Static Exercise Database
# ─────────────────────────────────────────────

EXERCISE_DATABASE = {
    "Squats": {
        "category": "Lower Body",
        "difficulty": "Beginner",
        "muscles_primary": ["Quadriceps", "Glutes"],
        "muscles_secondary": ["Hamstrings", "Core", "Calves"],
        "calories_per_rep": 0.6,
        "instructions": [
            "Stand with feet shoulder-width apart, toes slightly turned out",
            "Brace your core and keep your chest proud",
            "Push hips back and bend knees simultaneously",
            "Lower until thighs are at least parallel to ground",
            "Drive through your heels to return to standing",
        ],
        "common_mistakes": [
            "Knees caving inward — push knees out over toes",
            "Rising onto toes — keep weight in your heels",
            "Rounding lower back — maintain a neutral spine",
            "Not going deep enough — aim for parallel or below",
        ],
        "breathing": "Inhale on the way down, exhale as you push up",
        "sets_reps": {"beginner": "3×10", "intermediate": "4×15", "advanced": "5×20"},
    },
    "Push-ups": {
        "category": "Upper Body",
        "difficulty": "Beginner",
        "muscles_primary": ["Chest", "Triceps"],
        "muscles_secondary": ["Shoulders", "Core"],
        "calories_per_rep": 0.5,
        "instructions": [
            "Start in a high plank, hands just outside shoulder-width",
            "Keep your body in a straight line from head to heels",
            "Lower your chest toward the ground, elbows at 45°",
            "Push back up to full arm extension",
            "Do not let your hips sag or pike up",
        ],
        "common_mistakes": [
            "Sagging hips — squeeze glutes and brace core",
            "Flaring elbows at 90° — keep them at 45°",
            "Partial range of motion — chest should nearly touch ground",
            "Looking up — keep neck neutral, gaze at floor",
        ],
        "breathing": "Inhale on the way down, exhale as you push up",
        "sets_reps": {"beginner": "3×5 (knees)", "intermediate": "3×15", "advanced": "4×25"},
    },
    "Bicep Curls": {
        "category": "Upper Body",
        "difficulty": "Beginner",
        "muscles_primary": ["Biceps Brachii"],
        "muscles_secondary": ["Brachialis", "Forearms"],
        "calories_per_rep": 0.3,
        "instructions": [
            "Stand with feet hip-width apart, arms at sides",
            "Hold weights with palms facing forward (supinated grip)",
            "Curl weights up by bending elbows, squeeze at the top",
            "Lower slowly with control (3-second eccentric)",
            "Keep elbows pinned to your sides throughout",
        ],
        "common_mistakes": [
            "Swinging the body — keep torso stationary",
            "Moving elbows forward — pin them at your sides",
            "Rushing the negative — lower with a 3-second count",
            "Using too much weight — prioritize form over load",
        ],
        "breathing": "Exhale as you curl up, inhale as you lower",
        "sets_reps": {"beginner": "3×10", "intermediate": "4×12", "advanced": "4×15 + drop sets"},
    },
    "Jumping Jacks": {
        "category": "Cardio",
        "difficulty": "Beginner",
        "muscles_primary": ["Full Body"],
        "muscles_secondary": ["Calves", "Shoulders", "Hip Abductors"],
        "calories_per_rep": 0.2,
        "instructions": [
            "Stand with feet together, arms at your sides",
            "Jump feet out wide while raising arms overhead",
            "Jump feet back together while lowering arms",
            "Maintain a consistent, rhythmic pace",
            "Land softly on the balls of your feet",
        ],
        "common_mistakes": [
            "Landing flat-footed — land on balls of feet",
            "Half arm extension — reach fully overhead",
            "Holding breath — breathe rhythmically",
            "Going too fast — maintain control and form",
        ],
        "breathing": "Breathe rhythmically — inhale on the out, exhale on the in",
        "sets_reps": {"beginner": "3×20", "intermediate": "3×40", "advanced": "3×60"},
    },
    "Lunges": {
        "category": "Lower Body",
        "difficulty": "Beginner",
        "muscles_primary": ["Quadriceps", "Glutes"],
        "muscles_secondary": ["Hamstrings", "Calves", "Core"],
        "calories_per_rep": 0.5,
        "instructions": [
            "Stand tall with feet hip-width apart",
            "Step forward with one leg into a long stride",
            "Lower until both knees are at 90 degrees",
            "Keep front knee directly over your ankle",
            "Push through front heel to return to start",
        ],
        "common_mistakes": [
            "Front knee past toes — take a longer step",
            "Leaning forward — keep torso upright",
            "Narrow stance — step wide enough for balance",
            "Dropping back knee to floor hard — hover just above",
        ],
        "breathing": "Inhale as you step down, exhale as you push back up",
        "sets_reps": {"beginner": "3×8 each", "intermediate": "3×12 each", "advanced": "4×15 each with weights"},
    },
    "Plank": {
        "category": "Core",
        "difficulty": "Beginner",
        "muscles_primary": ["Core", "Rectus Abdominis"],
        "muscles_secondary": ["Shoulders", "Glutes", "Lower Back"],
        "calories_per_rep": 0.1,  # per second
        "instructions": [
            "Start in a forearm plank, elbows under shoulders",
            "Keep your body in a straight line from head to heels",
            "Engage your core by pulling belly button toward spine",
            "Squeeze your glutes and quadriceps",
            "Hold the position — do not let your hips sag or pike",
        ],
        "common_mistakes": [
            "Sagging hips — engage core and squeeze glutes",
            "Piking hips too high — lower to a straight line",
            "Holding breath — breathe steadily",
            "Looking up — keep neck neutral, gaze at floor",
        ],
        "breathing": "Breathe steadily throughout — never hold your breath",
        "sets_reps": {"beginner": "3×20s", "intermediate": "3×45s", "advanced": "3×90s"},
    },
    "Sit-ups": {
        "category": "Core",
        "difficulty": "Beginner",
        "muscles_primary": ["Rectus Abdominis"],
        "muscles_secondary": ["Hip Flexors", "Obliques"],
        "calories_per_rep": 0.4,
        "instructions": [
            "Lie on your back, knees bent, feet flat on floor",
            "Cross arms over chest or place hands behind ears",
            "Engage core and curl your torso up toward your knees",
            "Lower back down with control",
            "Keep feet grounded throughout",
        ],
        "common_mistakes": [
            "Pulling on neck — use core muscles, not hands",
            "Using momentum — move slowly and deliberately",
            "Arching lower back — press it into the floor at start",
        ],
        "breathing": "Exhale as you curl up, inhale as you lower",
        "sets_reps": {"beginner": "3×10", "intermediate": "3×20", "advanced": "4×25"},
    },
    "Burpees": {
        "category": "Full Body / Cardio",
        "difficulty": "Intermediate",
        "muscles_primary": ["Full Body"],
        "muscles_secondary": ["Chest", "Legs", "Core", "Shoulders"],
        "calories_per_rep": 1.0,
        "instructions": [
            "Stand with feet shoulder-width apart",
            "Drop into a squat and place hands on the floor",
            "Jump feet back into a plank/pushup position",
            "Perform a pushup (optional for beginners)",
            "Jump feet forward to your hands",
            "Explosively jump up with arms overhead",
        ],
        "common_mistakes": [
            "Landing hard — absorb impact by bending knees",
            "Skipping the pushup — include it for full benefit",
            "Rounding back in plank — keep core tight",
        ],
        "breathing": "Exhale on the jump, inhale on the way down",
        "sets_reps": {"beginner": "3×5", "intermediate": "3×10", "advanced": "5×15"},
    },
    "Mountain Climbers": {
        "category": "Cardio / Core",
        "difficulty": "Intermediate",
        "muscles_primary": ["Core", "Hip Flexors"],
        "muscles_secondary": ["Shoulders", "Quadriceps"],
        "calories_per_rep": 0.3,
        "instructions": [
            "Start in a high plank position, shoulders over wrists",
            "Drive one knee toward your chest",
            "Quickly switch, driving the other knee forward",
            "Alternate rapidly while maintaining plank form",
            "Keep hips level — don't bounce them up and down",
        ],
        "common_mistakes": [
            "Piking hips — keep them level with shoulders",
            "Going too slow — maintain a brisk pace",
            "Rounding upper back — keep chest proud",
        ],
        "breathing": "Breathe rhythmically, exhale with each knee drive",
        "sets_reps": {"beginner": "3×10 each", "intermediate": "3×20 each", "advanced": "4×30 each"},
    },
    "High Knees": {
        "category": "Cardio",
        "difficulty": "Beginner",
        "muscles_primary": ["Hip Flexors", "Quadriceps"],
        "muscles_secondary": ["Core", "Calves"],
        "calories_per_rep": 0.2,
        "instructions": [
            "Stand with feet hip-width apart",
            "Drive one knee up to hip height",
            "Quickly switch to the other knee",
            "Pump arms in opposition to legs",
            "Stay on the balls of your feet",
        ],
        "common_mistakes": [
            "Knees not high enough — aim for hip height",
            "Flat-footed landing — stay on balls of feet",
            "Slouching — keep torso upright",
        ],
        "breathing": "Breathe rhythmically throughout",
        "sets_reps": {"beginner": "3×15 each", "intermediate": "3×25 each", "advanced": "4×30 each"},
    },
    "Shadow Boxing": {
        "category": "Cardio / Upper Body",
        "difficulty": "Beginner",
        "muscles_primary": ["Shoulders", "Arms"],
        "muscles_secondary": ["Core", "Legs"],
        "calories_per_rep": 0.15,
        "instructions": [
            "Stand in a boxing stance — dominant foot slightly back",
            "Keep hands up near your chin (guard position)",
            "Throw punches with full extension and snap back",
            "Rotate your hips and shoulders into each punch",
            "Stay light on your feet, moving constantly",
        ],
        "common_mistakes": [
            "Dropping hands — keep guard up at all times",
            "Punching from the arm only — rotate hips for power",
            "Standing flat-footed — stay on balls of feet",
        ],
        "breathing": "Exhale sharply with each punch",
        "sets_reps": {"beginner": "3×1min", "intermediate": "3×2min", "advanced": "5×3min"},
    },
    "Shoulder Press": {
        "category": "Upper Body",
        "difficulty": "Intermediate",
        "muscles_primary": ["Deltoids"],
        "muscles_secondary": ["Triceps", "Upper Chest", "Core"],
        "calories_per_rep": 0.4,
        "instructions": [
            "Stand or sit with weights at shoulder height",
            "Press weights overhead until arms are fully extended",
            "Lower back to shoulder height with control",
            "Keep core braced throughout the movement",
            "Don't arch your lower back at the top",
        ],
        "common_mistakes": [
            "Arching back — brace core and keep ribs down",
            "Not full extension — lock out arms at the top",
            "Using momentum — press with slow control",
        ],
        "breathing": "Exhale as you press up, inhale as you lower",
        "sets_reps": {"beginner": "3×8", "intermediate": "4×10", "advanced": "4×12"},
    },
    "Yoga (Tree)": {
        "category": "Balance / Flexibility",
        "difficulty": "Beginner",
        "muscles_primary": ["Core", "Legs"],
        "muscles_secondary": ["Ankles", "Hip Stabilizers"],
        "calories_per_rep": 0.05,
        "instructions": [
            "Stand on one leg, foot firmly rooted",
            "Place other foot on inner thigh or calf (not on knee)",
            "Bring hands together at chest or extend overhead",
            "Find a focal point to gaze at for balance",
            "Hold for 30-60 seconds, then switch sides",
        ],
        "common_mistakes": [
            "Placing foot on knee — position on thigh or calf only",
            "Looking around — fix gaze on one point",
            "Tensing up — relax shoulders and breathe",
        ],
        "breathing": "Breathe deeply and steadily throughout the hold",
        "sets_reps": {"beginner": "2×20s each", "intermediate": "3×30s each", "advanced": "3×60s each"},
    },
    "Yoga (Warrior)": {
        "category": "Balance / Strength",
        "difficulty": "Beginner",
        "muscles_primary": ["Quadriceps", "Shoulders"],
        "muscles_secondary": ["Core", "Glutes", "Hamstrings"],
        "calories_per_rep": 0.05,
        "instructions": [
            "Step one foot back 3-4 feet into a lunge position",
            "Bend front knee to 90°, back leg stays straight",
            "Raise arms overhead or extend to sides (Warrior II)",
            "Keep hips square and chest lifted",
            "Hold for 30-60 seconds, then switch sides",
        ],
        "common_mistakes": [
            "Front knee past toes — don't over-extend",
            "Collapsing back arch — keep spine neutral",
            "Dropping arms — keep them engaged and active",
        ],
        "breathing": "Breathe deeply, expanding the ribcage",
        "sets_reps": {"beginner": "2×20s each", "intermediate": "3×30s each", "advanced": "3×60s each"},
    },
    "Deadlifts": {
        "category": "Full Body",
        "difficulty": "Intermediate",
        "muscles_primary": ["Hamstrings", "Glutes", "Lower Back"],
        "muscles_secondary": ["Core", "Forearms", "Traps"],
        "calories_per_rep": 0.7,
        "instructions": [
            "Stand with feet hip-width apart, weight in front of shins",
            "Hinge at hips, push butt back, grip the weight",
            "Keep back flat, chest up, shoulders back",
            "Drive through heels to stand up, squeezing glutes at top",
            "Lower with control by pushing hips back",
        ],
        "common_mistakes": [
            "Rounding lower back — keep it flat and braced",
            "Pulling with arms — drive with legs and hips",
            "Weight drifting from shins — keep bar close to body",
        ],
        "breathing": "Inhale and brace before lifting, exhale at the top",
        "sets_reps": {"beginner": "3×8", "intermediate": "4×10", "advanced": "5×5 heavy"},
    },
    "Calf Raises": {
        "category": "Lower Body",
        "difficulty": "Beginner",
        "muscles_primary": ["Gastrocnemius", "Soleus"],
        "muscles_secondary": ["Tibialis Anterior"],
        "calories_per_rep": 0.15,
        "instructions": [
            "Stand with feet hip-width apart near a wall for balance",
            "Rise up onto the balls of your feet",
            "Squeeze your calves at the top for 1-2 seconds",
            "Lower slowly back to the ground",
            "Keep your core engaged throughout",
        ],
        "common_mistakes": [
            "Bouncing — use slow, controlled movements",
            "Not full range — lower heels below the step if using one",
            "Rolling ankles — keep weight centered on balls of feet",
        ],
        "breathing": "Exhale as you rise, inhale as you lower",
        "sets_reps": {"beginner": "3×15", "intermediate": "3×20", "advanced": "4×25"},
    },
}


# ─────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────

def get_all_exercises():
    """Return list of all exercise names."""
    return list(EXERCISE_DATABASE.keys())


def get_guide_data(exercise_name: str) -> dict:
    """Get structured guide data for an exercise."""
    return EXERCISE_DATABASE.get(exercise_name, {
        "category": "General",
        "difficulty": "Intermediate",
        "muscles_primary": ["Various"],
        "muscles_secondary": [],
        "calories_per_rep": 0.3,
        "instructions": ["Perform the exercise with proper form"],
        "common_mistakes": ["Using momentum instead of controlled movement"],
        "breathing": "Breathe steadily throughout",
        "sets_reps": {"beginner": "3×8", "intermediate": "3×12", "advanced": "4×15"},
    })


def get_calories_per_rep(exercise_name: str) -> float:
    """Get calories burned per rep for an exercise."""
    data = get_guide_data(exercise_name)
    return data.get("calories_per_rep", 0.3)


def format_guide_markdown(exercise_name: str) -> str:
    """Format a guide as markdown for display in the UI."""
    data = get_guide_data(exercise_name)
    
    muscles = ", ".join(data["muscles_primary"])
    secondary = ", ".join(data["muscles_secondary"]) if data["muscles_secondary"] else "—"
    
    lines = [
        f"# 📖 {exercise_name}",
        f"**Category**: {data['category']} | **Difficulty**: {data['difficulty']}",
        "",
        f"**Primary Muscles**: {muscles}",
        f"**Secondary Muscles**: {secondary}",
        "",
        "## 📋 Step-by-Step Instructions",
    ]
    for i, step in enumerate(data["instructions"], 1):
        lines.append(f"{i}. {step}")
    
    lines.append("")
    lines.append("## ⚠️ Common Mistakes")
    for mistake in data["common_mistakes"]:
        lines.append(f"- {mistake}")
    
    lines.append("")
    lines.append(f"## 🌬️ Breathing")
    lines.append(data["breathing"])
    
    lines.append("")
    lines.append("## 🎯 Recommended Sets & Reps")
    sr = data["sets_reps"]
    lines.append(f"- 🟢 Beginner: {sr['beginner']}")
    lines.append(f"- 🟡 Intermediate: {sr['intermediate']}")
    lines.append(f"- 🔴 Advanced: {sr['advanced']}")
    
    return "\n".join(lines)


def get_ai_enhanced_guide(exercise_name: str) -> str:
    """Get an AI-enhanced guide using Groq (with static fallback)."""
    return generate_exercise_guide(exercise_name)


def get_ai_form_tips(exercise_name: str, issues: list = None) -> str:
    """Get AI-generated form tips for an exercise."""
    return generate_form_tips(exercise_name, issues)
