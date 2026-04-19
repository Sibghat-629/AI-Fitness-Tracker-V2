import numpy as np
from exercises_logic import ActivityDiscovery
import time

def test_engine():
    print("🚀 Testing Fitness Tracker AI Engine...")
    discovery = ActivityDiscovery()
    
    # Mock some data (roughly standing)
    # [17, 3] array: x, y, conf
    mock_standing = np.zeros((17, 3))
    mock_standing[5] = [100, 100, 0.9] # L_Sh
    mock_standing[6] = [120, 100, 0.9] # R_Sh
    mock_standing[11] = [100, 200, 0.9] # L_Hip
    mock_standing[12] = [120, 200, 0.9] # R_Hip
    mock_standing[13] = [100, 300, 0.9] # L_Knee
    mock_standing[14] = [120, 300, 0.9] # R_Knee
    mock_standing[15] = [100, 400, 0.9] # L_Ankle
    mock_standing[16] = [120, 400, 0.9] # R_Ankle
    
    # Mock some data (roughly squatting down)
    mock_squat = mock_standing.copy()
    mock_squat[13] = [100, 250, 0.9] # Knee moved up relative to hip/ankle in screen coords? 
    # Wait, y increases downwards. So if hips drop, hip_y increases.
    mock_squat[11][1] = 280 
    mock_squat[12][1] = 280

    print("--- 1. Running Calibration (Standing for 20 frames) ---")
    for _ in range(20):
        res = discovery.process(mock_standing)
        if discovery.similarity_engine.is_calibrated:
            print(f"Frame {discovery.frame_count}: [✓] CALIBRATED")
            break
        print(f"Frame {discovery.frame_count}: Calibrating...")

    print("\n--- 2. Running Squats (20 frames) ---")
    for _ in range(20):
        res = discovery.process(mock_squat)
        print(f"Frame {discovery.frame_count}: Detected -> {res} (Conf: {discovery.detection_confidence:.2f})")
    
    print("\n✅ Engine Test Complete.")

if __name__ == "__main__":
    test_engine()
