import sys
import os
import time
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
from modules import perception 
from modules import environment 

# 1. Define the path to your image and URDF
SAMPLE_IMAGE_PATH = 'sample_pose.jpg' # Replace with your image file name
HUMANOID_URDF_PATH = 'assets/humanoid.urdf' 

# --- Test Perception Module ---
print("--- Testing Perception Module ---")
initial_pose_vector = perception.image_to_initial_pose(SAMPLE_IMAGE_PATH)

if initial_pose_vector is not None:
    print(f"Pose Vector Generated (8 joints): {initial_pose_vector}")
    print(f"Example Right Knee Angle (rad): {initial_pose_vector[0]:.3f}")

    # --- Test Simulation Module ---
    print("\n--- Testing Simulation Module (PyBullet) ---")
    # Use render_mode='human' to see the graphical simulation
    env = environment.HumanoidWalkEnv(HUMANOID_URDF_PATH, render_mode='human')

    # Pass the generated pose to the reset function
    observation, info = env.reset(initial_pose=initial_pose_vector)

    print("Humanoid loaded and set to image pose.")
    print(f"Initial Observation Shape: {observation.shape}")

    # Run a few simulation steps to keep the GUI open and let the agent settle
    env.step(0) # Need at least one step after reset to start simulation
    print("Simulation running. Close the PyBullet GUI window to continue...")
    time.sleep(3600) # Step with a null action (0)

    # Disconnect PyBullet
    env.close()
    print("Test successful. Environment closed.")
else:
    print("Failed to generate initial pose. Check image path/content.")