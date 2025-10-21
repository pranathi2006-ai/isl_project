import cv2
import mediapipe as mp
import numpy as np
import time

# A simplified, illustrative mapping from MediaPipe keypoints to a humanoid model
# NOTE: Your URDF joint structure MUST define the exact kinematic conversion.
KEYPOINT_MAP = {
    'R_HIP': mp.solutions.pose.PoseLandmark.RIGHT_HIP.value,
    'R_KNEE': mp.solutions.pose.PoseLandmark.RIGHT_KNEE.value,
    'R_ANKLE': mp.solutions.pose.PoseLandmark.RIGHT_ANKLE.value,
    # ... include other joints like L_HIP, L_KNEE, shoulders, elbows
    'L_HIP': mp.solutions.pose.PoseLandmark.LEFT_HIP.value,
    'L_KNEE': mp.solutions.pose.PoseLandmark.LEFT_KNEE.value,
    'L_ANKLE': mp.solutions.pose.PoseLandmark.LEFT_ANKLE.value,
    'NOSE': mp.solutions.pose.PoseLandmark.NOSE.value,
    'RIGHT_SHOULDER': mp.solutions.pose.PoseLandmark.RIGHT_SHOULDER.value,
}

def calculate_angle_3D(p1, p2, p3):
    """Calculates the angle (in radians) at point p2 formed by vectors p2-p1 and p2-p3."""
    # This is a placeholder for true 3D joint angle calculation which requires more complex geometry
    # Here, we simulate a knee-like angle from 3 (x, y, z) keypoints for demonstration
    p1 = np.array(p1)
    p2 = np.array(p2)
    p3 = np.array(p3)

    v1 = p1 - p2
    v2 = p3 - p2

    cosine_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
    angle = np.arccos(np.clip(cosine_angle, -1.0, 1.0))
    return angle # angle in radians

def image_to_initial_pose(image_path):
    """
    Module 1 implementation: Converts image to a normalized joint angle vector (theta_init).
    """
    start_time = time.time() # Start timing

    # --- Task 1.1: Image Acquisition and Preprocessing ---
    print(f"\n[M1.1] Loading image from: {image_path}")
    mp_pose = mp.solutions.pose.Pose(static_image_mode=True, model_complexity=1)
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Image not found at {image_path}")
    print(f"[M1.1] Image loaded successfully. Dimensions: {image.shape}")
    # Convert the BGR image to RGB and process it
    results = mp_pose.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    
    if not results.pose_landmarks:
        print("No person detected in the image.")
        return None

    # Use the first detected person
    landmarks = results.pose_landmarks.landmark
    
    # Check 1: Pose detection confirmation
    print(f"[M1.2] Pose detected successfully in {time.time() - start_time:.3f}s.")
    
    # Check 2: Verify coordinates for a key joint
    nose = landmarks[KEYPOINT_MAP['NOSE']]
    print(f"[M1.2] Nose Keypoint (x, y, z, conf): ({nose.x:.2f}, {nose.y:.2f}, {nose.z:.2f}, {nose.visibility:.2f})")
    
    # --- Task 1.3: Target Selection and Kinematic Conversion ---
    
    # Selection (Implicitly done here as MediaPipe returns one primary skeleton)
    print("[M1.3] Targeting single primary skeleton for conversion.")
    
    # Extract coordinates for required 3D angles
    R_HIP_coords = [landmarks[KEYPOINT_MAP['R_HIP']].x, landmarks[KEYPOINT_MAP['R_HIP']].y, landmarks[KEYPOINT_MAP['R_HIP']].z]
    R_KNEE_coords = [landmarks[KEYPOINT_MAP['R_KNEE']].x, landmarks[KEYPOINT_MAP['R_KNEE']].y, landmarks[KEYPOINT_MAP['R_KNEE']].z]
    R_ANKLE_coords = [landmarks[KEYPOINT_MAP['R_ANKLE']].x, landmarks[KEYPOINT_MAP['R_ANKLE']].y, landmarks[KEYPOINT_MAP['R_ANKLE']].z]
    # --- Kinematic Conversion (Illustrative Example) ---
    
    # Extract coordinates for required 3D angles
    R_HIP_coords = [landmarks[KEYPOINT_MAP['R_HIP']].x, landmarks[KEYPOINT_MAP['R_HIP']].y, landmarks[KEYPOINT_MAP['R_HIP']].z]
    R_KNEE_coords = [landmarks[KEYPOINT_MAP['R_KNEE']].x, landmarks[KEYPOINT_MAP['R_KNEE']].y, landmarks[KEYPOINT_MAP['R_KNEE']].z]
    R_ANKLE_coords = [landmarks[KEYPOINT_MAP['R_ANKLE']].x, landmarks[KEYPOINT_MAP['R_ANKLE']].y, landmarks[KEYPOINT_MAP['R_ANKLE']].z]

    # Calculate Right Knee Angle
    R_knee_angle = calculate_angle_3D(R_HIP_coords, R_KNEE_coords, R_ANKLE_coords)
    print(f"[M1.3] Calculated R_Knee Angle: {R_knee_angle:.4f} radians")
    
    # ASSUMPTION: The remaining 7 joint angles are derived similarly or set to a default value (e.g., 0 for a standing pose).
    # In a real project, you would derive all 8 angles based on the 25 keypoints.
    
    # theta_init must be an array of joint angles in the order expected by the URDF
    theta_init = np.array([
        R_knee_angle,  # Joint 1: Right Knee
        0.0,           # Joint 2: Right Hip Roll
        0.0,           # Joint 3: Left Hip Yaw
        0.0,           # Joint 4: Left Knee
        0.0,           # Joint 5: Torso Tilt
        0.0,           # Joint 6: Right Shoulder
        0.0,           # Joint 7: Left Shoulder
        0.0            # Joint 8: Head Tilt
    ], dtype=np.float32)

    # Sanity Check: Clip values to URDF limits if necessary, though good kinematic code should handle this.
    theta_init = np.clip(theta_init, -np.pi/2, np.pi/2) 
    print(theta_init)
    return theta_init