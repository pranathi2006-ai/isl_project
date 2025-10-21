import gymnasium as gym
from gymnasium import spaces
import pybullet as p
import pybullet_data
import numpy as np

class HumanoidWalkEnv(gym.Env):
    metadata = {'render_modes': ['human', 'rgb_array'], 'render_fps': 50}

    def __init__(self, urdf_path, render_mode=None):
        # 1. Initialize PyBullet
        self.client = p.connect(p.GUI if render_mode == "human" else p.DIRECT)
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.setGravity(0, 0, -9.81, physicsClientId=self.client)
        self.urdf_path = urdf_path

        # 2. Define Action and Observation Spaces (Must match your URDF joints)
        # ASSUMPTION: The humanoid has 8 controllable joints.
        NUM_JOINTS = 8 
        NUM_TORQUE_BINS = 5  # For DQN discretization
        
        # Action space is discrete, size = 8 joints * 5 torque settings
        self.action_space = spaces.Discrete(NUM_JOINTS * NUM_TORQUE_BINS) 

        # Observation space is continuous: 8 angles + 8 velocities + Torso pos/ori 
        OBS_DIM = NUM_JOINTS * 2 + 6 
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(OBS_DIM,), dtype=np.float32
        )
        self.humanoid_id = -1
        self.joint_indices = list(range(NUM_JOINTS)) # Example: [0, 1, 2, 3, 4, 5, 6, 7]


    def reset(self, seed=None, options=None, initial_pose=None):
        super().reset(seed=seed)
        
        # Clear previous simulation and load assets
        p.resetSimulation(physicsClientId=self.client)
        p.setGravity(0, 0, -9.81, physicsClientId=self.client)
        p.loadURDF("plane.urdf", physicsClientId=self.client)
        
        # Load Humanoid URDF 
        # Base position (X, Y, Z) and orientation (Quaternion)
        base_pos = [0, 0, 1.0] 
        self.humanoid_id = p.loadURDF(self.urdf_path, base_pos, 
                                      useFixedBase=False, physicsClientId=self.client)

        # --- CRITICAL INTEGRATION: Apply the Image-Defined Initial Pose ---
        if initial_pose is not None:
            # The initial_pose vector contains the target angle for each joint
            for i, target_angle in enumerate(initial_pose):
                # NOTE: The index must map correctly to the joints in your URDF
                p.resetJointState(self.humanoid_id, self.joint_indices[i], 
                                  target_angle, physicsClientId=self.client)
        
        # Get initial observation
        observation = self._get_observation()
        info = {}
        return observation, info


    def _get_observation(self):
        # Get joint angles and velocities
        joint_states = p.getJointStates(self.humanoid_id, self.joint_indices, physicsClientId=self.client)
        joint_positions = [state[0] for state in joint_states]
        joint_velocities = [state[1] for state in joint_states]
        
        # Get base position and orientation
        base_state = p.getBasePositionAndOrientation(self.humanoid_id, self.client)
        base_pos = list(base_state[0])
        base_ori_euler = list(p.getEulerFromQuaternion(base_state[1]))
        
        # Combine into the final state vector
        observation = np.array(base_pos + base_ori_euler + joint_positions + joint_velocities, dtype=np.float32)
        return observation

    # Placeholder functions for Phase 2
    def step(self, action):
        # Apply torque based on action...
        # Run simulation: p.stepSimulation(self.client)
        # Calculate reward: reward = self._calculate_reward()
        # Check termination: terminated = self._check_fall()
        # ... and return next_state, reward, terminated, truncated, info
        return self._get_observation(), 0.0, False, False, {}

    def render(self):
        # Implementation for rendering the scene
        pass
    
    def close(self):
        p.disconnect(self.client)