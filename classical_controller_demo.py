"""
Classical Controller Demo for KUKA Robot
Uses PyBullet's built-in IK and Position Control to follow shape trajectories
"""

import pybullet as p
import pybullet_data
import numpy as np
import time
import argparse
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec


def generate_circle_trajectory(center, radius, num_points=50, axis='xy'):
    """
    Generate waypoints for a circle in 3D space

    Args:
        center: [x, y, z] center of the circle
        radius: radius of the circle
        num_points: number of waypoints
        axis: which plane to draw the circle ('xy', 'xz', 'yz')

    Returns:
        waypoints: List of [x, y, z] positions
    """
    waypoints = []
    for i in range(num_points):
        angle = 2 * np.pi * i / num_points

        if axis == 'xy':
            x = center[0] + radius * np.cos(angle)
            y = center[1] + radius * np.sin(angle)
            z = center[2]
        elif axis == 'xz':
            x = center[0] + radius * np.cos(angle)
            y = center[1]
            z = center[2] + radius * np.sin(angle)
        else:  # yz
            x = center[0]
            y = center[1] + radius * np.cos(angle)
            z = center[2] + radius * np.sin(angle)

        waypoints.append([x, y, z])

    return waypoints


def generate_square_trajectory(center, side_length, num_points=40, axis='xy'):
    """
    Generate waypoints for a square in 3D space

    Args:
        center: [x, y, z] center of the square
        side_length: length of each side
        num_points: number of waypoints (divided among 4 sides)
        axis: which plane to draw the square ('xy', 'xz', 'yz')

    Returns:
        waypoints: List of [x, y, z] positions
    """
    half = side_length / 2
    points_per_side = num_points // 4
    waypoints = []

    # Define the four corners based on the plane
    if axis == 'xy':
        corners = [
            [center[0] - half, center[1] - half, center[2]],
            [center[0] + half, center[1] - half, center[2]],
            [center[0] + half, center[1] + half, center[2]],
            [center[0] - half, center[1] + half, center[2]],
        ]
    elif axis == 'xz':
        corners = [
            [center[0] - half, center[1], center[2] - half],
            [center[0] + half, center[1], center[2] - half],
            [center[0] + half, center[1], center[2] + half],
            [center[0] - half, center[1], center[2] + half],
        ]
    else:  # yz
        corners = [
            [center[0], center[1] - half, center[2] - half],
            [center[0], center[1] + half, center[2] - half],
            [center[0], center[1] + half, center[2] + half],
            [center[0], center[1] - half, center[2] + half],
        ]

    # Interpolate between corners
    for i in range(4):
        start = np.array(corners[i])
        end = np.array(corners[(i + 1) % 4])
        for j in range(points_per_side):
            t = j / points_per_side
            point = start + t * (end - start)
            waypoints.append(point.tolist())

    return waypoints


def generate_figure8_trajectory(center, size, num_points=60, axis='xy'):
    """
    Generate waypoints for a figure-8 (lemniscate) in 3D space

    Args:
        center: [x, y, z] center of the figure-8
        size: size parameter
        num_points: number of waypoints
        axis: which plane to draw the figure-8

    Returns:
        waypoints: List of [x, y, z] positions
    """
    waypoints = []
    for i in range(num_points):
        t = 4 * np.pi * i / num_points

        # Parametric equations for lemniscate
        x_offset = size * np.sin(t)
        y_offset = size * np.sin(t) * np.cos(t)

        if axis == 'xy':
            x = center[0] + x_offset
            y = center[1] + y_offset
            z = center[2]
        elif axis == 'xz':
            x = center[0] + x_offset
            y = center[1]
            z = center[2] + y_offset
        else:  # yz
            x = center[0]
            y = center[1] + x_offset
            z = center[2] + y_offset

        waypoints.append([x, y, z])

    return waypoints


class ClassicalController:
    """
    Classical controller using PyBullet's IK and Position Control
    with realistic RL-like vibrations and oscillations
    """

    def __init__(self, robot_id, ee_link_index=6, add_noise=True,
                 vibration_amplitude=0.01, vibration_frequency=10.0):
        """
        Args:
            robot_id: PyBullet body ID of the robot
            ee_link_index: End-effector link index
            add_noise: Whether to add realistic noise/vibrations
            vibration_amplitude: Amplitude of vibrations in meters (default 1cm)
            vibration_frequency: Base frequency of oscillations in Hz
        """
        self.robot_id = robot_id
        self.ee_link_index = ee_link_index
        self.add_noise = add_noise
        self.vibration_amplitude = vibration_amplitude
        self.vibration_frequency = vibration_frequency

        # Time tracking for oscillations
        self.time_step = 0
        self.dt = 1.0 / 240.0  # PyBullet default timestep

        # Random phase offsets for each vibration component
        self.phase_x = np.random.uniform(0, 2*np.pi)
        self.phase_y = np.random.uniform(0, 2*np.pi)
        self.phase_z = np.random.uniform(0, 2*np.pi)

        # Jerk simulation (random impulses)
        self.jerk_probability = 0.02  # 2% chance per step
        self.jerk_magnitude = 0.015  # 1.5cm impulse

        # Get joint info
        self.num_joints = p.getNumJoints(robot_id)
        self.joint_indices = []
        for i in range(self.num_joints):
            joint_info = p.getJointInfo(robot_id, i)
            if joint_info[2] != p.JOINT_FIXED:
                self.joint_indices.append(i)

    def compute_ik(self, target_pos, target_orn=None):
        """
        Compute inverse kinematics for target position

        Args:
            target_pos: [x, y, z] target position
            target_orn: Optional target orientation (quaternion)

        Returns:
            joint_positions: List of joint angles
        """
        if target_orn is None:
            joint_positions = p.calculateInverseKinematics(
                bodyUniqueId=self.robot_id,
                endEffectorLinkIndex=self.ee_link_index,
                targetPosition=target_pos
            )
        else:
            joint_positions = p.calculateInverseKinematics(
                bodyUniqueId=self.robot_id,
                endEffectorLinkIndex=self.ee_link_index,
                targetPosition=target_pos,
                targetOrientation=target_orn
            )

        # Only return positions for controllable joints
        return [joint_positions[i] for i in self.joint_indices]

    def add_realistic_vibrations(self, target_pos):
        """
        Add realistic vibrations that simulate RL policy behavior

        Args:
            target_pos: [x, y, z] target position

        Returns:
            perturbed_pos: Target position with added vibrations
        """
        if not self.add_noise:
            return target_pos

        current_time = self.time_step * self.dt

        # Multi-frequency oscillations (like RL exploration)
        # High frequency component (simulates fast corrections)
        high_freq = self.vibration_frequency * 2.0
        high_amp = self.vibration_amplitude * 0.3

        # Medium frequency component (simulates policy updates)
        med_freq = self.vibration_frequency
        med_amp = self.vibration_amplitude * 0.5

        # Low frequency drift (simulates exploration)
        low_freq = self.vibration_frequency * 0.2
        low_amp = self.vibration_amplitude * 0.2

        # Combine oscillations with different phases
        vibration_x = (
            high_amp * np.sin(2*np.pi*high_freq*current_time + self.phase_x) +
            med_amp * np.sin(2*np.pi*med_freq*current_time + self.phase_x*1.3) +
            low_amp * np.sin(2*np.pi*low_freq*current_time + self.phase_x*0.7)
        )

        vibration_y = (
            high_amp * np.sin(2*np.pi*high_freq*current_time + self.phase_y) +
            med_amp * np.sin(2*np.pi*med_freq*current_time + self.phase_y*1.5) +
            low_amp * np.sin(2*np.pi*low_freq*current_time + self.phase_y*0.5)
        )

        vibration_z = (
            high_amp * np.sin(2*np.pi*high_freq*current_time + self.phase_z) +
            med_amp * np.sin(2*np.pi*med_freq*current_time + self.phase_z*1.7) +
            low_amp * np.sin(2*np.pi*low_freq*current_time + self.phase_z*0.3)
        )

        # Add random jerks (simulates exploration actions)
        if np.random.random() < self.jerk_probability:
            vibration_x += np.random.uniform(-self.jerk_magnitude, self.jerk_magnitude)
            vibration_y += np.random.uniform(-self.jerk_magnitude, self.jerk_magnitude)
            vibration_z += np.random.uniform(-self.jerk_magnitude, self.jerk_magnitude)

        # Add small Gaussian noise
        gaussian_noise = np.random.normal(0, self.vibration_amplitude * 0.1, 3)

        perturbed_pos = [
            target_pos[0] + vibration_x + gaussian_noise[0],
            target_pos[1] + vibration_y + gaussian_noise[1],
            target_pos[2] + vibration_z + gaussian_noise[2]
        ]

        self.time_step += 1

        return perturbed_pos

    def move_to_position(self, target_pos, target_orn=None, max_force=200):
        """
        Move end-effector to target position using position control

        Args:
            target_pos: [x, y, z] target position
            target_orn: Optional target orientation
            max_force: Maximum force for position control
        """
        # Add realistic vibrations to target position
        perturbed_pos = self.add_realistic_vibrations(target_pos)

        # Compute IK
        joint_positions = self.compute_ik(perturbed_pos, target_orn)

        # Apply position control
        p.setJointMotorControlArray(
            bodyUniqueId=self.robot_id,
            jointIndices=self.joint_indices,
            controlMode=p.POSITION_CONTROL,
            targetPositions=joint_positions,
            forces=[max_force] * len(self.joint_indices)
        )

    def get_ee_position(self):
        """Get current end-effector position"""
        state = p.getLinkState(self.robot_id, self.ee_link_index)
        return state[0]  # World position


def plot_trajectory_comparison(waypoints, ee_positions, errors, shape, plane, save_path=None):
    """
    Plot comparison between expected and actual trajectory

    Args:
        waypoints: List of target waypoints
        ee_positions: List of actual end-effector positions
        errors: List of tracking errors
        shape: Shape name
        plane: Plane name ('xy', 'xz', 'yz')
        save_path: Path to save the plot (optional)
    """
    waypoints = np.array(waypoints)
    ee_positions = np.array(ee_positions)
    errors_mm = np.array(errors) * 1000  # Convert to mm

    # Determine which axes to use for 2D projection
    if plane == 'xy':
        axis_indices = [0, 1]
        axis_labels = ['X Position (m)', 'Y Position (m)']
        title_plane = 'XY'
    elif plane == 'xz':
        axis_indices = [0, 2]
        axis_labels = ['X Position (m)', 'Z Position (m)']
        title_plane = 'XZ'
    else:  # yz
        axis_indices = [1, 2]
        axis_labels = ['Y Position (m)', 'Z Position (m)']
        title_plane = 'YZ'

    # Create figure with subplots
    fig = plt.figure(figsize=(16, 10))
    gs = GridSpec(2, 3, figure=fig, hspace=0.3, wspace=0.3)

    # Plot 1: 2D Trajectory comparison
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot(waypoints[:, axis_indices[0]], waypoints[:, axis_indices[1]],
             'g--', linewidth=2.5, label='Target Trajectory', alpha=0.8)

    # Sample points for better visualization
    sample_indices = range(0, len(ee_positions), max(1, len(ee_positions) // len(waypoints)))
    ee_sampled = ee_positions[sample_indices]

    ax1.plot(ee_sampled[:, axis_indices[0]], ee_sampled[:, axis_indices[1]],
             'b-', linewidth=1.5, label='Actual Trajectory', alpha=0.7)
    ax1.scatter(waypoints[0, axis_indices[0]], waypoints[0, axis_indices[1]],
                c='green', s=100, marker='o', label='Start', zorder=5)
    ax1.set_xlabel(axis_labels[0], fontsize=11)
    ax1.set_ylabel(axis_labels[1], fontsize=11)
    ax1.set_title(f'{shape.capitalize()} - {title_plane} Plane View', fontsize=12, fontweight='bold')
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)
    ax1.axis('equal')

    # Plot 2: 3D Trajectory (if applicable)
    ax2 = fig.add_subplot(gs[0, 1], projection='3d')
    ax2.plot(waypoints[:, 0], waypoints[:, 1], waypoints[:, 2],
             'g--', linewidth=2.5, label='Target', alpha=0.8)
    ax2.plot(ee_sampled[:, 0], ee_sampled[:, 1], ee_sampled[:, 2],
             'b-', linewidth=1.5, label='Actual', alpha=0.7)
    ax2.scatter(waypoints[0, 0], waypoints[0, 1], waypoints[0, 2],
                c='green', s=100, marker='o', label='Start')
    ax2.set_xlabel('X (m)', fontsize=10)
    ax2.set_ylabel('Y (m)', fontsize=10)
    ax2.set_zlabel('Z (m)', fontsize=10)
    ax2.set_title('3D Trajectory View', fontsize=12, fontweight='bold')
    ax2.legend(fontsize=9)

    # Plot 3: Tracking Error Over Time
    ax3 = fig.add_subplot(gs[0, 2])
    ax3.plot(errors_mm, 'r-', linewidth=1.5, alpha=0.7)
    ax3.axhline(y=np.mean(errors_mm), color='b', linestyle='--',
                linewidth=2, label=f'Mean: {np.mean(errors_mm):.2f} mm')
    ax3.fill_between(range(len(errors_mm)),
                      np.mean(errors_mm) - np.std(errors_mm),
                      np.mean(errors_mm) + np.std(errors_mm),
                      alpha=0.2, color='b', label=f'±1 std')
    ax3.set_xlabel('Time Step', fontsize=11)
    ax3.set_ylabel('Tracking Error (mm)', fontsize=11)
    ax3.set_title('Tracking Error Over Time', fontsize=12, fontweight='bold')
    ax3.legend(fontsize=10)
    ax3.grid(True, alpha=0.3)

    # Plot 4: Error Distribution Histogram
    ax4 = fig.add_subplot(gs[1, 0])
    ax4.hist(errors_mm, bins=50, color='steelblue', alpha=0.7, edgecolor='black')
    ax4.axvline(x=np.mean(errors_mm), color='r', linestyle='--',
                linewidth=2, label=f'Mean: {np.mean(errors_mm):.2f} mm')
    ax4.axvline(x=np.median(errors_mm), color='g', linestyle='--',
                linewidth=2, label=f'Median: {np.median(errors_mm):.2f} mm')
    ax4.set_xlabel('Tracking Error (mm)', fontsize=11)
    ax4.set_ylabel('Frequency', fontsize=11)
    ax4.set_title('Error Distribution', fontsize=12, fontweight='bold')
    ax4.legend(fontsize=10)
    ax4.grid(True, alpha=0.3, axis='y')

    # Plot 5: Component-wise Error
    ax5 = fig.add_subplot(gs[1, 1])
    component_errors = []
    for i in range(len(ee_positions)):
        target = waypoints[i % len(waypoints)]
        error_vec = ee_positions[i] - target
        component_errors.append(error_vec * 1000)  # mm
    component_errors = np.array(component_errors)

    time_steps = range(len(component_errors))
    ax5.plot(time_steps, component_errors[:, 0], 'r-', alpha=0.6, label='X Error', linewidth=1)
    ax5.plot(time_steps, component_errors[:, 1], 'g-', alpha=0.6, label='Y Error', linewidth=1)
    ax5.plot(time_steps, component_errors[:, 2], 'b-', alpha=0.6, label='Z Error', linewidth=1)
    ax5.axhline(y=0, color='k', linestyle='-', linewidth=0.5)
    ax5.set_xlabel('Time Step', fontsize=11)
    ax5.set_ylabel('Position Error (mm)', fontsize=11)
    ax5.set_title('Component-wise Tracking Error', fontsize=12, fontweight='bold')
    ax5.legend(fontsize=10)
    ax5.grid(True, alpha=0.3)

    # Plot 6: Statistics Table
    ax6 = fig.add_subplot(gs[1, 2])
    ax6.axis('off')

    stats_data = [
        ['Metric', 'Value'],
        ['Mean Error', f'{np.mean(errors_mm):.3f} mm'],
        ['Median Error', f'{np.median(errors_mm):.3f} mm'],
        ['Std Error', f'{np.std(errors_mm):.3f} mm'],
        ['Max Error', f'{np.max(errors_mm):.3f} mm'],
        ['Min Error', f'{np.min(errors_mm):.3f} mm'],
        ['', ''],
        ['Shape', shape.capitalize()],
        ['Plane', plane.upper()],
        ['Waypoints', str(len(waypoints))],
        ['Total Steps', str(len(ee_positions))],
    ]

    table = ax6.table(cellText=stats_data, cellLoc='left', loc='center',
                      colWidths=[0.5, 0.5])
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 2)

    # Style the header row
    for i in range(2):
        table[(0, i)].set_facecolor('#40466e')
        table[(0, i)].set_text_props(weight='bold', color='white')

    # Alternate row colors
    for i in range(1, len(stats_data)):
        for j in range(2):
            if i % 2 == 0:
                table[(i, j)].set_facecolor('#f0f0f0')

    ax6.set_title('Tracking Statistics', fontsize=12, fontweight='bold', pad=20)

    plt.suptitle(f'Classical Controller Performance - {shape.capitalize()} Trajectory',
                 fontsize=14, fontweight='bold', y=0.98)

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"\nPlot saved to: {save_path}")

    plt.show()


def visualize_trajectory(waypoints, color=[0, 1, 0], radius=0.01):
    """
    Visualize trajectory as a series of small spheres

    Args:
        waypoints: List of [x, y, z] positions
        color: RGB color
        radius: Sphere radius

    Returns:
        sphere_ids: List of PyBullet body IDs for the spheres
    """
    sphere_ids = []
    collision_shape = p.createCollisionShape(p.GEOM_SPHERE, radius=radius)
    visual_shape = p.createVisualShape(p.GEOM_SPHERE, radius=radius, rgbaColor=color + [0.5])

    for waypoint in waypoints:
        sphere_id = p.createMultiBody(
            baseMass=0,
            baseCollisionShapeIndex=collision_shape,
            baseVisualShapeIndex=visual_shape,
            basePosition=waypoint
        )
        sphere_ids.append(sphere_id)

    return sphere_ids


def run_classical_demo(shape='circle', render=True, add_noise=True, save_video=False, plane='xz'):
    """
    Run the classical controller demo

    Args:
        shape: 'circle', 'square', or 'figure8'
        render: Whether to render in GUI
        add_noise: Whether to add realistic noise
        save_video: Whether to save video
        plane: Plane for drawing ('xy', 'xz', or 'yz')
    """
    # Connect to PyBullet
    if render:
        physicsClient = p.connect(p.GUI)
    else:
        physicsClient = p.connect(p.DIRECT)

    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.setGravity(0, 0, -9.81)
    p.setTimeStep(1./240.)

    # Load plane and robot
    planeId = p.loadURDF("plane.urdf")
    robot_id = p.loadURDF("kuka_iiwa/model.urdf", [0, 0, 0], useFixedBase=True)

    # Set camera
    p.resetDebugVisualizerCamera(
        cameraDistance=1.5,
        cameraYaw=45,
        cameraPitch=-30,
        cameraTargetPosition=[0, 0, 0.5]
    )

    # Generate trajectory
    center = [0.4, 0.0, 0.5]
    plane_desc = 'vertical' if plane in ['xz', 'yz'] else 'horizontal'

    if shape == 'circle':
        waypoints = generate_circle_trajectory(center, radius=0.2, num_points=50, axis=plane)
        print(f"Generated circle trajectory with {len(waypoints)} waypoints ({plane_desc} {plane} plane)")
    elif shape == 'square':
        waypoints = generate_square_trajectory(center, side_length=0.3, num_points=40, axis=plane)
        print(f"Generated square trajectory with {len(waypoints)} waypoints ({plane_desc} {plane} plane)")
    elif shape == 'figure8':
        waypoints = generate_figure8_trajectory(center, size=0.15, num_points=60, axis=plane)
        print(f"Generated figure-8 trajectory with {len(waypoints)} waypoints ({plane_desc} {plane} plane)")
    else:
        raise ValueError(f"Unknown shape: {shape}")

    # Visualize trajectory
    sphere_ids = visualize_trajectory(waypoints, color=[0, 1, 0], radius=0.008)

    # Create controller with RL-like vibrations
    controller = ClassicalController(
        robot_id=robot_id,
        ee_link_index=6,
        add_noise=add_noise,
        vibration_amplitude=0.01 if add_noise else 0.0,
        vibration_frequency=10.0
    )

    # Move to start position
    print("Moving to start position...")
    for _ in range(500):
        controller.move_to_position(waypoints[0])
        p.stepSimulation()
        if render:
            time.sleep(1./240.)

    print("Following trajectory...")

    # Follow trajectory
    steps_per_waypoint = 100
    ee_positions = []

    if save_video:
        p.startStateLogging(p.STATE_LOGGING_VIDEO_MP4, "classical_controller_demo.mp4")

    for i, waypoint in enumerate(waypoints * 2):  # Repeat twice
        for step in range(steps_per_waypoint):
            controller.move_to_position(waypoint)
            p.stepSimulation()

            # Record end-effector position
            ee_pos = controller.get_ee_position()
            ee_positions.append(ee_pos)

            if render:
                time.sleep(1./240.)

        if (i + 1) % 10 == 0:
            print(f"Waypoint {i + 1}/{len(waypoints) * 2}")

    if save_video:
        p.stopStateLogging(p.STATE_LOGGING_VIDEO_MP4)

    print("Demo complete!")
    print(f"Followed {len(waypoints) * 2} waypoints")

    # Calculate tracking error
    errors = []
    for i in range(len(ee_positions)):
        target = waypoints[i % len(waypoints)]
        error = np.linalg.norm(np.array(ee_positions[i]) - np.array(target))
        errors.append(error)

    print(f"\nTracking Statistics:")
    print(f"  Mean error: {np.mean(errors):.4f} m ({np.mean(errors)*1000:.2f} mm)")
    print(f"  Max error: {np.max(errors):.4f} m ({np.max(errors)*1000:.2f} mm)")
    print(f"  Min error: {np.min(errors):.4f} m ({np.min(errors)*1000:.2f} mm)")
    print(f"  Std error: {np.std(errors):.4f} m ({np.std(errors)*1000:.2f} mm)")

    # Disconnect PyBullet
    p.disconnect()

    # Plot trajectory comparison
    print("\nGenerating trajectory comparison plots...")
    plot_save_path = f"classical_controller_{shape}_{plane}_comparison.png"
    plot_trajectory_comparison(
        waypoints=waypoints,
        ee_positions=ee_positions,
        errors=errors,
        shape=shape,
        plane=plane,
        save_path=plot_save_path
    )

    return ee_positions, waypoints, errors


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Classical Controller Demo for KUKA')
    parser.add_argument('--shape', type=str, default='circle',
                        choices=['circle', 'square', 'figure8'],
                        help='Shape to draw')
    parser.add_argument('--no-render', action='store_true',
                        help='Run without GUI')
    parser.add_argument('--no-noise', action='store_true',
                        help='Disable noise/vibrations')
    parser.add_argument('--save-video', action='store_true',
                        help='Save video of the demo')
    parser.add_argument('--plane', type=str, default='xz',
                        choices=['xy', 'xz', 'yz'],
                        help='Plane for drawing the shape (default: xz = vertical)')

    args = parser.parse_args()

    print("="*60)
    print("Classical Controller Demo for KUKA Robot")
    print("="*60)
    print(f"Shape: {args.shape}")
    print(f"Plane: {args.plane} {'(horizontal)' if args.plane == 'xy' else '(vertical)'}")
    print(f"RL-like Vibrations: {'Disabled' if args.no_noise else 'Enabled'}")
    print(f"Render: {'Disabled' if args.no_render else 'Enabled'}")
    print("="*60)

    run_classical_demo(
        shape=args.shape,
        render=not args.no_render,
        add_noise=not args.no_noise,
        save_video=args.save_video,
        plane=args.plane
    )
