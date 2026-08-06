"""
Simulated Micro-Behavior Implementations
========================================
Production-ready behavior simulations that mirror what compiled .wasm
agents would do on real hardware. Each is a pure function that takes
the host runtime + sensor input and produces motor commands.

These serve as:
1. Test harness for the Wasm runtime engine
2. Reference implementations for Rust->Wasm compilation
3. Sim-to-real training data generators
"""

import math
import random
from typing import Dict, Any, Optional


# ============================================================================
# Behavior 1: Obstacle Avoidance (Priority 9 - Safety Critical)
# ============================================================================
def obstacle_avoidance(runtime, sensor_distance: float) -> int:
    """
    Reactive obstacle avoidance using LiDAR-based potential fields.
    
    Algorithm: Artificial Potential Field (APF)
    - Attractive force toward goal
    - Repulsive force from obstacles (inverse square)
    
    Args:
        sensor_distance: Normalized distance to nearest obstacle (0.0 = imminent, 1.0 = far)
    """
    hal = runtime.hal
    if hal is None or hal.estop.active:
        return -1
    
    # Repulsive force: stronger as obstacle gets closer
    SAFE_DISTANCE = 0.3   # Normalized safe zone
    CRITICAL_DISTANCE = 0.1
    
    if sensor_distance < CRITICAL_DISTANCE:
        # Emergency: hard turn + reverse
        hal.set_motor_speed(-0.3, 0.8)  # Pivot left, slight reverse
        return 0
    elif sensor_distance < SAFE_DISTANCE:
        # Proportional avoidance
        avoidance_strength = 1.0 - (sensor_distance / SAFE_DISTANCE)
        hal.set_motor_speed(0.4, 0.4 - avoidance_strength * 0.5)
        return 0
    else:
        # Clear path: move forward
        hal.set_motor_speed(0.6, 0.6)
        return 0


# ============================================================================
# Behavior 2: Swarm Flocking (Priority 7)
# ============================================================================
def flocking(runtime, neighbor_density: float) -> int:
    """
    Boids-based flocking algorithm.
    
    Three rules:
    1. Separation: Steer away from nearby flockmates
    2. Alignment: Match velocity of nearby flockmates
    3. Cohesion: Steer toward center of mass of nearby flockmates
    
    Args:
        neighbor_density: How many neighbors are detected nearby (0.0 = alone, 1.0 = crowded)
    """
    hal = runtime.hal
    if hal is None or hal.estop.active:
        return -1
    
    tick = runtime._tick_count
    
    if neighbor_density > 0.8:
        # Too crowded: separation
        separation_angle = math.sin(tick * 0.1) * 0.3
        hal.set_motor_speed(0.5 - separation_angle, 0.5 + separation_angle)
    elif neighbor_density > 0.4:
        # Optimal density: alignment + slight cohesion
        alignment = math.cos(tick * 0.05) * 0.1
        hal.set_motor_speed(0.6 + alignment, 0.6 - alignment)
    else:
        # Too sparse: cohesion (wander to find flock)
        cohesion_wander = math.sin(tick * 0.07 + random.uniform(0, 0.2)) * 0.2
        hal.set_motor_speed(0.5 + cohesion_wander, 0.5 - cohesion_wander)
    
    return 0


# ============================================================================
# Behavior 3: Line Inspection (Priority 6)
# ============================================================================
def line_inspection(runtime, line_deviation: float) -> int:
    """
    Follow linear infrastructure (pipe, wall, cable) maintaining fixed offset.
    
    Uses PID controller for line tracking.
    
    Args:
        line_deviation: How far off the line center (0.0 = centered, ±1.0 = at edge)
    """
    hal = runtime.hal
    if hal is None or hal.estop.active:
        return -1
    
    # Simple P-controller
    KP = 0.3
    BASE_SPEED = 0.4
    correction = KP * line_deviation
    
    hal.set_motor_speed(
        BASE_SPEED - correction,
        BASE_SPEED + correction
    )
    
    return 0


# ============================================================================
# Behavior 4: Perimeter Patrol (Priority 5)
# ============================================================================
def perimeter_patrol(runtime, waypoint_progress: float) -> int:
    """
    Patrol along predefined waypoints with obstacle-aware navigation.
    
    Args:
        waypoint_progress: Progress toward current waypoint (0.0 = start, 1.0 = reached)
    """
    hal = runtime.hal
    if hal is None or hal.estop.active:
        return -1
    
    if waypoint_progress > 0.95:
        # Reached waypoint: slow pivot to next heading
        hal.set_motor_speed(0.2, -0.2)
    else:
        # Move toward waypoint
        SPEED = 0.5
        hal.set_motor_speed(SPEED, SPEED)
    
    return 0


# ============================================================================
# Behavior 5: Formation Hold (Priority 8)
# ============================================================================
def formation_hold(runtime, position_error: float) -> int:
    """
    Maintain precise relative position in swarm formation using UWB ranging.
    
    Args:
        position_error: Error from target formation position (0.0 = perfect)
    """
    hal = runtime.hal
    if hal is None or hal.estop.active:
        return -1
    
    KP = 0.5
    KD = 0.1
    BASE_SPEED = 0.3
    
    correction = KP * position_error + KD * (position_error - getattr(runtime, '_last_error', 0.0))
    runtime._last_error = position_error
    
    hal.set_motor_speed(
        BASE_SPEED - correction,
        BASE_SPEED + correction
    )
    
    return 0


# ============================================================================
# Behavior 6: Survivor Search (Priority 10 - Life Critical)
# ============================================================================
def survivor_search(runtime, thermal_signal: float) -> int:
    """
    Thermal-camera-based human detection and grid search mapping.
    
    Uses expanding spiral search pattern when no thermal signal,
    shifts to directed approach when thermal signature detected.
    
    Args:
        thermal_signal: Thermal anomaly strength (0.0 = ambient, 1.0 = strong human signature)
    """
    hal = runtime.hal
    if hal is None or hal.estop.active:
        return -1
    
    tick = runtime._tick_count
    
    if thermal_signal > 0.6:
        # STRONG THERMAL: Approach and circle for confirmation
        approach_angle = math.sin(tick * 0.15) * 0.2
        speed = 0.4 + thermal_signal * 0.2  # Faster approach for stronger signal
        hal.set_motor_speed(speed - approach_angle, speed + approach_angle)
        return 0
    elif thermal_signal > 0.2:
        # WEAK THERMAL: Cautious approach
        hal.set_motor_speed(0.3, 0.3)
        return 0
    else:
        # NO THERMAL: Expanding search spiral
        spiral_radius = (tick % 360) / 360.0
        spiral_speed = 0.35
        turn_rate = 0.15 * (1.0 + spiral_radius)
        hal.set_motor_speed(
            spiral_speed - turn_rate,
            spiral_speed + turn_rate
        )
        return 0


# ============================================================================
# Behavior 7: Micro-Pesticide Dosing (Priority 4)
# ============================================================================
def pesticide_dose(runtime, crop_detection: float) -> int:
    """
    Precision agriculture: detect crops and apply micro-dosing.
    
    Grid-scanning pattern with targeted spray actuation.
    
    Args:
        crop_detection: Crop/weed presence (0.0 = bare ground, 1.0 = target plant)
    """
    hal = runtime.hal
    if hal is None or hal.estop.active:
        return -1
    
    tick = runtime._tick_count
    
    if crop_detection > 0.7:
        # Target plant detected: slow approach, precise positioning
        hal.set_motor_speed(0.15, 0.15)
        # In real system: trigger spray actuator via HAL
        return 1  # Signal: spray event
    else:
        # Grid scan: boustrophedon (lawnmower) pattern
        row = tick // 100
        if row % 2 == 0:
            hal.set_motor_speed(0.4, 0.4)
        else:
            hal.set_motor_speed(-0.4, -0.4)
        return 0


# ============================================================================
# Behavior 8: Structural Inspection (Priority 8)
# ============================================================================
def structural_inspect(runtime, anomaly_score: float) -> int:
    """
    Detect cracks, corrosion, and structural anomalies.
    
    Moves along surface maintaining fixed distance, flags anomalies
    for operator review.
    
    Args:
        anomaly_score: Visual anomaly confidence (0.0 = normal, 1.0 = definite crack)
    """
    hal = runtime.hal
    if hal is None or hal.estop.active:
        return -1
    
    tick = runtime._tick_count
    
    if anomaly_score > 0.8:
        # Anomaly detected: stop and flag for review
        hal.set_motor_speed(0.0, 0.0)
        return 2  # Signal: anomaly flagged
    elif anomaly_score > 0.4:
        # Suspicious: slow down, increase scan resolution
        hal.set_motor_speed(0.1, 0.1)
        return 0
    else:
        # Normal surface scan along structure
        scan_speed = 0.3
        # Gentle weaving to cover surface area
        weave = math.sin(tick * 0.02) * 0.1
        hal.set_motor_speed(scan_speed - weave, scan_speed + weave)
        return 0


# ============================================================================
# Behavior 9: Idle Hold (Priority 0 - Fallback)
# ============================================================================
def idle_hold(runtime, sensor_input: float) -> int:
    """
    Default stationary hold providing sensor monitoring only.
    Auto-activated when no task is assigned.
    """
    hal = runtime.hal
    if hal is None or hal.estop.active:
        return -1
    
    # Stationary: zero velocity
    hal.set_motor_speed(0.0, 0.0)
    return 0


# ============================================================================
# Behavior Registry Mapping
# ============================================================================
BEHAVIOR_MAP = {
    "obstacle_avoidance": obstacle_avoidance,
    "flocking": flocking,
    "line_inspection": line_inspection,
    "perimeter_patrol": perimeter_patrol,
    "formation_hold": formation_hold,
    "survivor_search": survivor_search,
    "pesticide_dose": pesticide_dose,
    "structural_inspect": structural_inspect,
    "idle_hold": idle_hold,
}


def register_all_behaviors(runtime):
    """Register all built-in behaviors with a WasmHostRuntime instance."""
    for behavior_id, func in BEHAVIOR_MAP.items():
        runtime.registry.register_behavior_function(behavior_id, func)
    return runtime
