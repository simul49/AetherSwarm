"""
Hardware Abstraction Layer (HAL)
================================
Abstracts heterogeneous robot hardware (Jetson Orin, ESP32-S3, RPi Zero 2W)
with unified motor control, sensor interfaces, and emergency stop system.

Target Metrics: < 1ms HAL-to-Wasm execution loop overhead
              99.999% uptime on safety-critical sensor threads
"""

import time
import threading
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional, Callable, Dict, Any
import logging

logger = logging.getLogger(__name__)


class MotorType(Enum):
    """Supported motor/actuator types."""
    BRUSHLESS_DC = "brushless_dc"
    SERVO = "servo"
    STEPPER = "stepper"
    PWM_DC = "pwm_dc"


class SensorType(Enum):
    """Supported sensor types."""
    LIDAR_OS0 = "lidar_os0_32"
    DEPTH_CAMERA_D435i = "depth_d435i"
    IMU_9AXIS = "imu_9axis"
    UWB = "uwb_transceiver"
    THERMAL = "thermal_camera"
    GPS = "gps_rtk"


@dataclass
class MotorState:
    """Real-time state of a single motor actuator."""
    motor_id: str
    motor_type: MotorType
    target_pwm: float = 0.0          # -1.0 to 1.0
    current_pwm: float = 0.0
    current_rpm: float = 0.0
    temperature_c: float = 25.0
    fault_code: int = 0              # 0 = OK, > 0 = fault


@dataclass
class SensorReading:
    """Unified sensor reading container."""
    sensor_id: str
    sensor_type: SensorType
    timestamp_us: int = 0
    data: Dict[str, Any] = field(default_factory=dict)


@dataclass
class IMUData:
    """9-Axis IMU reading."""
    accel_x: float = 0.0
    accel_y: float = 0.0
    accel_z: float = 9.81
    gyro_x: float = 0.0
    gyro_y: float = 0.0
    gyro_z: float = 0.0
    mag_x: float = 0.0
    mag_y: float = 0.0
    mag_z: float = 0.0
    temperature_c: float = 25.0


@dataclass
class LidarPoint:
    """Single LiDAR return point."""
    x: float
    y: float
    z: float
    intensity: float = 0.0
    ring: int = 0
    timestamp_us: int = 0


@dataclass
class HardwareState:
    """Complete hardware snapshot for a node."""
    left_motor_pwm: float = 0.0
    right_motor_pwm: float = 0.0
    emergency_stop: bool = False
    battery_voltage: float = 12.0
    cpu_temp_c: float = 40.0
    memory_used_mb: int = 0
    uptime_s: int = 0
    motors: Dict[str, MotorState] = field(default_factory=dict)
    imu: IMUData = field(default_factory=IMUData)
    last_lidar_points: list = field(default_factory=list)


class EmergencyStop:
    """
    Safety-critical E-Stop system with watchdog timer.
    Automatically engages if host heartbeat is lost for > 500ms.
    
    FR: All motor control calls MUST check emergency_stop before actuation.
    """
    
    WATCHDOG_TIMEOUT_MS = 500
    
    def __init__(self):
        self._active = False
        self._last_host_heartbeat = time.monotonic()
        self._watchdog_thread: Optional[threading.Thread] = None
        self._running = False
        self._on_engage: Optional[Callable[[], None]] = None
        self._on_disengage: Optional[Callable[[], None]] = None
        
    @property
    def active(self) -> bool:
        """Check if E-Stop is currently engaged."""
        return self._active
    
    def host_heartbeat(self):
        """Called by host runtime to signal it is alive."""
        self._last_host_heartbeat = time.monotonic()
        
    def engage(self):
        """Manually engage emergency stop (all motors off)."""
        if not self._active:
            self._active = True
            logger.critical("[SAFETY] EMERGENCY STOP ENGAGED - All motors disabled")
            if self._on_engage:
                self._on_engage()
    
    def disengage(self):
        """Disengage emergency stop (requires explicit command)."""
        if self._active:
            self._active = False
            logger.warning("[SAFETY] Emergency stop disengaged - Motors re-enabled")
            if self._on_disengage:
                self._on_disengage()
    
    def _watchdog_loop(self):
        """Background thread that monitors host heartbeat."""
        while self._running:
            elapsed_ms = (time.monotonic() - self._last_host_heartbeat) * 1000
            if elapsed_ms > self.WATCHDOG_TIMEOUT_MS and not self._active:
                logger.error(f"[SAFETY] Watchdog timeout ({elapsed_ms:.0f}ms) - Auto E-Stop")
                self.engage()
            time.sleep(0.01)  # 10ms check interval = 100Hz safety loop
    
    def start_watchdog(self):
        """Start the safety watchdog thread."""
        if self._watchdog_thread is not None:
            return
        self._running = True
        self._watchdog_thread = threading.Thread(
            target=self._watchdog_loop, daemon=True, name="e-stop-watchdog"
        )
        self._watchdog_thread.start()
        logger.info("[SAFETY] E-Stop watchdog started (500ms timeout)")
    
    def stop_watchdog(self):
        """Stop the safety watchdog thread."""
        self._running = False
        if self._watchdog_thread:
            self._watchdog_thread.join(timeout=1.0)


class HardwareAbstractionLayer:
    """
    Unified HAL for all AetherSwarm compute nodes.
    
    Target Nodes:
    - Primary: NVIDIA Jetson Orin Nano/NX (ARM64, 8-16GB, CUDA)
    - Micro: ESP32-S3 / Raspberry Pi Zero 2W
    
    Sensors:
    - Intel RealSense D435i Depth Cameras
    - Ouster OS0-32 LiDAR
    - 9-Axis IMU
    - UWB transceivers for indoor positioning
    """
    
    def __init__(self, node_id: str, node_type: str = "jetson_orin_nano"):
        self.node_id = node_id
        self.node_type = node_type
        self.state = HardwareState()
        self.estop = EmergencyStop()
        self._motor_callbacks: Dict[str, Callable] = {}
        self._sensor_callbacks: Dict[SensorType, Callable] = {}
        self._start_time = time.monotonic()
        self._simulation_mode = True  # True when running in sim
        
        # Pre-register default motors
        self.state.motors["left_drive"] = MotorState(
            motor_id="left_drive", motor_type=MotorType.BRUSHLESS_DC
        )
        self.state.motors["right_drive"] = MotorState(
            motor_id="right_drive", motor_type=MotorType.BRUSHLESS_DC
        )
        
        # Safety callback: when E-Stop engages, zero all motors
        self.estop._on_engage = self._on_estop
        self.estop.start_watchdog()
        
        logger.info(f"[HAL] Initialized node '{node_id}' as '{node_type}'")
    
    def _on_estop(self):
        """Zero all motor outputs when E-Stop engages."""
        for motor in self.state.motors.values():
            motor.target_pwm = 0.0
            motor.current_pwm = 0.0
        self.state.left_motor_pwm = 0.0
        self.state.right_motor_pwm = 0.0
    
    def host_heartbeat(self):
        """Called by Wasm engine each tick to satisfy watchdog."""
        self.estop.host_heartbeat()
        self.state.uptime_s = int(time.monotonic() - self._start_time)
    
    def set_motor_speed(self, left: float, right: float) -> int:
        """
        Set differential drive motor speeds.
        
        Args:
            left: Left motor PWM (-1.0 to 1.0)
            right: Right motor PWM (-1.0 to 1.0)
            
        Returns:
            0 on success, -1 if E-Stop active, -2 if faulted
        """
        if self.estop.active:
            logger.warning(f"[HAL {self.node_id}] E-Stop Active. Motion Rejected.")
            return -1
        
        self.state.left_motor_pwm = max(-1.0, min(1.0, left))
        self.state.right_motor_pwm = max(-1.0, min(1.0, right))
        
        self.state.motors["left_drive"].target_pwm = self.state.left_motor_pwm
        self.state.motors["left_drive"].current_pwm = self.state.left_motor_pwm
        self.state.motors["right_drive"].target_pwm = self.state.right_motor_pwm
        self.state.motors["right_drive"].current_pwm = self.state.right_motor_pwm
        
        logger.debug(
            f"[HAL {self.node_id}] Motor: L={self.state.left_motor_pwm:.2f} "
            f"R={self.state.right_motor_pwm:.2f}"
        )
        return 0
    
    def set_motor_by_id(self, motor_id: str, pwm: float) -> int:
        """Set a specific motor by ID."""
        if self.estop.active:
            return -1
        motor = self.state.motors.get(motor_id)
        if motor is None:
            logger.error(f"[HAL] Unknown motor: {motor_id}")
            return -3
        motor.target_pwm = max(-1.0, min(1.0, pwm))
        motor.current_pwm = motor.target_pwm
        return 0
    
    def read_imu(self) -> IMUData:
        """Read current IMU data (simulated or real)."""
        return self.state.imu
    
    def get_lidar_scan(self) -> list:
        """Get latest LiDAR point cloud."""
        return self.state.last_lidar_points
    
    def get_snapshot(self) -> HardwareState:
        """Get complete hardware state snapshot."""
        return self.state
    
    def update_simulated_state(self, **kwargs):
        """Update hardware state for simulation mode."""
        if not self._simulation_mode:
            return
        for key, value in kwargs.items():
            if hasattr(self.state, key):
                setattr(self.state, key, value)
    
    def register_motor_callback(self, motor_id: str, callback: Callable):
        """Register callback for hardware motor actuation."""
        self._motor_callbacks[motor_id] = callback
    
    def shutdown(self):
        """Graceful shutdown - engage E-Stop and stop watchdog."""
        self.estop.engage()
        self.estop.stop_watchdog()
        logger.info(f"[HAL {self.node_id}] Shutdown complete")
