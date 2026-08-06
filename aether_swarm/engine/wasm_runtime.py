"""
Wasm Micro-Agent Runtime Engine
===============================
Sandboxed Wasmtime-compatible execution host for AetherSwarm micro-behaviors.

Requirements:
- FR-1.1: Execute WASI-compliant WebAssembly binaries using Wasmtime
- FR-1.2: Crashing Wasm module returns trapped error without faulting motor control
- FR-1.3: Bytecode memory per module capped at 64 MB
- NFR: HAL-to-Wasm overhead < 1 ms

Behaviors include: obstacle_avoidance, flocking, line_inspection, perimeter_patrol,
formation_hold, survivor_search, pesticide_dose, structural_inspect.

Architecture:
    [Wasm Behavior .wasm] --> [Wasmtime Sandbox] --> [Host HAL API] --> [Motors]
"""

import time
import threading
import hashlib
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, Optional, Callable, Any, List
import logging

logger = logging.getLogger(__name__)


class BehaviorState(Enum):
    """Lifecycle states for a Wasm micro-behavior."""
    IDLE = "idle"
    LOADING = "loading"           # Parsing .wasm bytecode
    READY = "ready"               # Loaded, not yet executing
    RUNNING = "running"           # Actively executing tick loop
    PAUSED = "paused"             # Suspended mid-execution
    FAULTED = "faulted"           # Trapped/panicked, safely contained
    UNLOADING = "unloading"       # Being hot-swapped out


class FaultType(Enum):
    """Types of Wasm sandbox faults."""
    OUT_OF_BOUNDS_MEMORY = "oob_memory"
    STACK_OVERFLOW = "stack_overflow"
    DIVISION_BY_ZERO = "div_zero"
    INVALID_FUNCTION = "invalid_func"
    HOST_CALL_TIMEOUT = "host_timeout"
    MEMORY_LIMIT_EXCEEDED = "memory_limit"
    UNKNOWN_TRAP = "unknown_trap"


@dataclass
class FaultRecord:
    """Record of a trapped Wasm execution fault."""
    fault_type: FaultType
    timestamp: float
    behavior_id: str
    message: str
    wasm_offset: int = 0
    recovered: bool = False


@dataclass
class BehaviorDescriptor:
    """Metadata for a registered Wasm micro-behavior."""
    behavior_id: str
    name: str
    version: str
    description: str = ""
    wasm_hash: str = ""
    memory_limit_mb: int = 64
    priority: int = 0  # Higher = more critical (used by contract net)
    required_sensors: List[str] = field(default_factory=list)
    compatible_hardware: List[str] = field(default_factory=list)
    parameters: Dict[str, Any] = field(default_factory=dict)


class WasmSandbox:
    """
    Simulated Wasmtime sandbox that executes micro-behavior bytecode.
    
    In production, this wraps the actual Wasmtime runtime. In simulation mode,
    it executes Python behavior functions within the same guardrails:
    - Memory tracking with 64MB limit
    - Fault isolation
    - Deterministic tick interface
    """
    
    MAX_MEMORY_BYTES = 64 * 1024 * 1024  # 64 MB (FR-1.3)
    
    def __init__(self, behavior_id: str, max_memory_mb: int = 64):
        self.behavior_id = behavior_id
        self.max_memory = max_memory_mb * 1024 * 1024
        self._allocated_memory = 0
        self._tick_count = 0
        self._fault_count = 0
        self._fault_history: List[FaultRecord] = []
        self._simulated_memory: bytearray = bytearray()
        
    def allocate(self, size_bytes: int) -> int:
        """Simulate Wasm linear memory allocation."""
        if self._allocated_memory + size_bytes > self.max_memory:
            raise MemoryError(
                f"[SANDBOX {self.behavior_id}] Memory limit exceeded: "
                f"{self._allocated_memory + size_bytes} > {self.max_memory}"
            )
        offset = len(self._simulated_memory)
        self._simulated_memory.extend(b'\x00' * size_bytes)
        self._allocated_memory += size_bytes
        return offset
    
    def check_bounds(self, offset: int, size: int):
        """Bounds check for memory access (simulated)."""
        if offset < 0 or offset + size > len(self._simulated_memory):
            raise IndexError(
                f"[SANDBOX {self.behavior_id}] Out-of-bounds memory access: "
                f"offset={offset}, size={size}, max={len(self._simulated_memory)}"
            )
    
    def get_memory_usage(self) -> float:
        """Current memory usage in MB."""
        return self._allocated_memory / (1024 * 1024)
    
    def record_fault(self, fault_type: FaultType, message: str):
        """Record a trapped fault for reporting."""
        fault = FaultRecord(
            fault_type=fault_type,
            timestamp=time.time(),
            behavior_id=self.behavior_id,
            message=message,
            recovered=True
        )
        self._fault_count += 1
        self._fault_history.append(fault)
        logger.warning(f"[SANDBOX {self.behavior_id}] Fault trapped: {fault_type.value} - {message}")
        return fault


class BehaviorRegistry:
    """Central registry of all available Wasm behaviors."""
    
    def __init__(self):
        self._behaviors: Dict[str, BehaviorDescriptor] = {}
        self._behavior_functions: Dict[str, Callable] = {}
        self._register_builtins()
    
    def _register_builtins(self):
        """Register built-in simulated behaviors."""
        
        builtins = [
            BehaviorDescriptor(
                behavior_id="obstacle_avoidance",
                name="Obstacle Avoidance",
                version="1.0.0",
                description="LiDAR-based reactive obstacle avoidance with potential fields",
                priority=9,  # Safety-critical
                required_sensors=["lidar_os0_32", "imu_9axis"],
                compatible_hardware=["jetson_orin_nano", "jetson_orin_nx"]
            ),
            BehaviorDescriptor(
                behavior_id="flocking",
                name="Swarm Flocking",
                version="1.0.0",
                description="Boids-based flocking algorithm for formation flight/drive",
                priority=7,
                required_sensors=["uwb_transceiver", "imu_9axis"],
                compatible_hardware=["jetson_orin_nano", "esp32_s3"]
            ),
            BehaviorDescriptor(
                behavior_id="line_inspection",
                name="Line Inspection",
                version="1.0.0",
                description="Infrastructure inspection along linear paths (pipes, walls)",
                priority=6,
                required_sensors=["depth_d435i", "imu_9axis"],
                compatible_hardware=["jetson_orin_nano", "jetson_orin_nx"]
            ),
            BehaviorDescriptor(
                behavior_id="perimeter_patrol",
                name="Perimeter Patrol",
                version="1.0.0",
                description="Autonomous perimeter sweeps with waypoint navigation",
                priority=5,
                required_sensors=["lidar_os0_32", "gps_rtk"],
                compatible_hardware=["jetson_orin_nano", "jetson_orin_nx"]
            ),
            BehaviorDescriptor(
                behavior_id="formation_hold",
                name="Formation Hold",
                version="1.0.0",
                description="Maintain relative position in swarm formation",
                priority=8,
                required_sensors=["uwb_transceiver", "imu_9axis"],
                compatible_hardware=["jetson_orin_nano", "esp32_s3", "rpi_zero_2w"]
            ),
            BehaviorDescriptor(
                behavior_id="survivor_search",
                name="Survivor Search",
                version="1.0.0",
                description="Thermal-based human detection and mapping in disaster zones",
                priority=10,  # Life-critical
                required_sensors=["thermal_camera", "lidar_os0_32"],
                compatible_hardware=["jetson_orin_nano", "jetson_orin_nx"]
            ),
            BehaviorDescriptor(
                behavior_id="pesticide_dose",
                name="Micro-Pesticide Dosing",
                version="1.0.0",
                description="Precision agriculture spraying with crop detection",
                priority=4,
                required_sensors=["depth_d435i"],
                compatible_hardware=["jetson_orin_nano", "esp32_s3"]
            ),
            BehaviorDescriptor(
                behavior_id="structural_inspect",
                name="Structural Integrity Inspection",
                version="1.0.0",
                description="Detect cracks, corrosion, and anomalies in infrastructure",
                priority=8,
                required_sensors=["depth_d435i", "lidar_os0_32"],
                compatible_hardware=["jetson_orin_nano", "jetson_orin_nx"]
            ),
            BehaviorDescriptor(
                behavior_id="idle_hold",
                name="Idle Hold",
                version="1.0.0",
                description="Stationary hold with sensor monitoring (default behavior)",
                priority=0,
                required_sensors=[],
                compatible_hardware=["jetson_orin_nano", "esp32_s3", "rpi_zero_2w"]
            ),
        ]
        
        for b in builtins:
            self._behaviors[b.behavior_id] = b
    
    def register_behavior_function(self, behavior_id: str, func: Callable):
        """Register a Python function as a behavior implementation."""
        if behavior_id not in self._behaviors:
            raise ValueError(f"Unknown behavior ID: {behavior_id}")
        self._behavior_functions[behavior_id] = func
    
    def get_behavior(self, behavior_id: str) -> Optional[BehaviorDescriptor]:
        """Get behavior descriptor by ID."""
        return self._behaviors.get(behavior_id)
    
    def get_behavior_function(self, behavior_id: str) -> Optional[Callable]:
        """Get behavior implementation function."""
        return self._behavior_functions.get(behavior_id)
    
    def list_behaviors(self) -> List[BehaviorDescriptor]:
        """List all registered behaviors."""
        return list(self._behaviors.values())
    
    def get_behaviors_for_hardware(self, hardware_type: str) -> List[BehaviorDescriptor]:
        """Get behaviors compatible with given hardware."""
        return [
            b for b in self._behaviors.values()
            if hardware_type in b.compatible_hardware
        ]


class WasmHostRuntime:
    """
    Main AetherSwarm Wasm host runtime engine.
    
    Manages the lifecycle of sandboxed micro-behaviors, handles hot-swapping,
    and interfaces with the Hardware Abstraction Layer.
    
    Target: < 100ms behavior hot-swap time (FR)
           < 1ms HAL-to-Wasm execution loop overhead (NFR)
    """
    
    def __init__(self, node_id: str, hal=None):
        self.node_id = node_id
        self.hal = hal  # HardwareAbstractionLayer reference
        self.registry = BehaviorRegistry()
        self._active_behavior: Optional[str] = None
        self._active_sandbox: Optional[WasmSandbox] = None
        self._state: BehaviorState = BehaviorState.IDLE
        self._simd_enabled = True
        self._cranelift_mode = True
        self._tick_count = 0
        self._total_faults = 0
        self._hot_swaps = 0
        self._last_swap_time_ms = 0.0
        self._running = False
        self._tick_thread: Optional[threading.Thread] = None
        self._tick_interval_s = 0.01  # 100Hz default tick rate
        
        logger.info(f"[ENGINE {node_id}] Wasm host runtime initialized (SIMD={self._simd_enabled})")
    
    def load_behavior(self, behavior_id: str) -> bool:
        """
        Load and validate a Wasm micro-behavior.
        
        In production: loads .wasm bytecode via Wasmtime.
        In simulation: looks up registered Python behavior function.
        """
        behavior = self.registry.get_behavior(behavior_id)
        if behavior is None:
            logger.error(f"[ENGINE {self.node_id}] Unknown behavior: {behavior_id}")
            self._state = BehaviorState.FAULTED
            return False
        
        self._state = BehaviorState.LOADING
        logger.info(f"[ENGINE {self.node_id}] Loading behavior: {behavior.name} v{behavior.version}")
        
        # Simulate bytecode loading and validation
        time.sleep(0.001)  # Simulate Wasm parsing time (should be < 100ms)
        
        # Check hardware compatibility
        if self.hal and self.hal.node_type not in behavior.compatible_hardware:
            logger.warning(
                f"[ENGINE {self.node_id}] Behavior '{behavior_id}' may not be "
                f"compatible with hardware '{self.hal.node_type}'"
            )
        
        self._active_sandbox = WasmSandbox(behavior_id, behavior.memory_limit_mb)
        self._state = BehaviorState.READY
        logger.info(f"[ENGINE {self.node_id}] Behavior loaded and ready: {behavior_id}")
        return True
    
    def start_behavior(self, behavior_id: str) -> bool:
        """Load and immediately start executing a behavior."""
        if not self.load_behavior(behavior_id):
            return False
        self._state = BehaviorState.RUNNING
        self._active_behavior = behavior_id
        logger.info(f"[ENGINE {self.node_id}] Behavior '{behavior_id}' now RUNNING")
        return True
    
    def hot_swap(self, new_behavior_id: str) -> bool:
        """
        Hot-swap to a new behavior WITHOUT halting motor control or rebooting.
        
        Target: < 100ms swap time
        Process:
        1. Pause current behavior tick loop
        2. Preserve motor state continuity
        3. Unload old sandbox
        4. Load and validate new behavior
        5. Resume tick loop with new behavior
        
        FR: A crashing behavior on swap must not fault motor control loops.
        """
        swap_start = time.time()
        old_behavior = self._active_behavior
        
        logger.info(f"[ENGINE {self.node_id}] Hot-swapping: '{old_behavior}' -> '{new_behavior_id}'")
        
        # 1. Pause current behavior
        self._state = BehaviorState.PAUSED
        
        # 2. Preserve motor state (continuity guarantee)
        motor_snapshot = None
        if self.hal:
            motor_snapshot = {
                'left': self.hal.state.left_motor_pwm,
                'right': self.hal.state.right_motor_pwm
            }
        
        # 3. Unload old sandbox
        if self._active_sandbox:
            logger.debug(f"[ENGINE {self.node_id}] Unloading sandbox "
                        f"(memory: {self._active_sandbox.get_memory_usage():.1f}MB)")
            self._active_sandbox = None
        
        # 4. Load new behavior (must succeed to continue)
        self._state = BehaviorState.LOADING
        if not self.load_behavior(new_behavior_id):
            # FAIL SAFE: If swap fails, return to idle, not faulted
            self._state = BehaviorState.IDLE
            self._active_behavior = None
            logger.error(f"[ENGINE {self.node_id}] Hot-swap FAILED! Node idle with motors safe.")
            return False
        
        # 5. Set running state
        self._state = BehaviorState.RUNNING
        self._active_behavior = new_behavior_id
        
        elapsed_ms = (time.time() - swap_start) * 1000
        self._last_swap_time_ms = elapsed_ms
        self._hot_swaps += 1
        
        if elapsed_ms > 100:
            logger.warning(
                f"[ENGINE {self.node_id}] Hot-swap took {elapsed_ms:.1f}ms "
                f"(exceeds 100ms target)"
            )
        else:
            logger.info(f"[ENGINE {self.node_id}] Hot-swap complete: {elapsed_ms:.1f}ms ✓")
        
        return True
    
    def tick(self, sensor_input: float = 0.0) -> int:
        """
        Execute one tick of the active behavior.
        
        Args:
            sensor_input: Normalized sensor reading (0.0 to 1.0)
            
        Returns:
            0 = success, -1 = fault trapped, -2 = no behavior loaded
        """
        self._tick_count += 1
        
        if self._state != BehaviorState.RUNNING or self._active_behavior is None:
            return -2
        
        if self.hal:
            self.hal.host_heartbeat()
        
        try:
            # Execute behavior tick
            behavior_func = self.registry.get_behavior_function(self._active_behavior)
            if behavior_func:
                result = behavior_func(self, sensor_input)
                return result if result is not None else 0
            
            # Default: no-op tick (simulating Wasm execution)
            if self._active_sandbox:
                self._active_sandbox._tick_count += 1
            
            return 0
            
        except MemoryError as e:
            # FR-1.2: Trapped memory fault - motor control continues unaffected
            self._active_sandbox.record_fault(FaultType.MEMORY_LIMIT_EXCEEDED, str(e))
            self._total_faults += 1
            logger.error(f"[ENGINE {self.node_id}] Memory fault trapped: {e}")
            return -1
            
        except IndexError as e:
            self._active_sandbox.record_fault(FaultType.OUT_OF_BOUNDS_MEMORY, str(e))
            self._total_faults += 1
            logger.error(f"[ENGINE {self.node_id}] OOB memory fault trapped: {e}")
            return -1
            
        except Exception as e:
            fault = FaultRecord(
                fault_type=FaultType.UNKNOWN_TRAP,
                timestamp=time.time(),
                behavior_id=self._active_behavior,
                message=str(e),
                recovered=True
            )
            self._total_faults += 1
            logger.error(f"[ENGINE {self.node_id}] Unknown fault trapped: {e}")
            return -1
    
    def tick_loop(self, tick_func: Optional[Callable] = None, hz: int = 100):
        """Run a continuous tick loop at specified frequency."""
        self._running = True
        interval = 1.0 / hz
        
        logger.info(f"[ENGINE {self.node_id}] Starting tick loop at {hz}Hz")
        
        while self._running:
            loop_start = time.time()
            
            if tick_func:
                tick_func(self)
            else:
                self.tick()
            
            elapsed = time.time() - loop_start
            sleep_time = max(0, interval - elapsed)
            if sleep_time > 0:
                time.sleep(sleep_time)
    
    def stop_tick_loop(self):
        """Gracefully stop the tick loop."""
        self._running = False
        self._state = BehaviorState.IDLE
        logger.info(f"[ENGINE {self.node_id}] Tick loop stopped")
    
    def get_status(self) -> dict:
        """Get runtime engine status."""
        return {
            "node_id": self.node_id,
            "active_behavior": self._active_behavior,
            "state": self._state.value,
            "tick_count": self._tick_count,
            "total_faults": self._total_faults,
            "hot_swaps": self._hot_swaps,
            "last_swap_time_ms": self._last_swap_time_ms,
            "memory_usage_mb": self._active_sandbox.get_memory_usage() if self._active_sandbox else 0,
            "simd_enabled": self._simd_enabled,
        }
