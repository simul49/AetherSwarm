"""
AetherSwarm Node - Complete Autonomous Agent
============================================
Single swarm node integrating all subsystems:
- Hardware Abstraction Layer (motors, sensors, E-Stop)
- Wasm Runtime Engine (behavior sandboxing)
- P2P Mesh Network (Zenoh-based)
- Spatial Vector Memory (Qdrant)
- Contract Net Protocol (task bidding)

Each SwarmNode is a fully autonomous agent capable of:
1. Independent operation with no central coordinator
2. Peer-to-peer discovery and mesh formation
3. Hot-swapping behaviors without rebooting
4. Bidding on and executing swarm tasks
5. Sharing spatial memory across the mesh
"""

import time
import threading
import random
import math
from typing import Dict, Optional, List, Any
from dataclasses import dataclass
import logging

from .hardware.hal import HardwareAbstractionLayer
from .engine.wasm_runtime import WasmHostRuntime, BehaviorState
from .engine.behaviors import register_all_behaviors
from .mesh.p2p_mesh import P2PMeshNode, TelemetryPayload, MeshNodeState
from .spatial.vector_memory import SpatialVectorMemory
from .swarm.contract_net import (
    ContractNetProtocol, Task, TaskState, TaskPriority,
    Bid, NodeRole, NodeCapability
)

logger = logging.getLogger(__name__)


@dataclass
class NodeConfig:
    """Configuration for a swarm node."""
    node_id: str
    node_type: str = "jetson_orin_nano"
    role: NodeRole = NodeRole.GROUND_CRAWLER
    start_position: Dict[str, float] = None
    initial_behavior: str = "idle_hold"
    tick_rate_hz: int = 100
    simulation_mode: bool = True
    mesh_port: int = 7447
    
    def __post_init__(self):
        if self.start_position is None:
            self.start_position = {"x": 0.0, "y": 0.0, "z": 0.0}


class SwarmNode:
    """
    Complete AetherSwarm autonomous agent.
    
    Architecture:
    ┌─────────────────────────────────┐
    │         SwarmNode                │
    │  ┌───────────────────────────┐   │
    │  │  ContractNetProtocol      │   │  Task bidding & allocation
    │  ├───────────────────────────┤   │
    │  │  WasmHostRuntime          │   │  Sandboxed behavior execution
    │  ├───────────────────────────┤   │
    │  │  P2PMeshNode              │   │  Peer-to-peer communication
    │  ├───────────────────────────┤   │
    │  │  SpatialVectorMemory      │   │  Shared 3D spatial memory
    │  ├───────────────────────────┤   │
    │  │  HardwareAbstractionLayer │   │  Motor/sensor interface
    │  └───────────────────────────┘   │
    └─────────────────────────────────┘
    """
    
    def __init__(self, config: NodeConfig):
        self.config = config
        self.node_id = config.node_id
        
        # --- Runtime State (must be set before subsystems that reference it) ---
        self.position = dict(config.start_position)
        self.velocity = {"x": 0.0, "y": 0.0, "z": 0.0}
        self.heading = 0.0  # radians
        self.energy = 100.0  # percentage
        self.is_running = False
        self._tick_thread: Optional[threading.Thread] = None
        self._sensor_sim_step = 0
        
        # --- Core Subsystems ---
        
        # 1. Hardware Abstraction Layer (safety-critical: always first)
        self.hal = HardwareAbstractionLayer(
            node_id=config.node_id,
            node_type=config.node_type
        )
        
        # 2. P2P Mesh Network
        self.mesh = P2PMeshNode(
            node_id=config.node_id,
            port=config.mesh_port,
            simulation_mode=config.simulation_mode
        )
        
        # 3. Spatial Vector Memory
        self.spatial = SpatialVectorMemory(
            node_id=config.node_id,
            use_qdrant=False  # In-memory for simulation
        )
        
        # 4. Wasm Host Runtime
        self.engine = WasmHostRuntime(
            node_id=config.node_id,
            hal=self.hal
        )
        register_all_behaviors(self.engine)
        
        # 5. Contract Net Protocol (task negotiation)
        self.cnet = ContractNetProtocol(
            node_id=config.node_id,
            mesh_node=self.mesh,
            hal=self.hal
        )
        
        # Register this node's capabilities
        self._register_capability()
        
        # Mesh subscription callbacks
        self._setup_mesh_listeners()
        
        # Sim state
        self._last_error = 0.0  # For behavior PID
        
        logger.info(f"[NODE {config.node_id}] SwarmNode initialized "
                    f"({config.role.value} @ {config.start_position})")
    
    def _register_capability(self):
        """Register this node's capabilities in the contract net."""
        capability = NodeCapability(
            node_id=self.node_id,
            role=self.config.role,
            max_payload_kg={
                NodeRole.AERIAL_SCOUT: 2.0,
                NodeRole.GROUND_CRAWLER: 10.0,
                NodeRole.CARGO_BOT: 50.0,
                NodeRole.QUADRUPED: 15.0,
                NodeRole.SENSOR_RELAY: 0.5,
            }.get(self.config.role, 5.0),
            max_speed_ms={
                NodeRole.AERIAL_SCOUT: 15.0,
                NodeRole.GROUND_CRAWLER: 3.0,
                NodeRole.CARGO_BOT: 1.5,
                NodeRole.QUADRUPED: 2.5,
                NodeRole.SENSOR_RELAY: 0.0,
            }.get(self.config.role, 2.0),
            max_range_km={
                NodeRole.AERIAL_SCOUT: 5.0,
                NodeRole.GROUND_CRAWLER: 2.0,
                NodeRole.CARGO_BOT: 1.0,
                NodeRole.QUADRUPED: 3.0,
                NodeRole.SENSOR_RELAY: 0.0,
            }.get(self.config.role, 2.0),
            sensor_suite={
                NodeRole.AERIAL_SCOUT: ["lidar_os0_32", "depth_d435i", "thermal_camera", "imu_9axis", "gps_rtk"],
                NodeRole.GROUND_CRAWLER: ["lidar_os0_32", "depth_d435i", "imu_9axis", "uwb_transceiver"],
                NodeRole.CARGO_BOT: ["imu_9axis", "uwb_transceiver"],
                NodeRole.QUADRUPED: ["depth_d435i", "lidar_os0_32", "imu_9axis", "uwb_transceiver"],
                NodeRole.SENSOR_RELAY: ["uwb_transceiver", "imu_9axis"],
            }.get(self.config.role, ["imu_9axis"]),
            energy_pct=100.0,
            position=self.position.copy(),
        )
        self.cnet.register_self(capability)
    
    def _setup_mesh_listeners(self):
        """Subscribe to relevant mesh topics."""
        
        def on_heartbeat(data):
            if data.get("type") == "heartbeat":
                self.mesh.discover_neighbor(
                    data["node_id"],
                    rtt_ms=0.0,
                    signal=1.0,
                )
        
        def on_task_message(data):
            self.cnet.handle_mesh_message(data)
        
        def on_telemetry(data):
            # Ingest peer telemetry into spatial memory
            if "spatial_coordinates" in data:
                self.spatial.ingest_telemetry(data)
        
        def on_alert(data):
            severity = data.get("severity", 5)
            logger.warning(
                f"[NODE {self.node_id}] ALERT [{data.get('type')}] "
                f"from {data.get('source')}: {data.get('message')} "
                f"(severity: {severity})"
            )
            # Handle critical alerts
            if severity >= 8 and self.hal:
                pass  # Could trigger behaviors like evasive maneuvers
        
        self.mesh.subscribe("aether/swarm/broadcast/heartbeat", on_heartbeat)
        self.mesh.subscribe("aether/swarm/broadcast/task", on_task_message)
        self.mesh.subscribe("aether/swarm/+/task_assignment", on_task_message)
        self.mesh.subscribe("aether/swarm/+/task_heartbeat", on_task_message)
        self.mesh.subscribe("aether/swarm/broadcast/task_reallocate", on_task_message)
        self.mesh.subscribe("aether/swarm/broadcast/task_complete", on_task_message)
        self.mesh.subscribe("aether/swarm/+/telemetry", on_telemetry)
        self.mesh.subscribe("aether/swarm/broadcast/alert", on_alert)
    
    # ========================================================================
    # Lifecycle
    # ========================================================================
    
    def start(self):
        """Start the node and all subsystems."""
        if self.is_running:
            return
        
        self.is_running = True
        
        # Start mesh
        self.mesh.start()
        
        # Load initial behavior
        self.engine.start_behavior(self.config.initial_behavior)
        
        # Start main tick loop
        self._tick_thread = threading.Thread(
            target=self._tick_loop,
            daemon=True,
            name=f"node-{self.node_id}"
        )
        self._tick_thread.start()
        
        logger.info(f"[NODE {self.node_id}] SwarmNode started")
    
    def stop(self):
        """Gracefully stop the node."""
        self.is_running = False
        
        if self.engine:
            self.engine.stop_tick_loop()
        if self.mesh:
            self.mesh.stop()
        if self.hal:
            self.hal.shutdown()
        if self.cnet:
            self.cnet.stop()
        
        logger.info(f"[NODE {self.node_id}] SwarmNode stopped")
    
    # ========================================================================
    # Main Tick Loop (100Hz)
    # ========================================================================
    
    def _tick_loop(self):
        """Main autonomous agent loop."""
        interval = 1.0 / self.config.tick_rate_hz
        telemetry_interval = 10  # Publish telemetry every N ticks
        tick_in_telemetry = 0
        
        while self.is_running:
            loop_start = time.time()
            
            try:
                # 1. Update sensors (simulated)
                sensor_data = self._simulate_sensors()
                
                # 2. Execute behavior tick through Wasm engine
                result = self.engine.tick(sensor_data.get("primary", 0.0))
                
                # 3. Update position based on motor output
                self._update_physics()
                
                # 4. Update energy (simulated drain)
                self._update_energy()
                
                # 5. Publish telemetry periodically
                tick_in_telemetry += 1
                if tick_in_telemetry >= telemetry_interval:
                    self._publish_telemetry()
                    tick_in_telemetry = 0
                
                # 6. Ingest spatial memory from position
                self._update_spatial_memory()
                
                # 7. Send execution heartbeat if we have a task
                for task_id in list(self.cnet._assigned_tasks.keys()):
                    self.cnet.send_execution_heartbeat(task_id)
                
                # 8. Status publish (every 50 ticks)
                if self._sensor_sim_step % 50 == 0:
                    self.mesh.publish_status(self.get_status())
                
            except Exception as e:
                logger.error(f"[NODE {self.node_id}] Tick error: {e}", exc_info=True)
            
            self._sensor_sim_step += 1
            
            # Maintain tick rate
            elapsed = time.time() - loop_start
            sleep_time = max(0, interval - elapsed)
            if sleep_time > 0:
                time.sleep(sleep_time)
    
    # ========================================================================
    # Physics Simulation
    # ========================================================================
    
    def _update_physics(self):
        """Update position based on motor PWM outputs."""
        dt = 1.0 / self.config.tick_rate_hz
        
        left_pwm = self.hal.state.left_motor_pwm
        right_pwm = self.hal.state.right_motor_pwm
        
        # Differential drive physics
        speed = (left_pwm + right_pwm) / 2.0 * self.cnet._own_capability.max_speed_ms
        angular = (right_pwm - left_pwm) * 2.0  # rad/s
        
        self.heading += angular * dt
        self.heading %= (2 * math.pi)
        
        self.velocity["x"] = speed * math.cos(self.heading)
        self.velocity["y"] = speed * math.sin(self.heading)
        
        self.position["x"] += self.velocity["x"] * dt
        self.position["y"] += self.velocity["y"] * dt
        self.position["z"] += self.velocity.get("z", 0) * dt  # Aerial nodes
        
        # Update HAL and capability
        self.hal.update_simulated_state(
            imu=self.hal.state.imu
        )
        
        # Update capability position for contract net bidding
        if self.cnet._own_capability:
            self.cnet._own_capability.position = self.position.copy()
            self.cnet._own_capability.energy_pct = self.energy
    
    def _update_energy(self):
        """Simulate energy consumption."""
        # Base drain
        base_drain = 0.0001  # % per tick at 100Hz = ~1% per second
        
        # Motor drain proportional to PWM magnitude
        motor_drain = (
            abs(self.hal.state.left_motor_pwm) +
            abs(self.hal.state.right_motor_pwm)
        ) * 0.0003
        
        self.energy = max(0.0, self.energy - (base_drain + motor_drain))
        
        if self.energy < 10.0 and self.energy > 0:
            logger.warning(f"[NODE {self.node_id}] Low energy: {self.energy:.1f}%")
    
    def _simulate_sensors(self) -> Dict[str, float]:
        """Simulate sensor readings for behavior input."""
        tick = self._sensor_sim_step
        
        # Simulate LiDAR distance reading (deterministic obstacle pattern)
        obstacle_dist = abs(math.sin(tick * 0.01 + hash(self.node_id) % 100 * 0.1))
        # Add some noise
        obstacle_dist += random.uniform(-0.05, 0.05)
        obstacle_dist = max(0.05, min(1.0, obstacle_dist))
        
        # Simulate thermal (for survivor search)
        thermal = max(0.0, math.sin(tick * 0.005 + hash(self.node_id + "_thermal") % 50 * 0.2))
        
        return {
            "primary": round(obstacle_dist, 4),
            "thermal": round(thermal, 4),
            "crop": round(random.uniform(0.0, 0.5), 4),
            "anomaly": round(random.uniform(0.0, 0.15), 4),
            "neighbor_density": round(random.uniform(0.3, 0.7), 4),
        }
    
    # ========================================================================
    # Telemetry & Spatial Memory
    # ========================================================================
    
    def _publish_telemetry(self):
        """Publish standardized telemetry over the mesh."""
        telemetry = TelemetryPayload(
            node_id=self.node_id,
            timestamp_epoch_ms=int(time.time() * 1000),
            spatial_coordinates={
                "x": round(self.position["x"], 3),
                "y": round(self.position["y"], 3),
                "z": round(self.position["z"], 3),
                "frame_id": "map_local",
                "heading": round(self.heading, 3),
            },
            vector_embedding=self._compute_node_embedding(),
            detected_objects=self.spatial._in_memory._collections.get(
                self.spatial.DEFAULT_COLLECTION, []
            )[-1].detected_objects if self.spatial._in_memory._collections.get(
                self.spatial.DEFAULT_COLLECTION, []
            ) else [],
            mesh_p2p_hops=1,
            battery_voltage=11.1 + (self.energy / 100.0) * 1.5,
            behavior_state=self.engine._state.value,
            signal_quality=1.0,
        )
        
        self.mesh.publish_telemetry(telemetry)
    
    def _update_spatial_memory(self):
        """Update spatial vector memory with current sensor data."""
        # Simulate point cloud around current position
        points = [
            (
                self.position["x"] + random.uniform(-2, 2),
                self.position["y"] + random.uniform(-2, 2),
                self.position["z"] + random.uniform(-0.5, 2.5),
            )
            for _ in range(32)  # Simulated LiDAR returns
        ]
        
        self.spatial.ingest_pointcloud(points)
    
    def _compute_node_embedding(self) -> List[float]:
        """Compute a node embedding for the mesh."""
        features = [
            self.position["x"] * 0.01,
            self.position["y"] * 0.01,
            self.position["z"] * 0.01,
            self.heading / (2 * math.pi),
            self.energy / 100.0,
        ]
        # Pad to consistent dimension
        while len(features) < 128:
            features.append(math.sin(len(features) * self.position["x"]) * 0.1)
        return features[:128]
    
    # ========================================================================
    # Task Management
    # ========================================================================
    
    def create_search_task(self, target_area: Dict[str, float]) -> Task:
        """Create a search task in the given area (e.g., survivor search)."""
        return self.cnet.announce_task(
            task_type="area_search",
            priority=TaskPriority.CRITICAL,
            target_position=target_area,
            required_capabilities=["thermal_camera", "lidar_os0_32"],
            estimated_duration_s=120.0,
            metadata={"operation": "survivor_search", "area_radius_m": 50.0}
        )
    
    def create_inspection_task(self, target_position: Dict[str, float]) -> Task:
        """Create an infrastructure inspection task."""
        return self.cnet.announce_task(
            task_type="structural_inspection",
            priority=TaskPriority.HIGH,
            target_position=target_position,
            required_capabilities=["depth_d435i", "lidar_os0_32"],
            estimated_duration_s=180.0,
            metadata={"operation": "integrity_check"}
        )
    
    def evaluate_pending_tasks(self):
        """Evaluate and award tasks that have finished collecting bids."""
        now = time.time()
        for task_id, task in list(self._tasks_active.items()):
            if task.state == TaskState.BIDDING and now >= task.bid_deadline:
                self.cnet.evaluate_and_award(task_id)
    
    # ========================================================================
    # Behavior Control
    # ========================================================================
    
    def hot_swap_behavior(self, behavior_id: str) -> bool:
        """Hot-swap to a new behavior."""
        return self.engine.hot_swap(behavior_id)
    
    def assign_behavior_for_task(self, task: Task) -> bool:
        """Automatically select the best behavior for a task."""
        task_to_behavior = {
            "area_search": "survivor_search",
            "structural_inspection": "structural_inspect",
            "perimeter_patrol": "perimeter_patrol",
            "formation_hold": "formation_hold",
            "crop_dosing": "pesticide_dose",
            "line_inspection": "line_inspection",
        }
        
        behavior_id = task_to_behavior.get(task.task_type, "idle_hold")
        return self.hot_swap_behavior(behavior_id)
    
    # ========================================================================
    # Status & Diagnostics
    # ========================================================================
    
    def get_status(self) -> dict:
        """Get complete node status."""
        return {
            "node_id": self.node_id,
            "role": self.config.role.value,
            "position": {k: round(v, 3) for k, v in self.position.items()},
            "heading": round(self.heading, 3),
            "energy_pct": round(self.energy, 1),
            "behavior": self.engine._active_behavior,
            "behavior_state": self.engine._state.value,
            "motor": {
                "left": round(self.hal.state.left_motor_pwm, 3),
                "right": round(self.hal.state.right_motor_pwm, 3),
            },
            "mesh": self.mesh.get_network_stats(),
            "engine": self.engine.get_status(),
            "spatial": self.spatial.get_stats(),
            "cnet": self.cnet.get_stats(),
            "estop_active": self.hal.estop.active,
        }
    
    def get_short_status(self) -> dict:
        """Get abbreviated status for dashboard updates."""
        return {
            "id": self.node_id,
            "role": self.config.role.value,
            "x": round(self.position["x"], 2),
            "y": round(self.position["y"], 2),
            "z": round(self.position["z"], 2),
            "heading": round(self.heading, 2),
            "energy": round(self.energy, 1),
            "behavior": self.engine._active_behavior,
            "state": self.engine._state.value,
            "motorL": round(self.hal.state.left_motor_pwm, 2),
            "motorR": round(self.hal.state.right_motor_pwm, 2),
            "neighbors": self.mesh.get_network_stats()["neighbors_online"],
            "is_isolated": self.mesh.state == MeshNodeState.ISOLATED,
            "faults": self.engine._total_faults,
            "hot_swaps": self.engine._hot_swaps,
        }
    
    @property
    def _tasks_active(self) -> Dict[str, Task]:
        return self.cnet._tasks
