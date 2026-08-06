"""
Multi-Agent Swarm Simulator
===========================
Orchestrates multiple SwarmNode instances in a shared simulated environment.

Simulates:
- Up to 500+ nodes (target: Qdrant + Zenoh in production)
- Configurable packet loss (0-80%)
- Network latency and partitioning
- Node failures and recovery
- Mission scenarios (disaster response, agriculture, infrastructure)

This is the main entry point for Phase 1: Simulation Base.
"""

import time
import threading
import random
import math
import json
from typing import Dict, List, Optional, Any, Callable
from dataclasses import dataclass, field
from collections import defaultdict
import logging

from ..swarm_node import SwarmNode, NodeConfig
from ..swarm.contract_net import NodeRole, TaskPriority, TaskState

logger = logging.getLogger(__name__)


@dataclass
class SimConfig:
    """Simulator configuration."""
    num_drones: int = 4         # Aerial scouts
    num_rovers: int = 6         # Ground crawlers
    num_cargo: int = 2          # Cargo bots
    num_quadrupeds: int = 3     # Quadrupeds
    total_nodes: int = 0        # Computed from above
    
    area_size: float = 100.0    # Simulation area (meters)
    area_height: float = 30.0   # Z-axis range for drones
    tick_rate_hz: int = 100
    
    packet_loss_rate: float = 0.0   # Global network degradation (0.0-1.0)
    latency_ms: float = 0.0         # Additional network latency
    
    simulation_duration_s: float = 0.0  # 0 = indefinite
    enable_tasks: bool = True
    
    def __post_init__(self):
        self.total_nodes = self.num_drones + self.num_rovers + self.num_cargo + self.num_quadrupeds


@dataclass
class MissionScenario:
    """Pre-configured mission scenario."""
    name: str
    description: str
    config: SimConfig
    initial_tasks: List[Dict] = field(default_factory=list)
    packet_loss_schedule: List[Dict] = field(default_factory=list)  # [{time_s, rate}]


# Pre-configured scenarios
SCENARIOS = {
    "disaster_response": MissionScenario(
        name="GPS-Denied Disaster Response",
        description="50-node heterogeneous swarm enters collapsed structure, "
                    "maps survivors via thermal point-cloud embeddings, "
                    "relays data via ad-hoc mesh with 80% packet loss.",
        config=SimConfig(
            num_drones=10,
            num_rovers=20,
            num_cargo=10,
            num_quadrupeds=10,
            area_size=200.0,
            area_height=50.0,
            packet_loss_rate=0.3,
            latency_ms=10.0,
        ),
        initial_tasks=[
            {
                "type": "area_search",
                "priority": TaskPriority.CRITICAL,
                "target": {"x": 50, "y": 50, "z": 5},
                "capabilities": ["thermal_camera", "lidar_os0_32"],
                "duration": 120.0,
            },
            {
                "type": "area_search",
                "priority": TaskPriority.CRITICAL,
                "target": {"x": -30, "y": 80, "z": 3},
                "capabilities": ["thermal_camera", "lidar_os0_32"],
                "duration": 120.0,
            },
        ],
        packet_loss_schedule=[
            {"time_s": 30, "rate": 0.6},
            {"time_s": 60, "rate": 0.8},
            {"time_s": 120, "rate": 0.3},
        ],
    ),
    "agriculture": MissionScenario(
        name="Off-Grid Precision Agriculture",
        description="Swarm autonomously conducts micro-pesticide dosing "
                    "across 5,000 acres, negotiating task allocation over P2P radio.",
        config=SimConfig(
            num_drones=5,
            num_rovers=2,
            num_cargo=0,
            num_quadrupeds=1,
            area_size=300.0,
            area_height=30.0,
            packet_loss_rate=0.1,
            latency_ms=5.0,
        ),
        initial_tasks=[
            {
                "type": "crop_dosing",
                "priority": TaskPriority.MEDIUM,
                "target": {"x": 20, "y": 30, "z": 5},
                "capabilities": ["depth_d435i"],
                "duration": 300.0,
            },
        ],
    ),
    "infrastructure": MissionScenario(
        name="Subsea & Mining Infrastructure Inspection",
        description="Quadruped and crawler bots conduct structural integrity "
                    "checks inside zero-connectivity pipe shafts.",
        config=SimConfig(
            num_drones=1,
            num_rovers=4,
            num_cargo=1,
            num_quadrupeds=4,
            area_size=80.0,
            area_height=20.0,
            packet_loss_rate=0.7,
            latency_ms=20.0,
        ),
        initial_tasks=[
            {
                "type": "structural_inspection",
                "priority": TaskPriority.HIGH,
                "target": {"x": 0, "y": 0, "z": 0},
                "capabilities": ["depth_d435i", "lidar_os0_32"],
                "duration": 180.0,
            },
            {
                "type": "line_inspection",
                "priority": TaskPriority.HIGH,
                "target": {"x": 30, "y": 40, "z": -5},
                "capabilities": ["depth_d435i", "imu_9axis"],
                "duration": 240.0,
            },
        ],
        packet_loss_schedule=[
            {"time_s": 20, "rate": 0.85},
            {"time_s": 50, "rate": 0.90},
        ],
    ),
    "flocking_demo": MissionScenario(
        name="Swarm Flocking & Formation Demo",
        description="Demonstration of flocking behavior and formation hold "
                    "across 16 nodes with dynamic obstacles.",
        config=SimConfig(
            num_drones=6,
            num_rovers=6,
            num_cargo=2,
            num_quadrupeds=2,
            area_size=100.0,
            area_height=30.0,
            packet_loss_rate=0.05,
            latency_ms=2.0,
        ),
        initial_tasks=[],
    ),
}


class SwarmSimulator:
    """
    Main AetherSwarm multi-agent simulator.
    
    Manages the lifecycle of all swarm nodes, simulates the physical
    environment (terrain, obstacles, network conditions), and provides
    hooks for visualization and real-time monitoring.
    
    Capabilities:
    - Spawn/despawn nodes dynamically
    - Inject network degradation (packet loss, latency)
    - Simulate node failures and recovery
    - Run pre-configured mission scenarios
    - Stream real-time state for dashboards
    """
    
    def __init__(self, config: SimConfig = None, scenario: str = None):
        """
        Initialize the swarm simulator.
        
        Args:
            config: Custom simulation configuration
            scenario: Pre-configured scenario name (from SCENARIOS)
        """
        
        if scenario and scenario in SCENARIOS:
            self.scenario = SCENARIOS[scenario]
            self.config = self.scenario.config
        elif config:
            self.config = config
            self.scenario = None
        else:
            self.config = SimConfig()
            self.scenario = None
        
        self.nodes: Dict[str, SwarmNode] = {}
        self._mesh_registry: Dict[str, List[str]] = defaultdict(list)
        self._running = False
        self._start_time = 0.0
        self._simulation_time = 0.0
        self._tick_count = 0
        
        # Network conditions
        self._packet_loss_rate = self.config.packet_loss_rate
        self._latency_ms = self.config.latency_ms
        
        # Events & hooks
        self._on_node_update: List[Callable] = []
        self._on_swarm_update: List[Callable] = []
        self._on_task_event: List[Callable] = []
        
        # Statistics
        self._stats = {
            "total_tasks_created": 0,
            "total_tasks_completed": 0,
            "total_hot_swaps": 0,
            "total_faults": 0,
            "max_nodes_online": 0,
            "network_partitions": 0,
        }
        
        logger.info(f"[SIM] Simulator initialized: {self.config.total_nodes} nodes "
                    f"in {self.config.area_size}x{self.config.area_size}m area")
    
    # ========================================================================
    # Node Creation & Management
    # ========================================================================
    
    def spawn_nodes(self):
        """Spawn all configured nodes at random positions."""
        
        node_types = []
        for i in range(self.config.num_drones):
            node_types.append(("drone", NodeRole.AERIAL_SCOUT))
        for i in range(self.config.num_rovers):
            node_types.append(("rover", NodeRole.GROUND_CRAWLER))
        for i in range(self.config.num_cargo):
            node_types.append(("cargo", NodeRole.CARGO_BOT))
        for i in range(self.config.num_quadrupeds):
            node_types.append(("quad", NodeRole.QUADRUPED))
        
        random.shuffle(node_types)
        
        for idx, (prefix, role) in enumerate(node_types):
            node_id = f"aether-{prefix}-{idx+1:02d}"
            
            # Random position within area
            start_pos = {
                "x": random.uniform(-self.config.area_size/2, self.config.area_size/2),
                "y": random.uniform(-self.config.area_size/2, self.config.area_size/2),
                "z": random.uniform(0, self.config.area_height) if role == NodeRole.AERIAL_SCOUT else 0.0,
            }
            
            config = NodeConfig(
                node_id=node_id,
                node_type="jetson_orin_nano",
                role=role,
                start_position=start_pos,
                initial_behavior=self._get_default_behavior(role),
                tick_rate_hz=self.config.tick_rate_hz,
                simulation_mode=True,
                mesh_port=7447 + idx,
            )
            
            node = SwarmNode(config)
            self.nodes[node_id] = node
            
            # Set network conditions on mesh
            node.mesh.set_network_conditions(self._packet_loss_rate, self._latency_ms)
        
        logger.info(f"[SIM] Spawned {len(self.nodes)} nodes")
    
    def _get_default_behavior(self, role: NodeRole) -> str:
        """Get default behavior for a role."""
        defaults = {
            NodeRole.AERIAL_SCOUT: "flocking",
            NodeRole.GROUND_CRAWLER: "obstacle_avoidance",
            NodeRole.CARGO_BOT: "formation_hold",
            NodeRole.QUADRUPED: "obstacle_avoidance",
            NodeRole.SENSOR_RELAY: "idle_hold",
        }
        return defaults.get(role, "idle_hold")
    
    # ========================================================================
    # Simulation Lifecycle
    # ========================================================================
    
    def start(self):
        """Start the simulation."""
        if self._running:
            return
        
        # Spawn nodes if not already done
        if not self.nodes:
            self.spawn_nodes()
        
        # Interconnect all nodes (they discover each other)
        self._interconnect_mesh()
        
        # Set shared mesh session key for cross-node decryption in simulation
        import hashlib
        shared_key = hashlib.sha256(b"aether-swarm-sim-key").digest()
        for node in self.nodes.values():
            node.mesh._session_key = shared_key
        
        # Start all nodes
        for node in self.nodes.values():
            node.start()
        
        self._running = True
        self._start_time = time.time()
        
        # Start mesh sync thread (simulated message bus)
        self._mesh_sync_thread = threading.Thread(
            target=self._mesh_sync_loop, daemon=True, name="sim-mesh-sync"
        )
        self._mesh_sync_thread.start()
        
        logger.info(f"[SIM] Simulation started with {len(self.nodes)} nodes")
        
        # Deploy initial tasks after a short delay
        if self.scenario and self.scenario.initial_tasks:
            threading.Thread(target=self._deploy_scenario_tasks, daemon=True).start()
        
        # Start network condition scheduler
        if self.scenario and self.scenario.packet_loss_schedule:
            threading.Thread(target=self._network_condition_scheduler, daemon=True).start()
    
    def stop(self):
        """Stop the simulation."""
        self._running = False
        
        for node in self.nodes.values():
            node.stop()
        
        logger.info(f"[SIM] Simulation stopped. "
                    f"Runtime: {self._simulation_time:.1f}s, "
                    f"Tasks: {self._stats['total_tasks_completed']} completed")
    
    def _mesh_sync_loop(self):
        """Background loop that routes messages between simulated mesh nodes."""
        import json as _json
        while self._running:
            for src_id, src_node in self.nodes.items():
                with src_node.mesh._message_lock:
                    packets = src_node.mesh._message_queue[:]
                    src_node.mesh._message_queue.clear()
                
                for packet in packets:
                    for dst_id, dst_node in self.nodes.items():
                        if dst_id == src_id:
                            continue
                        # Deliver to matching subscribers on destination node
                        try:
                            plaintext = src_node.mesh._crypto.decrypt(
                                src_node.mesh._session_key, packet.payload
                            )
                            if plaintext:
                                data = _json.loads(plaintext.decode('utf-8'))
                                for key_expr, callbacks in dst_node.mesh._subscribers.items():
                                    if dst_node.mesh._match_key_expr(packet.key_expression, key_expr):
                                        for cb in callbacks:
                                            try:
                                                cb(data)
                                            except Exception:
                                                pass
                        except Exception:
                            pass
            time.sleep(0.01)  # 100Hz mesh sync
    
    def _interconnect_mesh(self):
        """Simulate initial mesh discovery between all nodes."""
        node_ids = list(self.nodes.keys())
        
        for nid in node_ids:
            node = self.nodes[nid]
            for other_nid in node_ids:
                if other_nid != nid:
                    other = self.nodes[other_nid]
                    dist = self._node_distance(node, other)
                    signal = max(0.0, 1.0 - dist / 200.0)  # 200m range
                    if signal > 0.1:
                        node.mesh.discover_neighbor(other_nid, signal=signal, hops=1)
    
    def _node_distance(self, a: SwarmNode, b: SwarmNode) -> float:
        """Calculate 3D distance between two nodes."""
        dx = a.position["x"] - b.position["x"]
        dy = a.position["y"] - b.position["y"]
        dz = a.position["z"] - b.position["z"]
        return math.sqrt(dx*dx + dy*dy + dz*dz)
    
    def _deploy_scenario_tasks(self):
        """Deploy initial mission tasks from the scenario config."""
        if not self.scenario:
            return
        
        time.sleep(2.0)  # Allow mesh to stabilize
        
        # Find a commander node (first rover)
        commander = None
        for node in self.nodes.values():
            if node.config.role == NodeRole.GROUND_CRAWLER:
                commander = node
                break
        
        if commander is None:
            commander = list(self.nodes.values())[0]
        
        for task_def in self.scenario.initial_tasks:
            commander.cnet.announce_task(
                task_type=task_def["type"],
                priority=task_def["priority"],
                target_position=task_def["target"],
                required_capabilities=task_def["capabilities"],
                estimated_duration_s=task_def["duration"],
            )
            self._stats["total_tasks_created"] += 1
            logger.info(f"[SIM] Deployed task: {task_def['type']}")
            time.sleep(0.5)
    
    def _network_condition_scheduler(self):
        """Schedule network condition changes per scenario."""
        if not self.scenario:
            return
        
        schedule = sorted(self.scenario.packet_loss_schedule, key=lambda x: x["time_s"])
        
        for entry in schedule:
            while self._running:
                elapsed = time.time() - self._start_time
                if elapsed >= entry["time_s"]:
                    self.set_network_conditions(
                        packet_loss=entry["rate"],
                        latency_ms=self._latency_ms,
                    )
                    logger.info(f"[SIM] Network condition changed: {entry['rate']*100:.0f}% loss")
                    break
                time.sleep(0.5)
    
    # ========================================================================
    # Network Manipulation (for testing)
    # ========================================================================
    
    def set_network_conditions(self, packet_loss: float, latency_ms: float):
        """Set global network conditions for all nodes."""
        self._packet_loss_rate = packet_loss
        self._latency_ms = latency_ms
        
        for node in self.nodes.values():
            node.mesh.set_network_conditions(packet_loss, latency_ms)
    
    def partition_network(self, group_a: List[str], group_b: List[str]):
        """
        Simulate network partition between two groups.
        
        FR-2.2 Test: Verify nodes enter autonomous holding pattern
        when isolated from the rest of the swarm.
        """
        logger.warning(f"[SIM] Network partition: {len(group_a)} vs {len(group_b)} nodes")
        self._stats["network_partitions"] += 1
        
        # Simulate by setting extremely high packet loss between groups
        # (In production, this would involve actual network segmentation)
        for a_id in group_a:
            if a_id in self.nodes:
                self.nodes[a_id].mesh.set_network_conditions(0.99, 100.0)
    
    def recover_network(self, node_id: str):
        """Recover a node's network connection."""
        if node_id in self.nodes:
            self.nodes[node_id].mesh.set_network_conditions(
                self._packet_loss_rate, self._latency_ms
            )
    
    def simulate_node_failure(self, node_id: str):
        """Simulate a node failure (hard crash)."""
        if node_id in self.nodes:
            logger.warning(f"[SIM] Node FAILURE: {node_id}")
            self.nodes[node_id].hal.estop.engage()
            # Don't stop the node entirely - we want to test recovery
    
    def recover_node(self, node_id: str):
        """Recover a failed node."""
        if node_id in self.nodes:
            logger.info(f"[SIM] Node RECOVERED: {node_id}")
            self.nodes[node_id].hal.estop.disengage()
    
    # ========================================================================
    # Real-time State Updates
    # ========================================================================
    
    def on_node_update(self, callback: Callable):
        """Register callback for per-node updates."""
        self._on_node_update.append(callback)
    
    def on_swarm_update(self, callback: Callable):
        """Register callback for swarm-level updates."""
        self._on_swarm_update.append(callback)
    
    def on_task_event(self, callback: Callable):
        """Register callback for task lifecycle events."""
        self._on_task_event.append(callback)
    
    def get_swarm_state(self) -> dict:
        """Get complete swarm state for dashboard/visualization."""
        nodes_state = []
        for node in self.nodes.values():
            nodes_state.append(node.get_short_status())
        
        # Compute swarm-level statistics
        online_nodes = sum(
            1 for n in nodes_state
            if not n.get("is_isolated", False)
        )
        active_tasks = sum(
            1 for n in self.nodes.values()
            if n.cnet._assigned_tasks
        )
        total_hot_swaps = sum(
            n.engine._hot_swaps for n in self.nodes.values()
        )
        total_faults = sum(
            n.engine._total_faults for n in self.nodes.values()
        )
        total_spatial_points = sum(
            n.spatial._in_memory.get_point_count(n.spatial.DEFAULT_COLLECTION)
            for n in self.nodes.values()
        )
        
        avg_energy = (
            sum(n.energy for n in self.nodes.values()) / len(self.nodes)
            if self.nodes else 0
        )
        
        # Aggregate detected objects across all spatial memories
        all_labels = defaultdict(int)
        for node in self.nodes.values():
            stats = node.spatial.get_stats()
            for label, count in stats.get("objects_by_label", {}).items():
                all_labels[label] += count
        
        return {
            "timestamp": time.time(),
            "simulation_time_s": self._simulation_time,
            "total_nodes": len(self.nodes),
            "online_nodes": online_nodes,
            "active_tasks": active_tasks,
            "total_hot_swaps": total_hot_swaps,
            "total_faults": total_faults,
            "total_spatial_points": total_spatial_points,
            "avg_energy_pct": round(avg_energy, 1),
            "packet_loss_rate": self._packet_loss_rate,
            "network_latency_ms": self._latency_ms,
            "detected_objects": dict(all_labels),
            "nodes": nodes_state,
        }
    
    def get_3d_spatial_map(self) -> dict:
        """Get aggregated 3D spatial map from all nodes."""
        combined_map = {
            "timestamp": int(time.time() * 1000),
            "total_points": 0,
            "objects_by_label": {},
            "spatial_bounds": {
                "x": {"min": float('inf'), "max": float('-inf')},
                "y": {"min": float('inf'), "max": float('-inf')},
                "z": {"min": float('inf'), "max": float('-inf')},
            },
            "points": [],
        }
        
        for node in self.nodes.values():
            node_map = node.spatial.get_3d_map()
            combined_map["total_points"] += node_map["total_points"]
            
            for label, count in node_map.get("objects_by_label", {}).items():
                combined_map["objects_by_label"][label] = (
                    combined_map["objects_by_label"].get(label, 0) + count
                )
            
            for bound in ["x", "y", "z"]:
                combined_map["spatial_bounds"][bound]["min"] = min(
                    combined_map["spatial_bounds"][bound]["min"],
                    node_map["spatial_bounds"][bound]["min"]
                )
                combined_map["spatial_bounds"][bound]["max"] = max(
                    combined_map["spatial_bounds"][bound]["max"],
                    node_map["spatial_bounds"][bound]["max"]
                )
            
            combined_map["points"].extend(node_map["points"])
        
        return combined_map
    
    # ========================================================================
    # Statistics & Reporting
    # ========================================================================
    
    def get_stats(self) -> dict:
        """Get comprehensive simulation statistics."""
        return {
            **self._stats,
            "simulation_time_s": self._simulation_time,
            "current_nodes": len(self.nodes),
            "swarm_state": self.get_swarm_state(),
        }
    
    def print_status(self):
        """Print current simulation status to console."""
        state = self.get_swarm_state()
        print(f"\n{'='*60}")
        print(f"  AETHERSWARM SIMULATION STATUS  ({self._simulation_time:.1f}s)")
        print(f"{'='*60}")
        print(f"  Nodes: {state['online_nodes']}/{state['total_nodes']} online")
        print(f"  Active Tasks: {state['active_tasks']}")
        print(f"  Hot-Swaps: {state['total_hot_swaps']}  |  Faults: {state['total_faults']}")
        print(f"  Spatial Points: {state['total_spatial_points']}")
        print(f"  Avg Energy: {state['avg_energy_pct']}%")
        print(f"  Network: {state['packet_loss_rate']*100:.0f}% loss | {state['network_latency_ms']:.1f}ms latency")
        print(f"  Detect Objects: {state['detected_objects']}")
        print(f"\n  Node Status:")
        print(f"  {'ID':<20} {'Role':<16} {'Pos':<20} {'Behav':<22} {'E%':>5} {'Faults':>6}")
        print(f"  {'-'*80}")
        for n in state['nodes']:
            pos = f"({n['x']:.1f}, {n['y']:.1f}, {n['z']:.1f})"
            print(f"  {n['id']:<20} {n['role']:<16} {pos:<20} {n['behavior']:<22} {n['energy']:>5.1f} {n['faults']:>6}")
        print(f"{'='*60}\n")
    
    # ========================================================================
    # Manual Control
    # ========================================================================
    
    def send_command(self, node_id: str, command: str, params: dict = None):
        """Send a manual command to a specific node."""
        node = self.nodes.get(node_id)
        if node is None:
            return {"error": f"Node {node_id} not found"}
        
        if command == "hot_swap":
            behavior = params.get("behavior", "idle_hold")
            success = node.hot_swap_behavior(behavior)
            return {"command": command, "success": success, "behavior": behavior}
        
        elif command == "create_task":
            task_type = params.get("task_type", "area_search")
            priority = params.get("priority", TaskPriority.MEDIUM)
            target = params.get("target", {"x": 0, "y": 0, "z": 0})
            capabilities = params.get("capabilities", [])
            duration = params.get("duration", 60.0)
            
            task = node.cnet.announce_task(
                task_type=task_type,
                priority=priority,
                target_position=target,
                required_capabilities=capabilities,
                estimated_duration_s=duration,
            )
            self._stats["total_tasks_created"] += 1
            return {"command": command, "task_id": task.task_id}
        
        elif command == "estop":
            if params.get("engage", True):
                node.hal.estop.engage()
            else:
                node.hal.estop.disengage()
            return {"command": command, "estop_active": node.hal.estop.active}
        
        elif command == "set_network":
            loss = params.get("packet_loss", 0.0)
            latency = params.get("latency_ms", 0.0)
            node.mesh.set_network_conditions(loss, latency)
            return {"command": command, "packet_loss": loss, "latency_ms": latency}
        
        return {"error": f"Unknown command: {command}"}
    
    def broadcast_command(self, command: str, params: dict = None):
        """Send a command to all nodes."""
        results = {}
        for nid in self.nodes:
            results[nid] = self.send_command(nid, command, params)
        return results


# ============================================================================
# Run Simulator (Standalone)
# ============================================================================

def run_simulator(scenario: str = "flocking_demo", duration_s: float = 60.0, status_interval: float = 2.0):
    """
    Run a swarm simulation and print status updates.
    
    Usage:
        from aether_swarm.simulator import run_simulator
        run_simulator("disaster_response", duration_s=120.0)
    """
    sim = SwarmSimulator(scenario=scenario)
    sim.start()
    
    try:
        start = time.time()
        while time.time() - start < duration_s:
            sim._simulation_time = time.time() - sim._start_time
            sim.print_status()
            time.sleep(status_interval)
    except KeyboardInterrupt:
        print("\n[SIM] Simulation interrupted by user")
    finally:
        sim.stop()
        print("\n[SIM] Final Statistics:")
        print(json.dumps(sim.get_stats(), indent=2, default=str))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(name)s %(levelname)s: %(message)s')
    run_simulator("flocking_demo", duration_s=30.0)
