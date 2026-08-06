"""
Market-Based Contract Net Protocol for Swarm Task Allocation
===========================================================

Decentralized task negotiation where nodes bid on mission vectors
based on proximity, energy reserves, payload type, and capability.

Requirements:
- FR-3.1: Task allocation uses Market-Based Contract Net Protocol
- FR-3.2: Node failure heartbeats trigger automatic task reallocation (2000ms timeout)
"""

import time
import threading
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Any, Callable
import logging
import math
import random

logger = logging.getLogger(__name__)


class TaskState(Enum):
    """Task lifecycle states."""
    ANNOUNCED = "announced"       # Broadcast to swarm for bidding
    BIDDING = "bidding"           # Collecting bids from nodes
    ASSIGNED = "assigned"         # Awarded to winning node
    EXECUTING = "executing"       # Node actively performing task
    COMPLETED = "completed"       # Task finished successfully
    FAILED = "failed"             # Task failed or was abandoned
    REALLOCATING = "reallocating" # Owner failed, re-bidding


class TaskPriority(Enum):
    """Task urgency levels."""
    CRITICAL = 10   # Life-safety (survivor found, fire detected)
    HIGH = 8        # Mission critical (mapping key area)
    MEDIUM = 5      # Standard mission task
    LOW = 3         # Opportunistic / background
    OPTIONAL = 1    # Nice to have


class NodeRole(Enum):
    """Node role in the swarm for capability-based bidding."""
    AERIAL_SCOUT = "aerial_scout"
    GROUND_CRAWLER = "ground_crawler"
    CARGO_BOT = "cargo_bot"
    QUADRUPED = "quadruped"
    SENSOR_RELAY = "sensor_relay"


@dataclass
class Task:
    """A mission task to be allocated across the swarm."""
    task_id: str
    task_type: str
    priority: TaskPriority
    target_position: Dict[str, float]  # {x, y, z}
    required_capabilities: List[str]
    estimated_duration_s: float
    announcement_time: float = field(default_factory=time.time)
    bid_deadline: float = 0.0
    state: TaskState = TaskState.ANNOUNCED
    assigned_node: Optional[str] = None
    winning_bid: float = 0.0
    completion_callback: Optional[Callable] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Bid:
    """A bid submitted by a node for a task."""
    bid_id: str
    task_id: str
    node_id: str
    node_role: NodeRole
    bid_value: float         # Higher = better bid
    distance_to_target: float
    energy_remaining_pct: float
    estimated_completion_s: float
    capability_match_pct: float
    timestamp: float = field(default_factory=time.time)


@dataclass
class NodeCapability:
    """A node's capabilities for task matching."""
    node_id: str
    role: NodeRole
    max_payload_kg: float = 0.0
    max_speed_ms: float = 0.0
    max_range_km: float = 0.0
    sensor_suite: List[str] = field(default_factory=list)
    battery_wh: float = 100.0
    position: Dict[str, float] = field(default_factory=lambda: {"x": 0, "y": 0, "z": 0})
    energy_pct: float = 100.0
    is_available: bool = True
    current_task: Optional[str] = None


# ============================================================================
# Contract Net Protocol Implementation
# ============================================================================

class ContractNetProtocol:
    """
    Market-Based Contract Net Protocol for decentralized task allocation.
    
    Protocol Flow:
    1. ANNOUNCE: Task manager broadcasts task to eligible nodes
    2. BID: Nodes compute bid based on capability + proximity + energy
    3. AWARD: Task manager selects highest bidder
    4. EXECUTE: Winning node executes task
    5. MONITOR: Heartbeat-based execution monitoring with reallocation
    """
    
    BID_TIMEOUT_S = 1.0          # Time to collect bids
    EXECUTION_HEARTBEAT_S = 0.5  # Heartbeat interval during execution
    FAILURE_TIMEOUT_MS = 2000    # FR-3.2: 2000ms failure detection
    
    def __init__(self, node_id: str, mesh_node=None, hal=None):
        self.node_id = node_id
        self.mesh = mesh_node
        self.hal = hal
        
        # Task management
        self._tasks: Dict[str, Task] = {}
        self._active_bids: Dict[str, List[Bid]] = {}
        self._assigned_tasks: Dict[str, Task] = {}  # Tasks assigned to THIS node
        
        # Capability registration
        self._node_capabilities: Dict[str, NodeCapability] = {}
        self._own_capability: Optional[NodeCapability] = None
        
        # Heartbeat monitoring for assigned tasks
        self._execution_heartbeats: Dict[str, float] = {}
        self._monitoring_thread: Optional[threading.Thread] = None
        self._running = False
        
        # Task completion callbacks
        self._task_callbacks: Dict[str, List[Callable]] = {}
        
        # Statistics
        self._tasks_completed = 0
        self._tasks_failed = 0
        self._tasks_reallocated = 0
        self._bids_submitted = 0
        self._bids_won = 0
        
        logger.info(f"[CNET {node_id}] Contract Net Protocol initialized")
    
    # ========================================================================
    # Capability Management
    # ========================================================================
    
    def register_self(self, capability: NodeCapability):
        """Register this node's capabilities."""
        self._own_capability = capability
        self._node_capabilities[self.node_id] = capability
        logger.info(f"[CNET {self.node_id}] Registered as {capability.role.value} "
                    f"(payload: {capability.max_payload_kg}kg, range: {capability.max_range_km}km)")
    
    def update_capability(self, updates: dict):
        """Update this node's capability (e.g., after energy change)."""
        if self._own_capability:
            for key, value in updates.items():
                if hasattr(self._own_capability, key):
                    setattr(self._own_capability, key, value)
            self._node_capabilities[self.node_id] = self._own_capability
    
    def learn_peer_capability(self, capability: NodeCapability):
        """Register a peer node's capabilities received via mesh."""
        self._node_capabilities[capability.node_id] = capability
    
    # ========================================================================
    # Task Announcement (Step 1)
    # ========================================================================
    
    def announce_task(
        self,
        task_type: str,
        priority: TaskPriority,
        target_position: Dict[str, float],
        required_capabilities: List[str],
        estimated_duration_s: float = 60.0,
        metadata: Dict[str, Any] = None,
    ) -> Task:
        """
        Announce a new task to the swarm and collect bids.
        
        Returns the created Task object.
        """
        task = Task(
            task_id=f"task-{uuid.uuid4().hex[:8]}",
            task_type=task_type,
            priority=priority,
            target_position=target_position,
            required_capabilities=required_capabilities,
            estimated_duration_s=estimated_duration_s,
            announcement_time=time.time(),
            bid_deadline=time.time() + self.BID_TIMEOUT_S,
            state=TaskState.ANNOUNCED,
            metadata=metadata or {},
        )
        
        self._tasks[task.task_id] = task
        self._active_bids[task.task_id] = []
        
        # Broadcast task announcement over mesh
        if self.mesh:
            self.mesh.publish("aether/swarm/broadcast/task", {
                "type": "task_announcement",
                "task_id": task.task_id,
                "task_type": task.task_type,
                "priority": task.priority.value,
                "target_position": task.target_position,
                "required_capabilities": task.required_capabilities,
                "estimated_duration_s": task.estimated_duration_s,
                "bid_deadline": task.bid_deadline,
                "announcer": self.node_id,
            }, priority=task.priority.value)
        
        task.state = TaskState.BIDDING
        logger.info(f"[CNET {self.node_id}] Announced task {task.task_id}: "
                    f"{task_type} (priority: {priority.value})")
        
        return task
    
    # ========================================================================
    # Bid Computation & Submission (Step 2)
    # ========================================================================
    
    def compute_bid(self, task: Task) -> Bid:
        """
        Compute bid value for a task based on:
        - Proximity to target (closer = higher bid)
        - Energy reserves (more energy = higher bid)
        - Capability match (better match = higher bid)
        - Current availability (available = bonus)
        
        Bid formula:
        bid = (capability_match * 0.4 + proximity_score * 0.3 + energy_score * 0.2 + availability * 0.1)
        """
        if self._own_capability is None:
            return None
        
        cap = self._own_capability
        
        # 1. Capability match (0.0-1.0)
        if task.required_capabilities:
            matched = sum(
                1 for c in task.required_capabilities
                if c in cap.sensor_suite
            )
            capability_match = matched / len(task.required_capabilities) if task.required_capabilities else 0.5
        else:
            capability_match = 0.5
        
        # 2. Proximity score (0.0-1.0)
        tx = task.target_position.get("x", 0)
        ty = task.target_position.get("y", 0)
        tz = task.target_position.get("z", 0)
        px = cap.position.get("x", 0)
        py = cap.position.get("y", 0)
        pz = cap.position.get("z", 0)
        
        distance = math.sqrt((tx - px)**2 + (ty - py)**2 + (tz - pz)**2)
        
        # Normalize: distance 0 = score 1.0, beyond max_range = score 0
        max_range = max(cap.max_range_km * 1000, 1.0)  # Convert km to m
        proximity_score = max(0.0, 1.0 - (distance / max_range))
        
        # 3. Energy score (0.0-1.0)
        energy_score = cap.energy_pct / 100.0
        
        # 4. Availability bonus
        availability = 1.0 if cap.is_available else 0.0
        
        # Weighted bid
        bid_value = (
            capability_match * 0.4 +
            proximity_score * 0.3 +
            energy_score * 0.2 +
            availability * 0.1
        )
        
        # Adjust for priority: high-priority tasks get a slight bid boost
        bid_value *= (0.9 + task.priority.value * 0.01)
        
        # Estimate completion time based on distance + task duration
        est_completion = task.estimated_duration_s + (distance / max(cap.max_speed_ms, 0.1))
        
        bid = Bid(
            bid_id=f"bid-{uuid.uuid4().hex[:6]}",
            task_id=task.task_id,
            node_id=self.node_id,
            node_role=cap.role,
            bid_value=round(bid_value, 4),
            distance_to_target=round(distance, 2),
            energy_remaining_pct=round(cap.energy_pct, 1),
            estimated_completion_s=round(est_completion, 1),
            capability_match_pct=round(capability_match * 100, 1),
        )
        
        self._bids_submitted += 1
        logger.debug(f"[CNET {self.node_id}] Bid for {task.task_id}: {bid.bid_value:.3f} "
                    f"(dist: {distance:.1f}m, match: {capability_match:.0%})")
        
        return bid
    
    def submit_bid(self, task_id: str, bid: Bid):
        """Submit a bid for a task (called locally or received via mesh)."""
        if task_id not in self._tasks:
            # Task not known locally, create placeholder
            self._tasks[task_id] = Task(
                task_id=task_id,
                task_type="external",
                priority=TaskPriority.MEDIUM,
                target_position={"x": 0, "y": 0, "z": 0},
                required_capabilities=[],
                estimated_duration_s=60.0,
                state=TaskState.BIDDING,
            )
            self._active_bids[task_id] = []
        
        self._active_bids[task_id].append(bid)
        
        # Publish bid over mesh
        if self.mesh:
            self.mesh.publish(f"aether/swarm/{bid.node_id}/bid", {
                "type": "task_bid",
                "task_id": task_id,
                "bid": {
                    "bid_id": bid.bid_id,
                    "node_id": bid.node_id,
                    "node_role": bid.node_role.value,
                    "bid_value": bid.bid_value,
                    "distance_to_target": bid.distance_to_target,
                    "energy_remaining_pct": bid.energy_remaining_pct,
                    "estimated_completion_s": bid.estimated_completion_s,
                    "capability_match_pct": bid.capability_match_pct,
                }
            })
    
    # ========================================================================
    # Bid Evaluation & Award (Step 3)
    # ========================================================================
    
    def evaluate_and_award(self, task_id: str) -> Optional[str]:
        """
        Evaluate all bids for a task and award to highest bidder.
        
        Returns:
            Winning node_id or None if no valid bids.
        """
        task = self._tasks.get(task_id)
        if task is None:
            return None
        
        bids = self._active_bids.get(task_id, [])
        
        # Filter: must have energy > 20% and be available
        valid_bids = [b for b in bids if b.energy_remaining_pct > 20.0]
        
        if not valid_bids:
            logger.warning(f"[CNET {self.node_id}] No valid bids for task {task_id}")
            task.state = TaskState.FAILED
            return None
        
        # Sort by bid value (descending)
        valid_bids.sort(key=lambda b: b.bid_value, reverse=True)
        winning_bid = valid_bids[0]
        
        # Award task
        task.state = TaskState.ASSIGNED
        task.assigned_node = winning_bid.node_id
        task.winning_bid = winning_bid.bid_value
        
        # Publish award over mesh
        if self.mesh:
            self.mesh.publish(f"aether/swarm/{winning_bid.node_id}/task_assignment", {
                "type": "task_awarded",
                "task_id": task_id,
                "task_type": task.task_type,
                "priority": task.priority.value,
                "target_position": task.target_position,
                "assigned_node": winning_bid.node_id,
                "winning_bid": winning_bid.bid_value,
            }, priority=task.priority.value)
        
        logger.info(
            f"[CNET {self.node_id}] Task {task_id} awarded to {winning_bid.node_id} "
            f"(bid: {winning_bid.bid_value:.3f}, out of {len(valid_bids)} bidders)"
        )
        
        if winning_bid.node_id == self.node_id:
            self._bids_won += 1
            self._assigned_tasks[task_id] = task
            self._own_capability.is_available = False
            self._own_capability.current_task = task_id
        
        return winning_bid.node_id
    
    def accept_task(self, task_id: str):
        """Accept a task awarded to this node."""
        task = self._tasks.get(task_id)
        if task is None:
            return
        
        task.state = TaskState.EXECUTING
        self._execution_heartbeats[task_id] = time.time()
        self._assigned_tasks[task_id] = task
        
        if self._own_capability:
            self._own_capability.is_available = False
            self._own_capability.current_task = task_id
        
        logger.info(f"[CNET {self.node_id}] Accepted and executing task {task_id}: {task.task_type}")
        
        # Start execution monitoring
        if not self._running:
            self._running = True
            self._monitoring_thread = threading.Thread(
                target=self._monitor_loop, daemon=True, name="cnet-monitor"
            )
            self._monitoring_thread.start()
    
    # ========================================================================
    # Execution Monitoring & Reallocation (Steps 4-5)
    # ========================================================================
    
    def send_execution_heartbeat(self, task_id: str):
        """Send heartbeat for actively executing task."""
        self._execution_heartbeats[task_id] = time.time()
        
        if self.mesh:
            self.mesh.publish(f"aether/swarm/{self.node_id}/task_heartbeat", {
                "type": "task_heartbeat",
                "task_id": task_id,
                "node_id": self.node_id,
                "progress_pct": self._get_task_progress(task_id),
                "timestamp": time.time(),
            })
    
    def _get_task_progress(self, task_id: str) -> float:
        """Get estimated task progress 0-100%."""
        task = self._tasks.get(task_id)
        if task is None or task.state != TaskState.EXECUTING:
            return 0.0
        
        elapsed = time.time() - task.announcement_time
        progress = min(100.0, (elapsed / task.estimated_duration_s) * 100)
        return round(progress, 1)
    
    def _monitor_loop(self):
        """
        Monitor executing tasks for failures.
        
        FR-3.2: If a node assigned to a critical task fails to transmit a heartbeat
        within 2,000 ms, the adjacent node with the next highest bid shall
        automatically claim ownership.
        """
        while self._running:
            now = time.time()
            
            for task_id, last_hb in list(self._execution_heartbeats.items()):
                task = self._tasks.get(task_id)
                if task is None:
                    continue
                
                elapsed_ms = (now - last_hb) * 1000
                
                if elapsed_ms > self.FAILURE_TIMEOUT_MS and task.state == TaskState.EXECUTING:
                    logger.warning(
                        f"[CNET {self.node_id}] Task {task_id} owner heartbeat timeout "
                        f"({elapsed_ms:.0f}ms) - Reallocating!"
                    )
                    self._reallocate_task(task_id)
            
            time.sleep(0.1)  # 10Hz monitoring
    
    def _reallocate_task(self, task_id: str):
        """
        Reallocate a failed task to the next best bidder.
        
        FR-3.2: The adjacent node with the next highest bid shall
        automatically claim ownership.
        """
        task = self._tasks.get(task_id)
        if task is None:
            return
        
        task.state = TaskState.REALLOCATING
        old_owner = task.assigned_node
        
        # Remove failed node's bid
        bids = self._active_bids.get(task_id, [])
        remaining_bids = [b for b in bids if b.node_id != old_owner and b.energy_remaining_pct > 20.0]
        
        if remaining_bids:
            remaining_bids.sort(key=lambda b: b.bid_value, reverse=True)
            new_owner = remaining_bids[0]
            
            task.assigned_node = new_owner.node_id
            task.winning_bid = new_owner.bid_value
            task.state = TaskState.ASSIGNED
            
            self._tasks_reallocated += 1
            
            logger.info(
                f"[CNET {self.node_id}] Task {task_id} reallocated from {old_owner} "
                f"to {new_owner.node_id} (bid: {new_owner.bid_value:.3f})"
            )
            
            # Publish reallocation
            if self.mesh:
                self.mesh.publish("aether/swarm/broadcast/task_reallocate", {
                    "type": "task_reallocated",
                    "task_id": task_id,
                    "old_owner": old_owner,
                    "new_owner": new_owner.node_id,
                    "reason": "heartbeat_timeout",
                    "timestamp": time.time(),
                }, priority=8)
        else:
            task.state = TaskState.FAILED
            logger.error(f"[CNET {self.node_id}] Task {task_id} FAILED - no bidders available")
        
        self._tasks_failed += 1
    
    # ========================================================================
    # Task Completion
    # ========================================================================
    
    def complete_task(self, task_id: str, success: bool = True):
        """Mark a task as completed or failed."""
        task = self._tasks.get(task_id)
        if task is None:
            return
        
        task.state = TaskState.COMPLETED if success else TaskState.FAILED
        
        if success:
            self._tasks_completed += 1
        else:
            self._tasks_failed += 1
        
        if task_id in self._assigned_tasks:
            del self._assigned_tasks[task_id]
        
        if self._own_capability:
            self._own_capability.is_available = True
            self._own_capability.current_task = None
        
        # Notify completion callback
        if task.completion_callback:
            try:
                task.completion_callback(task, success)
            except Exception as e:
                logger.error(f"[CNET {self.node_id}] Completion callback error: {e}")
        
        logger.info(f"[CNET {self.node_id}] Task {task_id} {'completed' if success else 'failed'}")
        
        # Broadcast completion
        if self.mesh:
            self.mesh.publish("aether/swarm/broadcast/task_complete", {
                "type": "task_completed" if success else "task_failed",
                "task_id": task_id,
                "node_id": self.node_id,
                "success": success,
                "timestamp": time.time(),
            })
    
    # ========================================================================
    # Mesh Integration
    # ========================================================================
    
    def handle_mesh_message(self, data: dict):
        """Handle incoming task-related mesh messages."""
        msg_type = data.get("type")
        
        if msg_type == "task_announcement":
            # Another node announced a task - compute and submit bid
            task_id = data["task_id"]
            task = Task(
                task_id=task_id,
                task_type=data["task_type"],
                priority=TaskPriority(data["priority"]),
                target_position=data["target_position"],
                required_capabilities=data["required_capabilities"],
                estimated_duration_s=data["estimated_duration_s"],
                announcement_time=time.time(),
                bid_deadline=data.get("bid_deadline", time.time() + 1.0),
                state=TaskState.BIDDING,
            )
            self._tasks[task_id] = task
            
            # Compute and submit bid (if capable)
            if self._own_capability and self._own_capability.is_available:
                bid = self.compute_bid(task)
                if bid and bid.bid_value > 0.1:
                    self.submit_bid(task_id, bid)
        
        elif msg_type == "task_bid":
            # Received a bid from another node
            task_id = data["task_id"]
            bid_data = data["bid"]
            
            bid = Bid(
                bid_id=bid_data["bid_id"],
                task_id=task_id,
                node_id=bid_data["node_id"],
                node_role=NodeRole(bid_data["node_role"]),
                bid_value=bid_data["bid_value"],
                distance_to_target=bid_data["distance_to_target"],
                energy_remaining_pct=bid_data["energy_remaining_pct"],
                estimated_completion_s=bid_data["estimated_completion_s"],
                capability_match_pct=bid_data["capability_match_pct"],
            )
            
            if task_id not in self._active_bids:
                self._active_bids[task_id] = []
            self._active_bids[task_id].append(bid)
        
        elif msg_type == "task_awarded":
            # We won! Accept the task
            task_id = data["task_id"]
            if data["assigned_node"] == self.node_id:
                logger.info(f"[CNET {self.node_id}] Won task {task_id}!")
                self.accept_task(task_id)
        
        elif msg_type == "task_heartbeat":
            # Update execution heartbeat for monitoring
            task_id = data["task_id"]
            self._execution_heartbeats[task_id] = time.time()
        
        elif msg_type == "task_reallocated":
            task_id = data["task_id"]
            if data["new_owner"] == self.node_id:
                self.accept_task(task_id)
        
        elif msg_type in ("task_completed", "task_failed"):
            task_id = data["task_id"]
            task = self._tasks.get(task_id)
            if task:
                task.state = TaskState.COMPLETED if msg_type == "task_completed" else TaskState.FAILED
    
    # ========================================================================
    # Statistics
    # ========================================================================
    
    def get_stats(self) -> dict:
        """Get contract net statistics."""
        return {
            "node_id": self.node_id,
            "tasks_announced": len(self._tasks),
            "tasks_completed": self._tasks_completed,
            "tasks_failed": self._tasks_failed,
            "tasks_reallocated": self._tasks_reallocated,
            "bids_submitted": self._bids_submitted,
            "bids_won": self._bids_won,
            "active_tasks": len(self._assigned_tasks),
            "known_peers": len(self._node_capabilities),
            "is_available": self._own_capability.is_available if self._own_capability else False,
            "current_task": self._own_capability.current_task if self._own_capability else None,
        }
    
    def stop(self):
        """Stop the monitoring thread."""
        self._running = False
        if self._monitoring_thread:
            self._monitoring_thread.join(timeout=2.0)
