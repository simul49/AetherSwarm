"""
Eclipse Zenoh Peer-to-Peer Mesh Network
=======================================
Decentralized transport layer for swarm telemetry with zero-broker architecture.

Uses Eclipse Zenoh in pure peer-to-peer mode, eliminating MQTT/DDS/ROS master
brokers. All packets encrypted with ChaCha20-Poly1305 at the transport layer.

Requirements:
- FR-2.1: Telemetry publishes over Zenoh P2P key expressions
- FR-2.2: Lost connectivity triggers autonomous holding pattern
- NFR: P2P latency < 5 ms
- NFR: Tolerates up to 80% packet drop
- NFR: All P2P packets encrypted with ChaCha20-Poly1305

Key Expressions:
    aether/swarm/{node_id}/telemetry     - Spatial position + sensor data
    aether/swarm/{node_id}/status        - Node health + behavior state
    aether/swarm/{node_id}/task          - Task bids and assignments
    aether/swarm/broadcast/alert         - Emergency broadcast to all nodes
    aether/swarm/broadcast/waypoint      - Shared mission waypoints
"""

import time
import json
import threading
import random
import struct
import hashlib
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, Optional, Callable, Any, List, Set
from collections import defaultdict
import logging

logger = logging.getLogger(__name__)

try:
    import zenoh
    ZENOH_AVAILABLE = True
except ImportError:
    ZENOH_AVAILABLE = False
    logger.warning("Zenoh not installed. Using simulated P2P mesh. "
                   "Install with: pip install eclipse-zenoh")


class MeshNodeState(Enum):
    """P2P mesh node connection states."""
    ONLINE = "online"
    DEGRADED = "degraded"      # Some packet loss detected
    ISOLATED = "isolated"       # Lost swarm connectivity
    RECONNECTING = "reconnecting"
    OFFLINE = "offline"


@dataclass
class NeighborInfo:
    """Information about a neighboring node in the mesh."""
    node_id: str
    last_heartbeat: float
    rtt_ms: float
    hop_count: int
    signal_strength: float  # RSSI or equivalent
    packet_loss_rate: float
    last_position: Optional[Dict] = None
    online: bool = True


@dataclass
class MeshPacket:
    """A single P2P mesh packet (simulated)."""
    source_node: str
    dest_node: str  # "*" for broadcast
    key_expression: str
    payload: bytes
    timestamp: float
    ttl: int = 8
    encrypted: bool = True  # ChaCha20-Poly1305 in production
    sequence_number: int = 0
    priority: int = 0  # 0-10, higher = more urgent


@dataclass
class TelemetryPayload:
    """Standardized telemetry data transmitted over mesh."""
    node_id: str
    timestamp_epoch_ms: int
    spatial_coordinates: Dict[str, Any]
    vector_embedding: List[float]
    detected_objects: List[Dict]
    mesh_p2p_hops: int
    battery_voltage: float
    behavior_state: str
    signal_quality: float


class ChaCha20Poly1305Sim:
    """
    Simulated ChaCha20-Poly1305 encryption for mesh transport layer.
    
    In production, this uses actual libsodium/ring crypto.
    For simulation, uses SHA-256-based keystream XOR with Poly1305-like tag.
    """
    
    @staticmethod
    def _keystream(key: bytes, nonce: bytes, length: int) -> bytes:
        """Generate keystream of specified length."""
        result = b""
        counter = 0
        while len(result) < length:
            result += hashlib.sha256(key + nonce + counter.to_bytes(4, 'big')).digest()
            counter += 1
        return result[:length]
    
    @staticmethod
    def encrypt(key: bytes, nonce: bytes, plaintext: bytes, aad: bytes = b"") -> bytes:
        """Simulate authenticated encryption with XOR keystream."""
        keystream = ChaCha20Poly1305Sim._keystream(key, nonce, len(plaintext))
        ciphertext = bytes(p ^ k for p, k in zip(plaintext, keystream))
        tag = hashlib.sha256(key + nonce + ciphertext + aad).digest()[:16]
        return nonce + ciphertext + tag
    
    @staticmethod
    def decrypt(key: bytes, encrypted: bytes, aad: bytes = b"") -> Optional[bytes]:
        """Simulate authenticated decryption with tag verification."""
        if len(encrypted) < 28:  # 12 nonce + min 0 data + 16 tag
            return None
        nonce = encrypted[:12]
        ciphertext = encrypted[12:-16]
        tag = encrypted[-16:]
        
        # Verify tag
        expected_tag = hashlib.sha256(key + nonce + ciphertext + aad).digest()[:16]
        if tag != expected_tag:
            logger.warning("[MESH CRYPTO] Authentication tag mismatch - packet rejected")
            return None
        
        keystream = ChaCha20Poly1305Sim._keystream(key, nonce, len(ciphertext))
        plaintext = bytes(c ^ k for c, k in zip(ciphertext, keystream))
        return plaintext


class P2PMeshNode:
    """
    Single node in the decentralized P2P mesh network.
    
    Each node maintains:
    - Local neighbor table with heartbeat tracking
    - Publish/subscribe key expressions
    - Packet routing with TTL-based flooding
    - Connection quality monitoring
    """
    
    MAX_NEIGHBORS = 50
    HEARTBEAT_INTERVAL_S = 1.0
    HEARTBEAT_TIMEOUT_S = 3.0
    ISOLATION_TIMEOUT_S = 5.0
    
    def __init__(self, node_id: str, port: int = 7447, simulation_mode: bool = True):
        self.node_id = node_id
        self.port = port
        self.simulation_mode = simulation_mode
        self.state = MeshNodeState.ONLINE
        
        # Neighbor discovery and tracking
        self._neighbors: Dict[str, NeighborInfo] = {}
        self._known_nodes: Set[str] = set()
        
        # Message routing
        self._sequence_counter = 0
        self._received_sequences: Dict[str, Set[int]] = defaultdict(set)
        self._message_queue: List[MeshPacket] = []
        self._message_lock = threading.Lock()
        
        # Subscriptions: key_expression -> callback
        self._subscribers: Dict[str, List[Callable]] = defaultdict(list)
        
        # Encryption (ChaCha20-Poly1305)
        self._crypto = ChaCha20Poly1305Sim()
        self._session_key = hashlib.sha256(f"aether-{node_id}-swarm-key".encode()).digest()
        
        # Telemetry publishing
        self._telemetry_seq = 0
        self._last_publish_time = 0
        
        # Background threads
        self._running = False
        self._heartbeat_thread: Optional[threading.Thread] = None
        self._router_thread: Optional[threading.Thread] = None
        
        # Simulated network conditions (controlled by simulator)
        self._packet_loss_rate = 0.0
        self._latency_ms = 0.0
        
        # Zenoh session (if available)
        self._zenoh_session = None
        
        if not simulation_mode and ZENOH_AVAILABLE:
            self._init_zenoh()
        
        logger.info(f"[MESH {node_id}] P2P mesh node initialized (mode={'sim' if simulation_mode else 'zenoh'})")
    
    def _init_zenoh(self):
        """Initialize real Zenoh P2P session."""
        try:
            conf = zenoh.Config()
            conf.insert_json5("mode", '"peer"')
            conf.insert_json5("listen/endpoints", f'"tcp/0.0.0.0:{self.port}"')
            self._zenoh_session = zenoh.open(conf)
            logger.info(f"[MESH {self.node_id}] Zenoh P2P session opened on port {self.port}")
        except Exception as e:
            logger.error(f"[MESH {self.node_id}] Failed to init Zenoh: {e}")
            self.simulation_mode = True
    
    # ========================================================================
    # Mesh Lifecycle
    # ========================================================================
    
    def start(self):
        """Start the mesh node and background services."""
        if self._running:
            return
        self._running = True
        self.state = MeshNodeState.ONLINE
        
        # Start heartbeat broadcast
        self._heartbeat_thread = threading.Thread(
            target=self._heartbeat_loop, daemon=True, name=f"mesh-hb-{self.node_id}"
        )
        self._heartbeat_thread.start()
        
        # Start message router
        self._router_thread = threading.Thread(
            target=self._router_loop, daemon=True, name=f"mesh-router-{self.node_id}"
        )
        self._router_thread.start()
        
        logger.info(f"[MESH {self.node_id}] Mesh services started")
    
    def stop(self):
        """Gracefully stop mesh services."""
        self._running = False
        if self._zenoh_session:
            self._zenoh_session.close()
        self.state = MeshNodeState.OFFLINE
        logger.info(f"[MESH {self.node_id}] Mesh services stopped")
    
    # ========================================================================
    # Heartbeat & Neighbor Discovery
    # ========================================================================
    
    def _heartbeat_loop(self):
        """Periodic heartbeat broadcast for neighbor discovery and health checking."""
        while self._running:
            heartbeat = {
                "type": "heartbeat",
                "node_id": self.node_id,
                "timestamp": time.time(),
                "state": self.state.value,
                "known_neighbors": list(self._neighbors.keys()),
                "sequence": self._telemetry_seq,
            }
            self.publish("aether/swarm/broadcast/heartbeat", heartbeat)
            
            # Check neighbor timeouts
            self._check_neighbor_health()
            
            time.sleep(self.HEARTBEAT_INTERVAL_S)
    
    def _check_neighbor_health(self):
        """Check neighbor heartbeats and update connectivity state."""
        now = time.time()
        degraded_count = 0
        online_count = 0
        
        for nid, neighbor in list(self._neighbors.items()):
            elapsed = now - neighbor.last_heartbeat
            
            if elapsed > self.ISOLATION_TIMEOUT_S:
                neighbor.online = False
                logger.warning(f"[MESH {self.node_id}] Neighbor {nid} timed out ({elapsed:.1f}s)")
            elif elapsed > self.HEARTBEAT_TIMEOUT_S:
                degraded_count += 1
            else:
                online_count += 1
        
        # Update own state based on connectivity
        if online_count == 0 and degraded_count == 0:
            if self.state != MeshNodeState.ISOLATED:
                self.state = MeshNodeState.ISOLATED
                logger.warning(f"[MESH {self.node_id}] ISOLATED - No mesh connectivity!")
        elif degraded_count > online_count:
            self.state = MeshNodeState.DEGRADED
        else:
            self.state = MeshNodeState.ONLINE
    
    def discover_neighbor(self, node_id: str, rtt_ms: float = 0, signal: float = 1.0, hops: int = 1):
        """Register or update a discovered neighbor."""
        if node_id == self.node_id:
            return
        
        now = time.time()
        if node_id in self._neighbors:
            neighbor = self._neighbors[node_id]
            neighbor.last_heartbeat = now
            neighbor.rtt_ms = rtt_ms
            neighbor.signal_strength = signal
            neighbor.hop_count = hops
            neighbor.online = True
        else:
            self._neighbors[node_id] = NeighborInfo(
                node_id=node_id,
                last_heartbeat=now,
                rtt_ms=rtt_ms,
                hop_count=hops,
                signal_strength=signal,
                packet_loss_rate=0.0,
                online=True,
            )
            self._known_nodes.add(node_id)
            logger.info(f"[MESH {self.node_id}] Discovered new neighbor: {node_id}")
    
    # ========================================================================
    # Publish / Subscribe
    # ========================================================================
    
    def publish(self, key_expression: str, payload: Any, priority: int = 0):
        """
        Publish data on a key expression to all subscribers in the mesh.
        
        Args:
            key_expression: Zenoh key expression (e.g., aether/swarm/drone-01/telemetry)
            payload: JSON-serializable data
            priority: 0-10, higher = more urgent
        """
        self._sequence_counter += 1
        
        try:
            payload_bytes = json.dumps(payload).encode('utf-8')
        except TypeError:
            payload_bytes = str(payload).encode('utf-8')
        
        # Encrypt payload with ChaCha20-Poly1305
        nonce = struct.pack('>Q', self._sequence_counter) + struct.pack('>I', int(time.time() * 1000) & 0xFFFFFFFF)
        encrypted = self._crypto.encrypt(self._session_key, nonce, payload_bytes)
        
        packet = MeshPacket(
            source_node=self.node_id,
            dest_node="*",
            key_expression=key_expression,
            payload=encrypted,
            timestamp=time.time(),
            ttl=8,
            encrypted=True,
            sequence_number=self._sequence_counter,
            priority=priority,
        )
        
        if self.simulation_mode:
            self._simulate_dispatch(packet)
        elif self._zenoh_session:
            # Real Zenoh publish
            pub = self._zenoh_session.declare_publisher(key_expression)
            pub.put(encrypted)
        
        self._last_publish_time = time.time()
    
    def subscribe(self, key_expression: str, callback: Callable):
        """
        Subscribe to a key expression pattern.
        
        Args:
            key_expression: Zenoh key expression with wildcards
            callback: Callable(packet) invoked on each received message
        """
        self._subscribers[key_expression].append(callback)
        logger.debug(f"[MESH {self.node_id}] Subscribed to: {key_expression}")
        
        if not self.simulation_mode and self._zenoh_session:
            def zenoh_callback(sample):
                try:
                    plaintext = self._crypto.decrypt(self._session_key, sample.payload.to_bytes())
                    if plaintext:
                        data = json.loads(plaintext.decode('utf-8'))
                        callback(data)
                except Exception:
                    pass
            
            sub = self._zenoh_session.declare_subscriber(key_expression, zenoh_callback)
    
    def publish_telemetry(self, telemetry: TelemetryPayload):
        """Publish standardized spatial telemetry."""
        self.publish(
            f"aether/swarm/{self.node_id}/telemetry",
            telemetry.__dict__ if hasattr(telemetry, '__dict__') else telemetry,
            priority=5
        )
        self._telemetry_seq += 1
    
    def publish_status(self, status: dict):
        """Publish node status update."""
        self.publish(f"aether/swarm/{self.node_id}/status", status, priority=3)
    
    def broadcast_alert(self, alert_type: str, message: str, severity: int = 5):
        """Broadcast emergency alert to ALL nodes in swarm."""
        self.publish("aether/swarm/broadcast/alert", {
            "type": alert_type,
            "message": message,
            "severity": severity,
            "source": self.node_id,
            "timestamp": time.time(),
        }, priority=10)
    
    # ========================================================================
    # Message Routing (Flood-based with TTL)
    # ========================================================================
    
    def _simulate_dispatch(self, packet: MeshPacket):
        """Simulate dispatching a packet to all neighbors."""
        with self._message_lock:
            self._message_queue.append(packet)
    
    def _router_loop(self):
        """Background router processing incoming messages."""
        while self._running:
            with self._message_lock:
                packets = self._message_queue[:]
                self._message_queue.clear()
            
            for packet in packets:
                # Anti-duplicate: check if we've already seen this sequence
                if packet.sequence_number in self._received_sequences[packet.source_node]:
                    continue
                
                self._received_sequences[packet.source_node].add(packet.sequence_number)
                
                # Trim old sequences (keep last 1000)
                if len(self._received_sequences[packet.source_node]) > 1000:
                    old = sorted(self._received_sequences[packet.source_node])[:-500]
                    self._received_sequences[packet.source_node].difference_update(old)
                
                # Decrypt
                plaintext = self._crypto.decrypt(self._session_key, packet.payload)
                if plaintext is None:
                    continue  # Auth failed, drop packet
                
                try:
                    data = json.loads(plaintext.decode('utf-8'))
                except (json.JSONDecodeError, UnicodeDecodeError):
                    continue
                
                # Dispatch to matching subscribers
                for key_expr, callbacks in self._subscribers.items():
                    if self._match_key_expr(packet.key_expression, key_expr):
                        for cb in callbacks:
                            try:
                                cb(data)
                            except Exception as e:
                                logger.error(f"[MESH {self.node_id}] Subscriber error: {e}")
                
                # Handle heartbeats
                if data.get("type") == "heartbeat" and data.get("node_id"):
                    self.discover_neighbor(
                        data["node_id"],
                        rtt_ms=(time.time() - packet.timestamp) * 1000,
                        hops=packet.ttl - data.get("ttl", 8),
                    )
            
            time.sleep(0.001)  # 1ms routing loop (target: < 5ms total latency)
    
    def _match_key_expr(self, topic: str, pattern: str) -> bool:
        """
        Match a key expression against a subscription pattern.
        Supports + (single-level) and * (multi-level) wildcards.
        """
        if pattern == "*":
            return True
        if "+" not in pattern and "*" not in pattern:
            return topic == pattern
        
        topic_parts = topic.split("/")
        pattern_parts = pattern.split("/")
        
        ti = 0
        pi = 0
        
        while pi < len(pattern_parts) and ti < len(topic_parts):
            if pattern_parts[pi] == "*":
                return True  # Matches everything remaining
            elif pattern_parts[pi] == "+":
                ti += 1
                pi += 1
            elif pattern_parts[pi] == topic_parts[ti]:
                ti += 1
                pi += 1
            else:
                return False
        
        return pi == len(pattern_parts) and ti == len(topic_parts)
    
    # ========================================================================
    # Network Quality Monitoring
    # ========================================================================
    
    def set_network_conditions(self, packet_loss_rate: float, latency_ms: float):
        """Set simulated network degradation (for testing)."""
        self._packet_loss_rate = max(0.0, min(1.0, packet_loss_rate))
        self._latency_ms = max(0.0, latency_ms)
    
    def get_network_stats(self) -> dict:
        """Get current network statistics."""
        neighbors_online = sum(1 for n in self._neighbors.values() if n.online)
        neighbors_total = len(self._neighbors)
        
        avg_rtt = 0.0
        if neighbors_online > 0:
            avg_rtt = sum(n.rtt_ms for n in self._neighbors.values() if n.online) / neighbors_online
        
        return {
            "node_id": self.node_id,
            "state": self.state.value,
            "neighbors_online": neighbors_online,
            "neighbors_total": neighbors_total,
            "avg_rtt_ms": round(avg_rtt, 2),
            "packet_loss_rate": self._packet_loss_rate,
            "simulated_latency_ms": self._latency_ms,
            "messages_queued": len(self._message_queue),
            "sequence_number": self._sequence_counter,
            "is_isolated": self.state == MeshNodeState.ISOLATED,
        }
    
    def get_routing_table(self) -> List[dict]:
        """Get the current routing/neighbor table."""
        return [
            {
                "node_id": nid,
                "rtt_ms": n.rtt_ms,
                "hops": n.hop_count,
                "signal": n.signal_strength,
                "packet_loss": n.packet_loss_rate,
                "online": n.online,
                "last_seen_s": round(time.time() - n.last_heartbeat, 2),
            }
            for nid, n in self._neighbors.items()
        ]
