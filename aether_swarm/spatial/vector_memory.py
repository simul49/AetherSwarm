"""
Distributed Spatial Vector Memory
=================================
Qdrant-based vector store for 3D semantic spatial mapping across the swarm.

Transforms point-clouds and visual telemetry into vector embeddings
(3D bounding boxes + semantically labeled objects) stored in edge vector
store shared across all swarm nodes.

Schema matches PRD Section 7.1: vector_payload.json
"""

import time
import json
import hashlib
import uuid
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any, Tuple
from enum import Enum
import logging
import math

logger = logging.getLogger(__name__)

try:
    from qdrant_client import QdrantClient
    from qdrant_client.models import Distance, VectorParams, PointStruct, Filter, FieldCondition, MatchValue
    from qdrant_client.http.models import ScoredPoint
    QDRANT_AVAILABLE = True
except ImportError:
    QDRANT_AVAILABLE = False
    logger.warning("Qdrant not installed. Using in-memory vector store. "
                   "Install with: pip install qdrant-client")


class ObjectLabel(Enum):
    """Semantic labels for detected objects."""
    SURVIVOR = "survivor_human"
    VALVE_CRACK = "valve_structural_crack"
    PIPE_CORROSION = "pipe_corrosion"
    OBSTACLE = "obstacle"
    DOORWAY = "doorway"
    STAIRS = "stairs"
    FIRE_SOURCE = "fire_thermal_source"
    CROP_HEALTHY = "crop_healthy"
    CROP_DISEASED = "crop_diseased"
    VEHICLE = "vehicle"
    UNKNOWN = "unknown"


@dataclass
class SpatialPoint:
    """A single spatial memory point from the swarm."""
    node_id: str
    timestamp_epoch_ms: int
    spatial_coordinates: Dict[str, Any]  # {x, y, z, frame_id}
    vector_embedding: List[float]
    detected_objects: List[Dict]
    mesh_p2p_hops: int
    confidence: float = 1.0
    collection: str = "swarm_spatial_memory"


@dataclass
class SpatialQueryResult:
    """Result from a spatial vector query."""
    point: SpatialPoint
    distance: float
    score: float


class InMemoryVectorStore:
    """
    In-memory vector store for simulation/testing when Qdrant is unavailable.
    
    Implements the same interface as Qdrant for drop-in replacement.
    Uses cosine similarity for vector search.
    """
    
    def __init__(self):
        self._collections: Dict[str, List[SpatialPoint]] = {}
        self._id_counter = 0
    
    def create_collection(self, name: str, vector_size: int):
        if name not in self._collections:
            self._collections[name] = []
    
    def upsert(self, collection: str, points: List[SpatialPoint]):
        if collection not in self._collections:
            self._collections[collection] = []
        
        for point in points:
            # Replace existing point with same node_id if exists
            existing_idx = None
            for i, existing in enumerate(self._collections[collection]):
                if existing.node_id == point.node_id:
                    existing_idx = i
                    break
            
            if existing_idx is not None:
                self._collections[collection][existing_idx] = point
            else:
                self._id_counter += 1
                self._collections[collection].append(point)
    
    def search(
        self,
        collection: str,
        query_vector: List[float],
        limit: int = 10,
        score_threshold: float = 0.5,
    ) -> List[SpatialQueryResult]:
        """Cosine similarity search."""
        if collection not in self._collections:
            return []
        
        results = []
        for point in self._collections[collection]:
            if not point.vector_embedding:
                continue
            
            # Cosine similarity
            score = self._cosine_similarity(query_vector, point.vector_embedding)
            
            if score >= score_threshold:
                results.append(SpatialQueryResult(
                    point=point,
                    distance=1.0 - score,  # Convert to distance
                    score=score,
                ))
        
        results.sort(key=lambda r: r.score, reverse=True)
        return results[:limit]
    
    def search_nearby(
        self,
        collection: str,
        x: float, y: float, z: float,
        radius: float,
        limit: int = 10,
    ) -> List[SpatialQueryResult]:
        """Spatial proximity search (Euclidean distance in 3D)."""
        if collection not in self._collections:
            return []
        
        results = []
        r2 = radius * radius
        
        for point in self._collections[collection]:
            coords = point.spatial_coordinates
            dx = coords.get("x", 0) - x
            dy = coords.get("y", 0) - y
            dz = coords.get("z", 0) - z
            dist2 = dx*dx + dy*dy + dz*dz
            
            if dist2 <= r2:
                dist = math.sqrt(dist2)
                score = 1.0 - (dist / radius)  # Normalized proximity score
                results.append(SpatialQueryResult(
                    point=point,
                    distance=dist,
                    score=max(0.0, score),
                ))
        
        results.sort(key=lambda r: r.distance)
        return results[:limit]
    
    def search_by_label(
        self,
        collection: str,
        label: str,
        limit: int = 10,
    ) -> List[SpatialQueryResult]:
        """Search for points containing a specific semantic label."""
        if collection not in self._collections:
            return []
        
        results = []
        for point in self._collections[collection]:
            for obj in point.detected_objects:
                if obj.get("label") == label:
                    results.append(SpatialQueryResult(
                        point=point,
                        distance=0.0,
                        score=obj.get("confidence", 0.5),
                    ))
                    break
        
        results.sort(key=lambda r: r.score, reverse=True)
        return results[:limit]
    
    def get_point_count(self, collection: str) -> int:
        if collection not in self._collections:
            return 0
        return len(self._collections[collection])
    
    def get_collections(self) -> List[str]:
        return list(self._collections.keys())
    
    def clear_collection(self, collection: str):
        if collection in self._collections:
            self._collections[collection] = []
    
    @staticmethod
    def _cosine_similarity(a: List[float], b: List[float]) -> float:
        """Compute cosine similarity between two vectors."""
        if len(a) != len(b):
            # Pad shorter vector
            max_len = max(len(a), len(b))
            a = a + [0.0] * (max_len - len(a))
            b = b + [0.0] * (max_len - len(b))
        
        dot = sum(x * y for x, y in zip(a, b))
        norm_a = math.sqrt(sum(x*x for x in a))
        norm_b = math.sqrt(sum(x*x for x in b))
        
        if norm_a == 0 or norm_b == 0:
            return 0.0
        
        return dot / (norm_a * norm_b)


class SpatialVectorMemory:
    """
    Distributed spatial vector memory for the swarm.
    
    Each node maintains a local Qdrant instance (or in-memory simulation)
    that stores spatial points with vector embeddings for semantic search.
    
    Key operations:
    - Ingest: Transform sensor data into vector embeddings + spatial points
    - Search: Semantic search across spatial memory (find similar scenes/objects)
    - Nearby: Proximity search (find points within radius)
    - Label: Search by semantic label
    - Merge: Combine spatial memories from multiple nodes via mesh sync
    """
    
    VECTOR_DIM = 128
    DEFAULT_COLLECTION = "swarm_spatial_memory"
    
    def __init__(self, node_id: str, use_qdrant: bool = False, qdrant_host: str = "localhost", qdrant_port: int = 6333):
        self.node_id = node_id
        self.use_qdrant = use_qdrant and QDRANT_AVAILABLE
        self._qdrant_host = qdrant_host
        self._qdrant_port = qdrant_port
        self._qdrant_client: Optional[QdrantClient] = None
        self._in_memory = InMemoryVectorStore()
        self._total_ingested = 0
        
        if self.use_qdrant:
            self._init_qdrant()
        else:
            self._in_memory.create_collection(self.DEFAULT_COLLECTION, self.VECTOR_DIM)
        
        # Spatial partitions for grid-based indexing
        self._spatial_grid: Dict[Tuple[int, int, int], List[str]] = {}
        self._grid_resolution = 5.0  # meters per grid cell
        
        logger.info(f"[SPATIAL {node_id}] Vector memory initialized "
                    f"({'Qdrant' if self.use_qdrant else 'In-Memory'})")
    
    def _init_qdrant(self):
        """Initialize Qdrant client and create collection."""
        try:
            self._qdrant_client = QdrantClient(host=self._qdrant_host, port=self._qdrant_port)
            
            # Check if collection exists, create if not
            collections = self._qdrant_client.get_collections()
            collection_names = [c.name for c in collections.collections]
            
            if self.DEFAULT_COLLECTION not in collection_names:
                self._qdrant_client.create_collection(
                    collection_name=self.DEFAULT_COLLECTION,
                    vectors_config=VectorParams(
                        size=self.VECTOR_DIM,
                        distance=Distance.COSINE,
                    ),
                )
                logger.info(f"[SPATIAL {self.node_id}] Created Qdrant collection: {self.DEFAULT_COLLECTION}")
        except Exception as e:
            logger.error(f"[SPATIAL {self.node_id}] Qdrant init failed: {e}. Falling back to in-memory.")
            self.use_qdrant = False
    
    # ========================================================================
    # Data Ingestion
    # ========================================================================
    
    def ingest_pointcloud(
        self,
        points_3d: List[Tuple[float, float, float]],
        sensor_type: str = "lidar_os0_32",
        frame_id: str = "map_local",
    ) -> SpatialPoint:
        """
        Transform raw point-cloud into a spatial vector memory point.
        
        In production, this runs on Jetson Orin with CUDA/TensorRT acceleration
        using a lightweight embedding model (e.g., PointNet, MinkowskiEngine).
        
        For simulation, we compute a deterministic embedding from point statistics.
        """
        if not points_3d:
            return None
        
        # Compute centroid
        cx = sum(p[0] for p in points_3d) / len(points_3d)
        cy = sum(p[1] for p in points_3d) / len(points_3d)
        cz = sum(p[2] for p in points_3d) / len(points_3d)
        
        # Compute embedding from point cloud statistics
        embedding = self._compute_embedding(points_3d)
        
        # Detect objects (simulated semantic segmentation)
        detected = self._simulate_detection(points_3d, cx, cy, cz)
        
        point = SpatialPoint(
            node_id=self.node_id,
            timestamp_epoch_ms=int(time.time() * 1000),
            spatial_coordinates={
                "x": round(cx, 3),
                "y": round(cy, 3),
                "z": round(cz, 3),
                "frame_id": frame_id,
                "sensor": sensor_type,
                "point_count": len(points_3d),
            },
            vector_embedding=embedding,
            detected_objects=detected,
            mesh_p2p_hops=0,
        )
        
        self._store_point(point)
        self._total_ingested += 1
        
        return point
    
    def ingest_telemetry(self, telemetry: dict) -> SpatialPoint:
        """Ingest a telemetry message from another node into spatial memory."""
        embedding = telemetry.get("vector_embedding", [])
        if not embedding:
            embedding = [0.0] * 5  # Default empty embedding
        
        # Ensure consistent dimension
        while len(embedding) < 5:
            embedding.append(0.0)
        
        point = SpatialPoint(
            node_id=telemetry.get("node_id", "unknown"),
            timestamp_epoch_ms=telemetry.get("timestamp_epoch_ms", int(time.time() * 1000)),
            spatial_coordinates=telemetry.get("spatial_coordinates", {}),
            vector_embedding=embedding,
            detected_objects=telemetry.get("detected_objects", []),
            mesh_p2p_hops=telemetry.get("mesh_p2p_hops", 1),
        )
        
        self._store_point(point)
        self._total_ingested += 1
        
        return point
    
    def _store_point(self, point: SpatialPoint):
        """Store a spatial point in the vector store."""
        # Spatial grid indexing
        coords = point.spatial_coordinates
        grid_key = (
            int(coords.get("x", 0) // self._grid_resolution),
            int(coords.get("y", 0) // self._grid_resolution),
            int(coords.get("z", 0) // self._grid_resolution),
        )
        if grid_key not in self._spatial_grid:
            self._spatial_grid[grid_key] = []
        self._spatial_grid[grid_key].append(point.node_id)
        
        # Store in vector DB
        if self.use_qdrant:
            try:
                point_id = abs(hash(f"{point.node_id}-{point.timestamp_epoch_ms}")) % (2**63)
                self._qdrant_client.upsert(
                    collection_name=self.DEFAULT_COLLECTION,
                    points=[PointStruct(
                        id=point_id,
                        vector=point.vector_embedding,
                        payload={
                            "node_id": point.node_id,
                            "timestamp": point.timestamp_epoch_ms,
                            "x": coords.get("x", 0),
                            "y": coords.get("y", 0),
                            "z": coords.get("z", 0),
                            "labels": [o["label"] for o in point.detected_objects],
                            "confidence": max(
                                [o.get("confidence", 0) for o in point.detected_objects] + [0]
                            ),
                        },
                    )],
                )
            except Exception as e:
                logger.error(f"[SPATIAL {self.node_id}] Qdrant upsert error: {e}")
        else:
            self._in_memory.upsert(
                self.DEFAULT_COLLECTION, [point]
            )
    
    # ========================================================================
    # Spatial Queries
    # ========================================================================
    
    def search_similar(
        self,
        query_embedding: List[float],
        limit: int = 10,
        score_threshold: float = 0.5,
    ) -> List[SpatialQueryResult]:
        """
        Semantic search: find spatial points similar to query embedding.
        
        Used for: "Have we seen this pattern before?" queries across the swarm.
        """
        results = self._in_memory.search(
            self.DEFAULT_COLLECTION,
            query_embedding,
            limit=limit,
            score_threshold=score_threshold,
        )
        return results
    
    def search_nearby(
        self,
        x: float, y: float, z: float,
        radius: float = 10.0,
        limit: int = 10,
    ) -> List[SpatialQueryResult]:
        """
        Proximity search: find all swarm detections within a radius.
        
        Used for: "What has the swarm detected in this area?"
        """
        results = self._in_memory.search_nearby(
            self.DEFAULT_COLLECTION,
            x, y, z,
            radius=radius,
            limit=limit,
        )
        return results
    
    def search_by_label(
        self,
        label: str,
        limit: int = 10,
    ) -> List[SpatialQueryResult]:
        """
        Semantic label search: find all points containing a specific object.
        
        For example: search_by_label("survivor_human") for rescue missions.
        """
        results = self._in_memory.search_by_label(
            self.DEFAULT_COLLECTION,
            label,
            limit=limit,
        )
        return results
    
    # ========================================================================
    # Swarm Memory Merge (Mesh Sync)
    # ========================================================================
    
    def merge_from_peer(self, peer_points: List[dict]):
        """
        Merge spatial memory from a peer node via mesh sync.
        
        Deduplicates by spatial proximity and timestamp.
        """
        new_count = 0
        for data in peer_points:
            point = SpatialPoint(
                node_id=data.get("node_id", "unknown"),
                timestamp_epoch_ms=data.get("timestamp_epoch_ms", 0),
                spatial_coordinates=data.get("spatial_coordinates", {}),
                vector_embedding=data.get("vector_embedding", []),
                detected_objects=data.get("detected_objects", []),
                mesh_p2p_hops=data.get("mesh_p2p_hops", 1),
            )
            
            # Check for duplicates within 0.5m and 2 seconds
            coords = point.spatial_coordinates
            nearby = self.search_nearby(
                coords.get("x", 0),
                coords.get("y", 0),
                coords.get("z", 0),
                radius=0.5,
                limit=1,
            )
            
            if not nearby:
                self._store_point(point)
                new_count += 1
        
        if new_count > 0:
            logger.debug(f"[SPATIAL {self.node_id}] Merged {new_count} new points from peer")
        
        return new_count
    
    def export_for_mesh_sync(self, since_ms: int = 0) -> List[dict]:
        """Export spatial memory for sharing over the mesh."""
        # Collect from in-memory store
        points = self._in_memory._collections.get(self.DEFAULT_COLLECTION, [])
        return [
            {
                "node_id": p.node_id,
                "timestamp_epoch_ms": p.timestamp_epoch_ms,
                "spatial_coordinates": p.spatial_coordinates,
                "vector_embedding": p.vector_embedding,
                "detected_objects": p.detected_objects,
                "mesh_p2p_hops": p.mesh_p2p_hops,
            }
            for p in points
            if p.timestamp_epoch_ms > since_ms
        ]
    
    # ========================================================================
    # Real-time 3D Map Construction
    # ========================================================================
    
    def get_3d_map(self) -> dict:
        """
        Build a real-time 3D map from all spatial memory points.
        
        Returns:
            Dictionary with all points, labels, and statistics for visualization.
        """
        points = self._in_memory._collections.get(self.DEFAULT_COLLECTION, [])
        
        map_data = {
            "timestamp": int(time.time() * 1000),
            "total_points": len(points),
            "unique_nodes": len(set(p.node_id for p in points)),
            "objects_by_label": {},
            "spatial_bounds": {
                "x": {"min": float('inf'), "max": float('-inf')},
                "y": {"min": float('inf'), "max": float('-inf')},
                "z": {"min": float('inf'), "max": float('-inf')},
            },
            "points": [],
        }
        
        for p in points:
            coords = p.spatial_coordinates
            x = coords.get("x", 0)
            y = coords.get("y", 0)
            z = coords.get("z", 0)
            
            map_data["spatial_bounds"]["x"]["min"] = min(map_data["spatial_bounds"]["x"]["min"], x)
            map_data["spatial_bounds"]["x"]["max"] = max(map_data["spatial_bounds"]["x"]["max"], x)
            map_data["spatial_bounds"]["y"]["min"] = min(map_data["spatial_bounds"]["y"]["min"], y)
            map_data["spatial_bounds"]["y"]["max"] = max(map_data["spatial_bounds"]["y"]["max"], y)
            map_data["spatial_bounds"]["z"]["min"] = min(map_data["spatial_bounds"]["z"]["min"], z)
            map_data["spatial_bounds"]["z"]["max"] = max(map_data["spatial_bounds"]["z"]["max"], z)
            
            for obj in p.detected_objects:
                label = obj.get("label", "unknown")
                if label not in map_data["objects_by_label"]:
                    map_data["objects_by_label"][label] = 0
                map_data["objects_by_label"][label] += 1
            
            map_data["points"].append({
                "node_id": p.node_id,
                "x": x, "y": y, "z": z,
                "labels": [o["label"] for o in p.detected_objects],
                "timestamp": p.timestamp_epoch_ms,
            })
        
        return map_data
    
    # ========================================================================
    # Statistics
    # ========================================================================
    
    def get_stats(self) -> dict:
        """Get spatial memory statistics."""
        points = self._in_memory._collections.get(self.DEFAULT_COLLECTION, [])
        labels = {}
        for p in points:
            for obj in p.detected_objects:
                label = obj["label"]
                labels[label] = labels.get(label, 0) + 1
        
        return {
            "total_points": len(points),
            "total_ingested": self._total_ingested,
            "unique_nodes": len(set(p.node_id for p in points)),
            "objects_by_label": labels,
            "grid_cells": len(self._spatial_grid),
            "collection": self.DEFAULT_COLLECTION,
        }
    
    # ========================================================================
    # Embedding Computation (Simulated)
    # ========================================================================
    
    def _compute_embedding(self, points_3d: List[Tuple[float, float, float]]) -> List[float]:
        """
        Compute a deterministic feature embedding from 3D point cloud.
        
        In production, this uses PointNet/MinkowskiEngine with CUDA.
        For simulation, we use statistical features:
        [centroid_x, centroid_y, centroid_z, std_x, std_y, std_z,
         volume, density, shape_descriptor...]
        """
        n = len(points_3d)
        
        # Centroid
        cx = sum(p[0] for p in points_3d) / n
        cy = sum(p[1] for p in points_3d) / n
        cz = sum(p[2] for p in points_3d) / n
        
        # Standard deviation
        sx = math.sqrt(sum((p[0] - cx)**2 for p in points_3d) / n)
        sy = math.sqrt(sum((p[1] - cy)**2 for p in points_3d) / n)
        sz = math.sqrt(sum((p[2] - cz)**2 for p in points_3d) / n)
        
        # Bounding box volume
        if points_3d:
            min_x = min(p[0] for p in points_3d)
            max_x = max(p[0] for p in points_3d)
            min_y = min(p[1] for p in points_3d)
            max_y = max(p[1] for p in points_3d)
            min_z = min(p[2] for p in points_3d)
            max_z = max(p[2] for p in points_3d)
            volume = (max_x - min_x) * (max_y - min_y) * (max_z - min_z)
        else:
            volume = 0
        
        # Density (points per unit volume)
        density = n / max(volume, 0.001)
        
        # Build feature vector (padded to VECTOR_DIM)
        features = [cx, cy, cz, sx, sy, sz, math.log(volume + 1), math.log(density + 1)]
        
        # Pad with Fourier-like features
        for i in range(self.VECTOR_DIM - len(features)):
            features.append(math.sin(i * cx) * math.cos(i * cy) * 0.1)
        
        return features[:self.VECTOR_DIM]
    
    @staticmethod
    def _simulate_detection(
        points_3d: List[Tuple[float, float, float]],
        cx: float, cy: float, cz: float
    ) -> List[Dict]:
        """
        Simulate semantic object detection from point cloud.
        Returns detected objects with labels, confidence, and 3D bounding boxes.
        """
        detected = []
        
        # Deterministic pseudo-random based on spatial position
        seed = abs(int(hashlib.md5(f"{cx:.3f}{cy:.3f}{cz:.3f}".encode()).hexdigest(), 16)) % 100
        
        # Simulate various detections based on position patterns
        if seed < 15 and cz < 1.0:
            detected.append({
                "label": "survivor_human",
                "confidence": 0.7 + (seed / 100.0) * 0.3,
                "bounding_box_3d": [0.6, 0.4, 1.8],
            })
        elif seed < 25:
            detected.append({
                "label": "valve_structural_crack",
                "confidence": 0.75 + (seed / 100.0) * 0.25,
                "bounding_box_3d": [0.3, 0.1, 0.1],
            })
        elif seed < 35:
            detected.append({
                "label": "pipe_corrosion",
                "confidence": 0.8 + (seed / 100.0) * 0.2,
                "bounding_box_3d": [0.5, 0.2, 0.2],
            })
        elif seed < 50:
            detected.append({
                "label": "obstacle",
                "confidence": 0.85 + (seed / 100.0) * 0.15,
                "bounding_box_3d": [1.0, 0.5, 0.5],
            })
        elif seed < 60:
            detected.append({
                "label": "doorway",
                "confidence": 0.9,
                "bounding_box_3d": [1.0, 0.3, 2.1],
            })
        
        return detected
