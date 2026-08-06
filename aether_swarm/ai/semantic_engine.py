"""
Semantic Reasoning Engine for Swarm Spatial Memory
===================================================
Bridges raw spatial vector memory with AI-powered semantic understanding.

Capabilities:
- Scene understanding: "What's happening in this area?"
- Object relationship reasoning: "Are these survivors in danger?"
- Anomaly classification: deep analysis of sensor anomalies
- Task prioritization: AI-assisted triage of detected findings
- Natural language memory query: "Find all areas with fire risk"
"""

import time
import json
import logging
import threading
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, field
from enum import Enum

logger = logging.getLogger(__name__)


class AnalysisPriority(Enum):
    """Priority levels for semantic analysis results."""
    CRITICAL = 10   # Immediate action required (life safety)
    HIGH = 8        # Mission-critical finding
    MEDIUM = 5      # Notable observation
    LOW = 3         # Informational
    INFO = 1        # Background context


@dataclass
class SemanticInsight:
    """A single semantic insight from spatial memory analysis."""
    insight_id: str
    priority: AnalysisPriority
    title: str
    description: str
    related_objects: List[str]
    spatial_location: Dict[str, float]
    recommended_behavior: Optional[str] = None
    confidence: float = 1.0
    timestamp: float = field(default_factory=time.time)


@dataclass
class SceneAnalysis:
    """Complete analysis of a spatial scene."""
    scene_id: str
    timestamp: float
    location: Dict[str, float]
    object_count: int
    object_labels: Dict[str, int]
    insights: List[SemanticInsight]
    summary: str
    ai_generated: bool = False
    provider_used: Optional[str] = None
    latency_ms: float = 0.0


class SemanticEngine:
    """
    Semantic reasoning layer for AetherSwarm spatial memory.
    
    Works in two modes:
    1. **Rule-based** (always available): Pattern matching, statistical analysis
    2. **AI-enhanced** (when providers available): Deep semantic understanding
    
    The engine queries spatial memory, combines with current sensor data,
    and produces actionable insights for the swarm.
    """
    
    def __init__(self, node_id: str):
        self.node_id = node_id
        self._insights: List[SemanticInsight] = []
        self._scene_analyses: Dict[str, SceneAnalysis] = {}
        self._insight_counter = 0
        
        # AI provider (lazy loaded)
        self._ai = None
        
        # Analysis history for context
        self._recent_scenes: List[SceneAnalysis] = []
        self._max_recent = 20
        
        # Statistics
        self._purely_rule_based = 0
        self._ai_enhanced = 0
        
        logger.info(f"[SEMANTIC {node_id}] Engine initialized "
                   f"(AI: {'available' if self._init_ai() else 'rule-based only'})")
    
    def _init_ai(self) -> bool:
        """Try to initialize AI provider."""
        try:
            from .providers import get_ai_provider
            self._ai = get_ai_provider()
            return self._ai.is_available
        except Exception as e:
            logger.debug(f"[SEMANTIC {self.node_id}] AI not available: {e}")
            return False
    
    # ========================================================================
    # Scene Analysis
    # ========================================================================
    
    def analyze_scene(
        self,
        spatial_points: List[Dict],
        mission_context: str = "",
        use_ai: bool = True,
    ) -> SceneAnalysis:
        """
        Analyze a spatial scene from detected objects.
        
        Args:
            spatial_points: List of spatial memory points with detected objects
            mission_context: Current mission type/context
            use_ai: Whether to use AI enhancement if available
        
        Returns:
            SceneAnalysis with insights and summary.
        """
        start_time = time.time()
        
        # Extract objects
        all_objects = []
        object_labels: Dict[str, int] = {}
        
        for pt in spatial_points:
            coords = pt.get("spatial_coordinates", {})
            for obj in pt.get("detected_objects", []):
                obj_with_pos = {
                    **obj,
                    "position": {
                        "x": coords.get("x", 0),
                        "y": coords.get("y", 0),
                        "z": coords.get("z", 0),
                    },
                    "node_id": pt.get("node_id", "unknown"),
                }
                all_objects.append(obj_with_pos)
                
                label = obj.get("label", "unknown")
                object_labels[label] = object_labels.get(label, 0) + 1
        
        # Compute centroid
        cx = 0.0
        cy = 0.0
        cz = 0.0
        if all_objects:
            for obj in all_objects:
                cx += obj["position"]["x"]
                cy += obj["position"]["y"]
                cz += obj["position"]["z"]
            cx /= len(all_objects)
            cy /= len(all_objects)
            cz /= len(all_objects)
        
        # Rule-based analysis
        insights = self._rule_based_analysis(all_objects, object_labels, mission_context)
        
        # AI-enhanced analysis
        ai_summary = None
        provider_used = None
        
        if use_ai and self._ai and self._ai.is_available and all_objects:
            try:
                ai_result = self._ai.analyze_spatial_scene(all_objects, mission_context)
                if ai_result:
                    ai_summary = ai_result
                    provider_used = self._ai.online_providers[0] if self._ai.online_providers else "unknown"
                    self._ai_enhanced += 1
                    
                    # Extract additional AI insights
                    ai_insights = self._ai_parse_insights(ai_result, all_objects)
                    insights.extend(ai_insights)
            except Exception as e:
                logger.debug(f"[SEMANTIC {self.node_id}] AI analysis failed: {e}")
                self._purely_rule_based += 1
        else:
            self._purely_rule_based += 1
        
        # Generate summary
        if ai_summary:
            summary = ai_summary
        else:
            summary = self._rule_based_summary(object_labels, insights)
        
        analysis = SceneAnalysis(
            scene_id=f"scene-{time.time():.0f}-{self._insight_counter}",
            timestamp=time.time(),
            location={"x": round(cx, 2), "y": round(cy, 2), "z": round(cz, 2)},
            object_count=len(all_objects),
            object_labels=object_labels,
            insights=insights,
            summary=summary,
            ai_generated=ai_summary is not None,
            provider_used=provider_used,
            latency_ms=(time.time() - start_time) * 1000,
        )
        
        # Store
        scene_key = f"{self.node_id}-{analysis.scene_id}"
        self._scene_analyses[scene_key] = analysis
        self._recent_scenes.append(analysis)
        if len(self._recent_scenes) > self._max_recent:
            self._recent_scenes.pop(0)
        
        # Store unique insights
        for insight in insights:
            if not any(i.title == insight.title for i in self._insights[-100:]):
                self._insight_counter += 1
                self._insights.append(insight)
        
        # Trim insights
        if len(self._insights) > 500:
            self._insights = self._insights[-500:]
        
        return analysis
    
    def query_memory(
        self,
        question: str,
        spatial_memory,  # SpatialVectorMemory instance
    ) -> Optional[str]:
        """
        Query spatial memory with natural language.
        
        Uses AI to convert natural language to spatial query parameters,
        then queries the vector store.
        
        Args:
            question: Natural language question (e.g., "Where are the survivors?")
            spatial_memory: SpatialVectorMemory instance to query
        
        Returns:
            Natural language answer.
        """
        if not self._ai or not self._ai.is_available:
            return self._rule_based_query(question, spatial_memory)
        
        try:
            # First, parse the question to extract search intent
            parsed = self._ai.parse_task_description(
                f"Parse this spatial query: {question}"
            )
            
            # Search spatial memory for relevant objects
            results = self._search_spatial(question, parsed, spatial_memory)
            
            if not results:
                return "No matching spatial memory found."
            
            # Format results for AI
            result_str = "\n".join(
                f"- {r.get('label', 'object')} at ({r.get('x',0)}, {r.get('y',0)}, {r.get('z',0)})"
                for r in results[:20]
            )
            
            response = self._ai.chat(
                f"Question: {question}\n\nSpatial memory results:\n{result_str}\n\n"
                "Answer the question concisely based on these results.",
                system="You are a spatial memory query assistant for a robot swarm.",
                temperature=0.2,
                max_tokens=256,
            )
            
            return response.content if response else "Unable to process query."
            
        except Exception as e:
            logger.warning(f"[SEMANTIC {self.node_id}] Query error: {e}")
            return self._rule_based_query(question, spatial_memory)
    
    # ========================================================================
    # Anomaly Classification
    # ========================================================================
    
    def classify_anomaly(
        self,
        sensor_data: Dict[str, Any],
        spatial_context: Optional[List[Dict]] = None,
    ) -> SemanticInsight:
        """
        Deep classification of a sensor anomaly.
        
        Args:
            sensor_data: Anomalous sensor readings
            spatial_context: Nearby spatial memory points for context
        
        Returns:
            SemanticInsight with classification and recommended action.
        """
        start_time = time.time()
        
        # Try AI classification first
        if self._ai and self._ai.is_available:
            try:
                ai_result = self._ai.classify_anomaly(sensor_data)
                if ai_result:
                    self._insight_counter += 1
                    insight = SemanticInsight(
                        insight_id=f"insight-{self._insight_counter}",
                        priority=self._map_severity(ai_result.get("severity", 5)),
                        title=ai_result.get("classification", "unknown"),
                        description=ai_result.get("explanation", "Anomaly detected"),
                        related_objects=[],
                        spatial_location={
                            "x": sensor_data.get("x", 0),
                            "y": sensor_data.get("y", 0),
                            "z": sensor_data.get("z", 0),
                        },
                        recommended_behavior=ai_result.get("recommended_action"),
                        confidence=ai_result.get("confidence", 0.5),
                    )
                    self._insights.append(insight)
                    return insight
            except Exception:
                pass
        
        # Fallback to rule-based classification
        return self._rule_based_anomaly(sensor_data)
    
    # ========================================================================
    # Rule-Based Analysis (Always Available)
    # ========================================================================
    
    def _rule_based_analysis(
        self,
        objects: List[Dict],
        labels: Dict[str, int],
        mission: str,
    ) -> List[SemanticInsight]:
        """Pattern-matching analysis of detected objects."""
        insights = []
        
        # Survivor detection (highest priority)
        if labels.get("survivor_human", 0) > 0:
            count = labels["survivor_human"]
            insights.append(SemanticInsight(
                insight_id=f"rule-{self._insight_counter + len(insights)}",
                priority=AnalysisPriority.CRITICAL,
                title=f"{count} Survivor{'s' if count > 1 else ''} Detected",
                description=f"Thermal scan detected {count} potential human survivor{'s' if count > 1 else ''}. "
                            f"Immediate rescue coordination required.",
                related_objects=["survivor_human"],
                spatial_location=self._get_centroid(objects, "survivor_human"),
                recommended_behavior="survivor_search",
                confidence=0.85,
            ))
        
        # Fire/thermal danger
        if labels.get("fire_thermal_source", 0) > 0:
            count = labels["fire_thermal_source"]
            insights.append(SemanticInsight(
                insight_id=f"rule-{self._insight_counter + len(insights)}",
                priority=AnalysisPriority.CRITICAL,
                title=f"Fire/Thermal Source Detected",
                description=f"{count} thermal hotspot{'s' if count > 1 else ''} detected. "
                            f"Evacuation and fire suppression may be needed.",
                related_objects=["fire_thermal_source"],
                spatial_location=self._get_centroid(objects, "fire_thermal_source"),
                confidence=0.80,
            ))
        
        # Structural damage
        crack_count = labels.get("valve_structural_crack", 0) + labels.get("pipe_corrosion", 0)
        if crack_count > 0:
            insights.append(SemanticInsight(
                insight_id=f"rule-{self._insight_counter + len(insights)}",
                priority=AnalysisPriority.HIGH,
                title=f"Structural Damage Found",
                description=f"{crack_count} instance{'s' if crack_count > 1 else ''} of cracks/corrosion detected. "
                            f"Recommend detailed structural inspection.",
                related_objects=["valve_structural_crack", "pipe_corrosion"],
                spatial_location=self._get_centroid(objects, "valve_structural_crack"),
                recommended_behavior="structural_inspect",
                confidence=0.75,
            ))
        
        # Crop disease (agriculture)
        if labels.get("crop_diseased", 0) > 0:
            count = labels["crop_diseased"]
            insights.append(SemanticInsight(
                insight_id=f"rule-{self._insight_counter + len(insights)}",
                priority=AnalysisPriority.MEDIUM,
                title=f"Crop Disease Detected",
                description=f"{count} area{'s' if count > 1 else ''} with crop disease indicators. "
                            f"Targeted pesticide application recommended.",
                related_objects=["crop_diseased"],
                spatial_location=self._get_centroid(objects, "crop_diseased"),
                recommended_behavior="pesticide_dose",
                confidence=0.70,
            ))
        
        # Obstacles
        if labels.get("obstacle", 0) > 3:
            count = labels["obstacle"]
            insights.append(SemanticInsight(
                insight_id=f"rule-{self._insight_counter + len(insights)}",
                priority=AnalysisPriority.MEDIUM,
                title=f"Dense Obstacle Field",
                description=f"{count} obstacles detected in close proximity. "
                            f"Navigation may be challenging.",
                related_objects=["obstacle"],
                spatial_location=self._get_centroid(objects, "obstacle"),
                recommended_behavior="obstacle_avoidance",
                confidence=0.90,
            ))
        
        # General observation if nothing specific found
        if not insights:
            total = sum(labels.values())
            if total > 0:
                insights.append(SemanticInsight(
                    insight_id=f"rule-{self._insight_counter + len(insights)}",
                    priority=AnalysisPriority.LOW,
                    title="Area Scanned Successfully",
                    description=f"Scanned scene with {total} objects across "
                                f"{len(labels)} categories. No critical findings.",
                    related_objects=list(labels.keys()),
                    spatial_location={"x": 0, "y": 0, "z": 0},
                    confidence=1.0,
                ))
        
        return insights
    
    def _rule_based_anomaly(self, sensor_data: Dict) -> SemanticInsight:
        """Rule-based anomaly classification."""
        anomaly_type = sensor_data.get("type", "unknown")
        value = sensor_data.get("value", 0)
        
        # Thermal anomaly
        if anomaly_type == "thermal" and value > 0.7:
            classification = "thermal_anomaly"
            desc = f"Strong thermal signature ({value:.0%}) detected"
            behavior = "survivor_search"
            priority = AnalysisPriority.CRITICAL
        elif anomaly_type == "thermal" and value > 0.3:
            classification = "thermal_anomaly"
            desc = f"Weak thermal signature ({value:.0%}) detected"
            behavior = "survivor_search"
            priority = AnalysisPriority.HIGH
        
        # Structural anomaly
        elif anomaly_type in ("anomaly", "structural") and value > 0.5:
            classification = "structural_crack"
            desc = f"Structural anomaly ({value:.0%}) detected"
            behavior = "structural_inspect"
            priority = AnalysisPriority.HIGH
        
        # Obstacle
        elif anomaly_type == "obstacle" and value < 0.2:
            classification = "obstacle"
            desc = f"Nearby obstacle at critical distance"
            behavior = "obstacle_avoidance"
            priority = AnalysisPriority.HIGH
        
        else:
            classification = "unknown"
            desc = f"Unclassified anomaly: {anomaly_type} = {value:.2%}"
            behavior = None
            priority = AnalysisPriority.LOW
        
        self._insight_counter += 1
        insight = SemanticInsight(
            insight_id=f"insight-{self._insight_counter}",
            priority=priority,
            title=classification,
            description=desc,
            related_objects=[],
            spatial_location={
                "x": sensor_data.get("x", 0),
                "y": sensor_data.get("y", 0),
                "z": sensor_data.get("z", 0),
            },
            recommended_behavior=behavior,
            confidence=0.6,
        )
        self._insights.append(insight)
        return insight
    
    def _rule_based_query(self, question: str, spatial_memory) -> str:
        """Fallback rule-based spatial query."""
        question_lower = question.lower()
        
        # Simple keyword matching
        if "survivor" in question_lower or "human" in question_lower:
            results = spatial_memory.search_by_label("survivor_human", limit=10)
        elif "crack" in question_lower or "damage" in question_lower:
            results = spatial_memory.search_by_label("valve_structural_crack", limit=10)
        elif "fire" in question_lower or "thermal" in question_lower:
            results = spatial_memory.search_by_label("fire_thermal_source", limit=10)
        elif "obstacle" in question_lower:
            results = spatial_memory.search_by_label("obstacle", limit=10)
        elif "disease" in question_lower or "crop" in question_lower:
            results = spatial_memory.search_by_label("crop_diseased", limit=10)
        else:
            return "Please specify what you're looking for (survivors, damage, fire, obstacles, crops)."
        
        if results:
            positions = [
                f"({r.point.spatial_coordinates.get('x', 0):.1f}, "
                f"{r.point.spatial_coordinates.get('y', 0):.1f}, "
                f"{r.point.spatial_coordinates.get('z', 0):.1f})"
                for r in results
            ]
            return f"Found {len(results)} results at: {', '.join(positions)}"
        
        return "No matching objects found in spatial memory."
    
    def _rule_based_summary(
        self,
        labels: Dict[str, int],
        insights: List[SemanticInsight],
    ) -> str:
        """Generate a rule-based scene summary."""
        if not labels:
            return "Empty scene - no objects detected."
        
        parts = []
        
        total = sum(labels.values())
        parts.append(f"Scene contains {total} objects across {len(labels)} categories")
        
        critical = [i for i in insights if i.priority == AnalysisPriority.CRITICAL]
        high = [i for i in insights if i.priority == AnalysisPriority.HIGH]
        
        if critical:
            parts.append(f"[CRITICAL: {', '.join(i.title for i in critical)}]")
        if high:
            parts.append(f"[HIGH: {', '.join(i.title for i in high)}]")
        
        return ". ".join(parts) + "."
    
    def _ai_parse_insights(
        self,
        ai_text: str,
        objects: List[Dict],
    ) -> List[SemanticInsight]:
        """Parse AI analysis text into structured insights."""
        insights = []
        
        # Simple keyword extraction from AI response
        ai_lower = ai_text.lower()
        
        if "survivor" in ai_lower or "human" in ai_lower:
            insights.append(SemanticInsight(
                insight_id=f"ai-{self._insight_counter + len(insights)}",
                priority=AnalysisPriority.CRITICAL,
                title="AI: Survivor Analysis",
                description=ai_text[:200],
                related_objects=["survivor_human"],
                spatial_location={"x": 0, "y": 0, "z": 0},
                confidence=0.7,
            ))
        
        return insights
    
    def _search_spatial(
        self,
        question: str,
        parsed: Optional[Dict],
        spatial_memory,
    ) -> List[Dict]:
        """Search spatial memory based on parsed query."""
        results = []
        
        # Try label-based search
        label_keywords = {
            "survivor": "survivor_human",
            "fire": "fire_thermal_source",
            "crack": "valve_structural_crack",
            "corrosion": "pipe_corrosion",
            "obstacle": "obstacle",
            "disease": "crop_diseased",
            "crop": "crop_healthy",
        }
        
        for keyword, label in label_keywords.items():
            if keyword in question.lower():
                found = spatial_memory.search_by_label(label, limit=20)
                for r in found:
                    coords = r.point.spatial_coordinates
                    results.append({
                        "label": label,
                        "x": coords.get("x", 0),
                        "y": coords.get("y", 0),
                        "z": coords.get("z", 0),
                        "confidence": r.score,
                    })
        
        # Also do proximity search if we have a target
        if parsed and "target_position" in parsed:
            tp = parsed["target_position"]
            found = spatial_memory.search_nearby(
                tp.get("x", 0), tp.get("y", 0), tp.get("z", 0),
                radius=50.0, limit=20,
            )
            for r in found:
                coords = r.point.spatial_coordinates
                results.append({
                    "label": r.point.detected_objects[0]["label"] if r.point.detected_objects else "object",
                    "x": coords.get("x", 0),
                    "y": coords.get("y", 0),
                    "z": coords.get("z", 0),
                    "distance": r.distance,
                })
        
        return results
    
    @staticmethod
    def _get_centroid(objects: List[Dict], label: str) -> Dict[str, float]:
        """Get the centroid position of objects with a given label."""
        matching = [o for o in objects if o.get("label") == label]
        if not matching:
            return {"x": 0, "y": 0, "z": 0}
        
        cx = sum(o["position"]["x"] for o in matching) / len(matching)
        cy = sum(o["position"]["y"] for o in matching) / len(matching)
        cz = sum(o["position"]["z"] for o in matching) / len(matching)
        
        return {"x": round(cx, 2), "y": round(cy, 2), "z": round(cz, 2)}
    
    @staticmethod
    def _map_severity(severity: int) -> AnalysisPriority:
        """Map numeric severity to AnalysisPriority."""
        if severity >= 9:
            return AnalysisPriority.CRITICAL
        elif severity >= 7:
            return AnalysisPriority.HIGH
        elif severity >= 4:
            return AnalysisPriority.MEDIUM
        elif severity >= 2:
            return AnalysisPriority.LOW
        return AnalysisPriority.INFO
    
    # ========================================================================
    # Statistics
    # ========================================================================
    
    def get_stats(self) -> dict:
        """Get semantic engine statistics."""
        return {
            "node_id": self.node_id,
            "total_insights": len(self._insights),
            "recent_scenes": len(self._recent_scenes),
            "ai_enhanced_analyses": self._ai_enhanced,
            "rule_based_analyses": self._purely_rule_based,
            "recent_insights": [
                {
                    "title": i.title,
                    "priority": i.priority.value,
                    "confidence": i.confidence,
                }
                for i in self._insights[-5:]
            ],
            "ai_available": self._ai is not None and self._ai.is_available,
        }
    
    def get_recent_insights(self, limit: int = 10) -> List[SemanticInsight]:
        """Get most recent semantic insights."""
        return self._insights[-limit:]
