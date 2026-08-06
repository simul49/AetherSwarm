# AetherSwarm Project Memory

## Project Overview
AetherSwarm is an edge-native, decentralized autonomous swarm robotics platform targeting 2028-2030. Built per the full PRD specification.

## Tech Stack
- **Language**: Python 3.13 (simulation), Rust (planned for Wasm compilation)
- **Mesh**: Eclipse Zenoh P2P (simulated in Python)
- **Vector DB**: Qdrant (in-memory simulation mode)
- **Dashboard**: FastAPI + WebSocket + HTML5 Canvas
- **Compute**: NVIDIA Jetson Orin Nano/NX (target), ESP32-S3, RPi Zero 2W

## Architecture (Built)
```
aether_swarm/
├── hardware/hal.py          - Hardware Abstraction Layer (motors, sensors, E-Stop watchdog)
├── engine/wasm_runtime.py   - Wasmtime sandbox runtime (9 micro-behaviors)
├── engine/behaviors.py      - 9 behavior implementations (obstacle avoidance, flocking, etc.)
├── mesh/p2p_mesh.py         - Zenoh P2P mesh (neighbor discovery, pub/sub, ChaCha20-Poly1305)
├── spatial/vector_memory.py - Qdrant spatial vector memory (3D semantic mapping)
├── swarm/contract_net.py    - Market-based Contract Net Protocol (task bidding)
├── swarm_node.py            - Complete SwarmNode agent (integrates all subsystems)
├── simulator/simulator.py   - Multi-agent simulator (4 scenarios)
├── dashboard/server.py      - FastAPI dashboard with WebSocket + Canvas visualization
main.py                       - CLI entry point
requirements.txt              - Dependencies
```

## Key Behaviors (9 total)
1. obstacle_avoidance (priority 9) - LiDAR potential fields
2. flocking (priority 7) - Boids algorithm
3. line_inspection (priority 6) - PID line tracking
4. perimeter_patrol (priority 5) - Waypoint navigation
5. formation_hold (priority 8) - UWB position hold
6. survivor_search (priority 10) - Thermal search spiral
7. pesticide_dose (priority 4) - Crop detection
8. structural_inspect (priority 8) - Anomaly detection
9. idle_hold (priority 0) - Stationary fallback

## Scenarios
- disaster_response: 50 nodes, 30-80% packet loss, survivor search
- agriculture: 8 nodes, precision dosing
- infrastructure: 10 nodes, structural crack detection
- flocking_demo: 16 nodes, formation flight

## Dashboard v2.0 (2026-08-01)
Complete rewrite of dashboard with:
- Sparkline trend charts in all 6 stat cards (nodes, energy, swaps, faults, spatial, packet loss)
- Trajectory vectors (heading arrows showing movement direction)
- Active task cards with progress bars (driven by detected_objects)
- Toast notifications (slide-in alerts for faults, isolation, hot-swaps, low battery)
- Node detail panel (click any node to see full telemetry drawer)
- Search/filter bar for node roster
- 4 view modes: Normal, Heatmap, Mesh Only, Trails (N/H/M/T keys)
- Smooth lerp interpolation between data updates
- Mesh quality coloring (green=strong, orange=medium, red=weak)
- Collapsible sidebar (F key)
- Data export to JSON (E key)
- Quick command buttons (E-Stop, Flock All, Idle All)
- 500ms polling + WebSocket for mixed data delivery
- Low battery detection + warning ring animations

## Verified Status (2026-08-01)
- 16-node flocking_demo runs cleanly with dashboard v2
- All 5 subsystem tests pass: HAL, Engine, Mesh, Spatial Memory, Contract Net
- Hot-swap latency < 1ms (in simulation)
- Behavior registry: 9 behaviors with hardware compatibility matching

## Dashboard Persistence Fix (2026-08-07)
- Dashboard thread was daemon (died when main process exited after sim end)
- Fixed: non-daemon thread + keep-alive loop after sim.stop()
- Added "SIMULATION ENDED • REPLAY MODE" banner in dashboard HTML/JS
- Dashboard now stays alive on :8765 after simulation completes

## PRD v2.0 Update (2026-08-07)
- Complete rewrite of Product Requirement Document.docx to match actual implementation
- 16 sections, 6 tables, 157 paragraphs covering all built subsystems
- Documents: 5-subsystem architecture, 9 behaviors with priority/sensor matrix, 4 scenarios, dashboard v2.0 spec, data schemas (spatial vector, contract net task, telemetry), NFRs, tech stack (current + target), CLI usage, API endpoints, roadmap (Phase 0 complete through Phase 4 commercial), file structure

## Next Steps
1. Rust Wasm agent compilation (requires rust toolchain)
2. Real Zenoh integration (install eclipse-zenoh)
3. Qdrant docker setup for production vector store
4. Gazebo/Isaac Sim integration for HIL testing
5. MySQL database for mission logs and task history
