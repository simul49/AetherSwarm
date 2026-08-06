# AetherSwarm

Edge-Native Decentralized Autonomous Swarm Robotics Platform (2028-2030)

AetherSwarm enables heterogeneous robot swarms to coordinate autonomously at the edge — no cloud, no central controller, no single point of failure.

## Architecture

```
aether_swarm/
├── hardware/hal.py              Hardware Abstraction Layer (motors, sensors, E-Stop)
├── engine/wasm_runtime.py       Wasmtime sandbox for hot-swappable behaviors
├── engine/behaviors.py          9 micro-behaviors (flocking, obstacle avoidance, etc.)
├── mesh/p2p_mesh.py             P2P mesh network (ChaCha20-Poly1305 encrypted)
├── spatial/vector_memory.py     Qdrant 3D spatial vector memory
├── swarm/contract_net.py        Market-based Contract Net Protocol (task bidding)
├── swarm_node.py                Autonomous SwarmNode agent (100Hz tick)
├── simulator/simulator.py       Multi-agent simulator (4 scenarios)
├── dashboard/server.py          FastAPI + WebSocket real-time dashboard
├── ai/providers.py              Multi-provider AI fallback (DeepSeek → Qwen → Hunyuan)
├── ai/semantic_engine.py        LLM-powered spatial reasoning
└── database/                    MySQL integration (mission logs)
main.py                          CLI entry point
```

## Quick Start

```powershell
# Install dependencies
pip install -r requirements.txt

# Run a simulation
python main.py --scenario flocking_demo --duration 10

# Run with dashboard
python main.py --scenario disaster_response --dashboard
```

## CLI Options

| Flag | Short | Description |
|------|-------|-------------|
| `--scenario` | `-s` | `disaster_response`, `agriculture`, `infrastructure`, `flocking_demo` |
| `--duration` | `-d` | Runtime in seconds (0 = indefinite) |
| `--verbose` | `-v` | Enable debug logging |
| `--dashboard` | | Launch web dashboard at http://localhost:8765 |
| `--dashboard-port` | | Dashboard port (default 8765) |
| `--nodes` | `-n` | Override node count |
| `--packet-loss` | `-p` | Simulate network loss (0.0–1.0) |

## Scenarios

| Scenario | Nodes | Use Case |
|----------|-------|----------|
| `disaster_response` | 50 | Survivor search with thermal imaging, high packet loss |
| `agriculture` | 8 | Precision pesticide dosing via crop detection |
| `infrastructure` | 10 | Structural crack/anomaly inspection |
| `flocking_demo` | 16 | Formation flight and flocking |

## Behaviors (9 total)

| Behavior | Priority | Description |
|----------|----------|-------------|
| `obstacle_avoidance` | 9 | LiDAR potential field navigation |
| `flocking` | 7 | Boids algorithm (separation, alignment, cohesion) |
| `line_inspection` | 6 | PID line tracking |
| `perimeter_patrol` | 5 | Waypoint navigation |
| `formation_hold` | 8 | UWB position hold |
| `survivor_search` | 10 | Thermal search spiral |
| `pesticide_dose` | 4 | Crop detection |
| `structural_inspect` | 8 | Anomaly detection |
| `idle_hold` | 0 | Stationary fallback |

## Subsystems

### Hardware Abstraction Layer
- 4 motor types (differential, holonomic, skid-steer, ackermann)
- 6 sensors (LiDAR, thermal camera, depth camera, IMU, GPS, ultrasonic)
- E-Stop watchdog (500ms timeout, motor kill on fault)

### P2P Mesh Network
- Neighbor discovery with heartbeat
- Pub/sub topics with wildcard routing
- ChaCha20-Poly1305 simulated encryption
- Designed for Eclipse Zenoh (simulated mode available)

### Wasm Behavior Engine
- Sandboxed hot-swappable behaviors
- SIMD acceleration support
- Behavior registry with hardware compatibility matching
- Hot-swap latency < 1ms (simulated)

### Spatial Vector Memory
- 3D point cloud with semantic embeddings
- KNN spatial queries
- Threat/risk classification
- Qdrant-compatible (in-memory fallback)

### Contract Net Protocol
- Market-based task allocation
- Multi-factor bidding (capability, proximity, energy)
- Task timeout and reallocation
- 2000ms bid window

## Target Hardware

| Platform | Role |
|----------|------|
| NVIDIA Jetson Orin Nano/NX | Primary compute |
| ESP32-S3 | Sensor nodes, mesh relays |
| Raspberry Pi Zero 2W | Lightweight edge nodes |

## Environment Variables

Copy `.env.example` to `.env` and configure:

```ini
# MySQL Database
DB_NAME=AetherSwarm
DB_USER=root
DB_PASSWORD=your_password
DB_HOST=127.0.0.1
DB_PORT=3306

# AI Providers (multi-provider fallback)
DEEPSEEK_API_KEY=sk-...
QWEN_API_KEY=sk-...
HUNYUAN_API_KEY=sk-...
```

## Requirements

- Python 3.11+
- Optional: Rust toolchain (for Wasm behavior compilation)
- Optional: Eclipse Zenoh (production P2P mesh)
- Optional: Qdrant (production vector store)
- Optional: MySQL 8.0+ (mission logging)

## License

Proprietary — AetherSwarm Research Lab
