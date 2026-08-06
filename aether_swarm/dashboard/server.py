"""
AetherSwarm Web Dashboard Server
================================
FastAPI + WebSocket server providing real-time swarm monitoring,
3D spatial visualization data, and manual control API.

Endpoints:
- GET  /api/swarm/state       - Full swarm state
- GET  /api/swarm/spatial     - 3D spatial map data
- GET  /api/swarm/nodes       - All node statuses
- GET  /api/swarm/stats       - Simulation statistics
- POST /api/command           - Send manual command to node(s)
- WS   /ws/swarm              - Real-time state stream
"""

import json
import time
import threading
import asyncio
from typing import Dict, List, Optional, Any
from dataclasses import asdict

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import uvicorn

# Reference to the simulator instance (set externally)
_simulator = None
_dashboard_started = False


def set_simulator(sim):
    """Set the simulator reference for the dashboard."""
    global _simulator
    _simulator = sim


app = FastAPI(
    title="AetherSwarm Dashboard",
    description="Real-time swarm monitoring and control API",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# WebSocket connections
_ws_connections: List[WebSocket] = []
_ws_lock = threading.Lock()


# ============================================================================
# REST API Endpoints
# ============================================================================

@app.get("/api/health")
async def health():
    """Health check endpoint."""
    return {
        "status": "ok",
        "simulator_running": _simulator._running if _simulator else False,
        "simulator_active": _simulator._running if _simulator else False,
        "node_count": len(_simulator.nodes) if _simulator else 0,
    }


@app.get("/api/swarm/state")
async def get_swarm_state():
    """Get complete swarm state."""
    if _simulator is None:
        return JSONResponse({"error": "No simulator running"}, status_code=503)
    return _simulator.get_swarm_state()


@app.get("/api/swarm/spatial")
async def get_spatial_map():
    """Get aggregated 3D spatial map."""
    if _simulator is None:
        return JSONResponse({"error": "No simulator running"}, status_code=503)
    return _simulator.get_3d_spatial_map()


@app.get("/api/swarm/nodes")
async def get_nodes():
    """Get detailed status for all nodes."""
    if _simulator is None:
        return JSONResponse({"error": "No simulator running"}, status_code=503)
    return {
        nid: node.get_status()
        for nid, node in _simulator.nodes.items()
    }


@app.get("/api/swarm/stats")
async def get_stats():
    """Get simulation statistics."""
    if _simulator is None:
        return JSONResponse({"error": "No simulator running"}, status_code=503)
    return _simulator.get_stats()


@app.get("/api/node/{node_id}")
async def get_node(node_id: str):
    """Get detailed status for a specific node."""
    if _simulator is None or node_id not in _simulator.nodes:
        return JSONResponse({"error": f"Node {node_id} not found"}, status_code=404)
    return _simulator.nodes[node_id].get_status()


@app.post("/api/command")
async def send_command(payload: dict):
    """
    Send a command to the swarm.

    Body:
    {
        "node_id": "aether-rover-01" | "all",
        "command": "hot_swap" | "create_task" | "estop" | "set_network",
        "params": { ... }
    }
    """
    if _simulator is None:
        return JSONResponse({"error": "No simulator running"}, status_code=503)

    node_id = payload.get("node_id", "all")
    command = payload.get("command")
    params = payload.get("params", {})

    if not command:
        return JSONResponse({"error": "Missing 'command' field"}, status_code=400)

    if node_id == "all":
        results = _simulator.broadcast_command(command, params)
    else:
        results = _simulator.send_command(node_id, command, params)

    return {"results": results}


@app.get("/api/scenarios")
async def get_scenarios():
    """Get available mission scenarios."""
    from aether_swarm.simulator.simulator import SCENARIOS
    return {
        name: {
            "name": s.name,
            "description": s.description,
            "nodes": {
                "drones": s.config.num_drones,
                "rovers": s.config.num_rovers,
                "cargo": s.config.num_cargo,
                "quadrupeds": s.config.num_quadrupeds,
                "total": s.config.total_nodes,
            },
            "packet_loss": s.config.packet_loss_rate,
            "tasks": len(s.initial_tasks),
        }
        for name, s in SCENARIOS.items()
    }


# ============================================================================
# WebSocket (Real-time Updates)
# ============================================================================

@app.websocket("/ws/swarm")
async def websocket_swarm(websocket: WebSocket):
    """Real-time swarm state stream via WebSocket."""
    await websocket.accept()

    with _ws_lock:
        _ws_connections.append(websocket)

    try:
        while True:
            data = await websocket.receive_text()

            if data == "ping":
                await websocket.send_text("pong")
            elif data == "state":
                if _simulator:
                    state = _simulator.get_swarm_state()
                    await websocket.send_text(json.dumps(state))
            elif data == "spatial":
                if _simulator:
                    spatial = _simulator.get_3d_spatial_map()
                    await websocket.send_text(json.dumps(spatial))
    except WebSocketDisconnect:
        pass
    finally:
        with _ws_lock:
            if websocket in _ws_connections:
                _ws_connections.remove(websocket)


async def broadcast_state():
    """Background task to broadcast swarm state to all WebSocket clients."""
    while _dashboard_started:
        if _simulator and _ws_connections:
            state = _simulator.get_swarm_state()
            state_json = json.dumps(state)

            with _ws_lock:
                disconnected = []
                for ws in _ws_connections:
                    try:
                        await ws.send_text(state_json)
                    except Exception:
                        disconnected.append(ws)

                for ws in disconnected:
                    _ws_connections.remove(ws)

        await asyncio.sleep(0.5)


# ============================================================================
# Dashboard HTML
# ============================================================================

@app.get("/", response_class=HTMLResponse)
async def dashboard():
    """Serve the dashboard HTML page."""
    return DASHBOARD_HTML


# ============================================================================
# Server Startup
# ============================================================================

def start_dashboard(port: int = 8765):
    """Start the FastAPI dashboard server."""
    global _dashboard_started
    _dashboard_started = True

    @app.on_event("startup")
    async def startup_broadcast():
        asyncio.create_task(broadcast_state())

    uvicorn.run(app, host="0.0.0.0", port=port, log_level="warning")


# ============================================================================
# DASHBOARD_HTML - AetherSwarm Command Center v2.0
# Features: Sparklines, trajectory vectors, task cards, toast notifications,
#           node detail panel, search/filter, heatmap toggle, mesh quality,
#           smooth lerp interpolation, keyboard shortcuts, data export.
# ============================================================================

DASHBOARD_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>AetherSwarm - Swarm Command Center</title>
<style>
:root {
  --bg: #060b14; --bg-panel: #0d1321; --bg-card: #131b2e; --bg-hover: #1a2540;
  --c-cyan: #00d4ff; --c-green: #00f0a0; --c-red: #ff3b5c; --c-orange: #ff8c3d;
  --c-purple: #8b5cf6; --c-yellow: #facc15; --text: #e2e8f0; --text-dim: #64748b;
  --border: #1e3048; --radius: 10px; --transition: 0.2s ease;
}
*{margin:0;padding:0;box-sizing:border-box}
body{font-family:'Inter','Segoe UI',system-ui,sans-serif;background:var(--bg);color:var(--text);overflow:hidden;height:100vh;-webkit-font-smoothing:antialiased}
.app{display:flex;height:100vh}
::-webkit-scrollbar{width:4px}
::-webkit-scrollbar-thumb{background:var(--border);border-radius:2px}

/* ===== LEFT PANEL ===== */
.panel-left{width:340px;background:var(--bg-panel);border-right:1px solid var(--border);display:flex;flex-direction:column;overflow:hidden;z-index:5;transition:margin-left .3s ease}
.panel-left.collapsed{margin-left:-340px}
.panel-hdr{padding:14px 18px 10px;border-bottom:1px solid var(--border);flex-shrink:0;display:flex;align-items:center;justify-content:space-between}
.panel-hdr .logo{font-size:20px;font-weight:800;background:linear-gradient(135deg,var(--c-cyan),var(--c-green));-webkit-background-clip:text;-webkit-text-fill-color:transparent;letter-spacing:-0.5px}
.panel-hdr .ver{font-size:9px;color:var(--text-dim);letter-spacing:1px}
.pnl-scroll{flex:1;overflow-y:auto;padding:10px 14px}
.sec-lbl{font-size:9px;text-transform:uppercase;letter-spacing:2px;color:var(--text-dim);margin:14px 0 6px;padding-left:4px;display:flex;align-items:center;justify-content:space-between}
.sec-lbl .sec-act{font-size:9px;color:var(--c-cyan);cursor:pointer;letter-spacing:1px;opacity:0.7;transition:opacity .2s}
.sec-lbl .sec-act:hover{opacity:1}

/* Stat cards with sparklines */
.stat-grid{display:grid;grid-template-columns:1fr 1fr;gap:7px}
.stat-card{background:var(--bg-card);border:1px solid var(--border);border-radius:var(--radius);padding:10px 12px;position:relative;overflow:hidden;transition:var(--transition);cursor:default}
.stat-card:hover{background:var(--bg-hover);border-color:rgba(0,212,255,.3)}
.stat-card .sc-top{display:flex;justify-content:space-between;align-items:flex-start}
.stat-card .sc-lbl{font-size:9px;color:var(--text-dim);text-transform:uppercase;letter-spacing:1px}
.stat-card .sc-val{font-size:24px;font-weight:700;line-height:1;margin-top:2px}
.stat-card .sc-sub{font-size:9px;color:var(--text-dim);margin-top:1px}
.stat-card canvas.sc-spark{position:absolute;right:10px;bottom:8px;width:60px;height:22px;opacity:.55;pointer-events:none}
.c-cyan{color:var(--c-cyan)}.c-green{color:var(--c-green)}.c-red{color:var(--c-red)}
.c-orange{color:var(--c-orange)}.c-purple{color:var(--c-purple)}.c-yellow{color:var(--c-yellow)}

/* Behavior bars */
.bh-list{margin-top:2px}
.bh-list .bh-r{display:flex;align-items:center;gap:6px;padding:3px 0;font-size:11px}
.bh-list .bh-n{flex:1;color:var(--text-dim);overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.bh-list .bh-c{width:22px;text-align:right;font-weight:600;color:var(--c-cyan);font-size:10px}
.bh-list .bh-bar-wrap{flex:2;height:4px;background:var(--border);border-radius:2px;overflow:hidden}
.bh-list .bh-fill{height:100%;border-radius:2px;background:linear-gradient(90deg,var(--c-cyan),var(--c-green));transition:width .5s ease}

/* Search */
.search-wrap{margin-bottom:6px}
.search-wrap input{width:100%;padding:7px 10px 7px 28px;border-radius:6px;border:1px solid var(--border);background:var(--bg-card);color:var(--text);font-size:11px;outline:none;transition:var(--transition)}
.search-wrap input:focus{border-color:var(--c-cyan)}
.search-wrap{position:relative}
.search-wrap::before{content:'\1F50D';position:absolute;left:8px;top:6px;font-size:11px;opacity:.5}

/* Node roster */
#nodeRoster{font-size:10px;color:var(--text-dim);max-height:150px;overflow-y:auto}
.roster-row{display:flex;align-items:center;gap:6px;padding:4px 6px;border-bottom:1px solid rgba(30,48,72,.3);border-radius:3px;cursor:pointer;transition:var(--transition)}
.roster-row:hover,.roster-row.sel{background:var(--bg-hover)}
.roster-row.sel{border-left:2px solid var(--c-cyan);padding-left:4px}
.roster-ic{width:14px;text-align:center;flex-shrink:0;font-size:11px}
.roster-nm{flex:1;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.roster-bh{color:var(--text-dim);font-size:9px;width:75px;text-align:right;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;flex-shrink:0}
.roster-en{width:32px;text-align:right;font-weight:700;flex-shrink:0;font-size:10px}

/* Task cards */
.task-card{background:var(--bg-card);border:1px solid var(--border);border-radius:var(--radius);padding:10px 12px;margin-bottom:6px;font-size:10px;transition:var(--transition)}
.task-card:hover{border-color:rgba(0,212,255,.3)}
.task-card .tk-top{display:flex;justify-content:space-between;align-items:center;margin-bottom:4px}
.task-card .tk-typ{font-weight:700;color:var(--c-cyan);font-size:11px}
.task-card .tk-pri{font-size:9px;padding:1px 6px;border-radius:8px;font-weight:600}
.tk-pri.high{background:rgba(255,59,92,.15);color:var(--c-red)}
.tk-pri.med{background:rgba(255,140,61,.15);color:var(--c-orange)}
.tk-pri.low{background:rgba(100,116,139,.15);color:var(--text-dim)}
.task-card .tk-bar{height:3px;background:var(--border);border-radius:2px;margin-top:4px;overflow:hidden}
.task-card .tk-fill{height:100%;border-radius:2px;background:linear-gradient(90deg,var(--c-cyan),var(--c-green));transition:width .5s}

/* Event log */
.log-list{font-size:10px;max-height:110px;overflow-y:auto}
.log-item{padding:2px 6px;border-radius:4px;margin-bottom:1px;display:flex;gap:6px;opacity:.85;cursor:default}
.log-tm{color:var(--text-dim);flex-shrink:0}
.log-warn{color:var(--c-orange)}.log-err{color:var(--c-red)}.log-good{color:var(--c-green)}.log-info{color:var(--c-cyan)}

/* Controls */
.ctrls{display:flex;flex-direction:column;gap:5px;margin-top:4px}
.ctrls select,.ctrls button{padding:8px 10px;border-radius:6px;border:1px solid var(--border);background:var(--bg-card);color:var(--text);font-size:11px;cursor:pointer;outline:none;transition:var(--transition);text-align:left}
.ctrls select:focus,.ctrls button:hover{border-color:var(--c-cyan)}
.ctrls .btn-row{display:flex;gap:5px}
.ctrls .btn-row button{flex:1;text-align:center;font-weight:600}
.btn-cyan{color:var(--c-cyan)}.btn-green{color:var(--c-green)}.btn-orange{color:var(--c-orange)}

/* Toggle sidebar */
.toggle-panel{position:absolute;left:340px;top:50%;transform:translateY(-50%);z-index:10;width:18px;height:48px;background:var(--bg-panel);border:1px solid var(--border);border-left:none;border-radius:0 6px 6px 0;cursor:pointer;display:flex;align-items:center;justify-content:center;font-size:10px;color:var(--text-dim);transition:all .3s ease}
.toggle-panel.shifted{left:0}
.toggle-panel:hover{color:var(--c-cyan)}

/* ===== RIGHT PANEL ===== */
.panel-right{flex:1;display:flex;flex-direction:column;position:relative}
.canvas-wrap{flex:1;position:relative;background:radial-gradient(ellipse at center,#0d1525 0%,#060b14 70%);overflow:hidden}
#swarmCanvas{width:100%;height:100%;display:block;cursor:crosshair}

/* Legend overlay */
.legend{position:absolute;top:14px;right:14px;background:rgba(13,19,33,.88);border:1px solid var(--border);border-radius:var(--radius);padding:10px 14px;font-size:10px;backdrop-filter:blur(10px);z-index:8}
.legend .lr{display:flex;align-items:center;gap:6px;margin:3px 0}
.leg-dot{width:10px;height:10px;border-radius:50%}

.readout{position:absolute;top:14px;left:14px;font-size:11px;color:var(--text-dim);font-variant-numeric:tabular-nums;background:rgba(13,19,33,.7);padding:6px 12px;border-radius:6px;backdrop-filter:blur(6px);z-index:8}
.readout span{margin:0 4px}

.status-bar{height:34px;background:var(--bg-panel);border-top:1px solid var(--border);display:flex;align-items:center;padding:0 18px;font-size:11px;color:var(--text-dim);gap:22px;flex-shrink:0;z-index:5}
.status-bar .si{display:flex;align-items:center;gap:6px}
.status-bar b{color:var(--text)}
.sdot{width:7px;height:7px;border-radius:50%;flex-shrink:0}
.sdot.online{background:var(--c-green);box-shadow:0 0 6px var(--c-green);animation:pulse 2s infinite}
.sdot.warn{background:var(--c-orange);box-shadow:0 0 6px var(--c-orange)}
.sdot.off{background:var(--c-red)}

/* Tooltip */
.tooltip{position:absolute;background:rgba(13,19,33,.96);border:1px solid var(--border);border-radius:var(--radius);padding:14px;font-size:11px;pointer-events:none;display:none;z-index:20;min-width:220px;backdrop-filter:blur(12px);box-shadow:0 8px 32px rgba(0,0,0,.5)}
.tt-id{font-size:13px;font-weight:700;color:var(--c-cyan);margin-bottom:2px}
.tt-role{font-size:10px;color:var(--text-dim);text-transform:uppercase;margin-bottom:8px}
.tt-rw{display:flex;justify-content:space-between;margin:3px 0}
.tt-lb{color:var(--text-dim)}.tt-vl{font-weight:600}
.tt-wrn{color:var(--c-red);font-weight:600;margin-top:4px}
.em-mini{width:100%;height:3px;background:var(--border);border-radius:2px;margin-top:6px;overflow:hidden}
.em-fill{height:100%;border-radius:2px;transition:width .5s ease}

/* Detail panel (right slide-in) */
.detail-panel{position:absolute;right:-380px;top:0;bottom:34px;width:360px;background:rgba(13,19,33,.97);border-left:1px solid var(--border);z-index:15;transition:right .3s ease;backdrop-filter:blur(12px);display:flex;flex-direction:column;overflow:hidden}
.detail-panel.open{right:0}
.detail-panel .dp-hdr{padding:14px 16px 10px;border-bottom:1px solid var(--border);display:flex;justify-content:space-between;align-items:center;flex-shrink:0}
.detail-panel .dp-close{background:none;border:1px solid var(--border);color:var(--text-dim);width:26px;height:26px;border-radius:50%;cursor:pointer;font-size:14px;display:flex;align-items:center;justify-content:center;transition:var(--transition)}
.detail-panel .dp-close:hover{color:var(--c-red);border-color:var(--c-red)}
.detail-panel .dp-body{flex:1;overflow-y:auto;padding:12px 16px;font-size:11px}
.detail-panel .dp-section{margin-bottom:14px}
.detail-panel .dp-section h4{font-size:9px;text-transform:uppercase;letter-spacing:2px;color:var(--text-dim);margin-bottom:6px}
.detail-panel .dp-kv{display:flex;justify-content:space-between;padding:3px 0;border-bottom:1px solid rgba(30,48,72,.3)}
.detail-panel .dp-k{color:var(--text-dim)}.detail-panel .dp-v{font-weight:600}
.dp-chart{width:100%;height:40px;margin-top:6px;border-radius:4px}

/* Toast notifications */
.toast-container{position:absolute;top:50px;right:14px;z-index:30;display:flex;flex-direction:column;gap:6px;pointer-events:none}
.toast{background:rgba(13,19,33,.94);border:1px solid var(--border);border-radius:8px;padding:10px 14px;font-size:11px;animation:slideIn .35s ease,slideOut .35s ease 3.5s forwards;max-width:280px;backdrop-filter:blur(8px);pointer-events:auto}
.toast.t-warn{border-left:3px solid var(--c-orange)}
.toast.t-err{border-left:3px solid var(--c-red)}
.toast.t-good{border-left:3px solid var(--c-green)}
.toast.t-info{border-left:3px solid var(--c-cyan)}
.toast .t-ico{margin-right:6px}
@keyframes slideIn{from{opacity:0;transform:translateX(60px)}to{opacity:1;transform:translateX(0)}}
@keyframes slideOut{from{opacity:1;transform:translateX(0)}to{opacity:0;transform:translateX(60px)}}
@keyframes pulse{0%,100%{opacity:1}50%{opacity:.4}}
@keyframes fadeUp{from{opacity:0;transform:translateY(8px)}to{opacity:1;transform:translateY(0)}}
/* Simulation ended overlay */
.sim-ended{position:absolute;top:14px;left:50%;transform:translateX(-50%);z-index:25;
  background:rgba(255,59,92,.92);color:#fff;padding:7px 22px;border-radius:20px;
  font-size:11px;font-weight:700;letter-spacing:1.5px;text-transform:uppercase;
  box-shadow:0 4px 24px rgba(255,59,92,.5);pointer-events:none;transition:opacity .5s ease;opacity:0}
.sim-ended.show{opacity:1}

/* Heatmap toggle indicator */
.view-toggle{position:absolute;bottom:50px;left:14px;display:flex;gap:4px;z-index:8}
.view-toggle button{padding:5px 10px;font-size:10px;border-radius:5px;border:1px solid var(--border);background:rgba(13,19,33,.7);color:var(--text-dim);cursor:pointer;transition:var(--transition)}
.view-toggle button.active{background:rgba(0,212,255,.15);color:var(--c-cyan);border-color:var(--c-cyan)}

@media(max-width:768px){
  .panel-left{position:absolute;z-index:10;height:auto;max-height:50vh;width:100%}
  .panel-left.collapsed{margin-left:-100%}
  .toggle-panel{display:none}
  .detail-panel{width:100%;right:-100%}
}
</style>
</head>
<body>
<div class="app">
  <!-- LEFT PANEL -->
  <div class="panel-left" id="leftPanel">
    <div class="panel-hdr">
      <div><div class="logo">AetherSwarm</div></div>
      <div class="ver">v2.0</div>
    </div>
    <div class="pnl-scroll">

      <div class="sec-lbl">Fleet Status <span class="sec-act" title="Export telemetry" onclick="exportData()">Export</span></div>
      <div class="stat-grid">
        <div class="stat-card" id="scActive"><div class="sc-top"><span class="sc-lbl">Active</span></div><div class="sc-val c-cyan" id="activeNodes">--</div><div class="sc-sub" id="totalNodesLabel">of 0</div><canvas class="sc-spark" id="spkNodes" width="60" height="22"></canvas></div>
        <div class="stat-card" id="scEnergy"><div class="sc-top"><span class="sc-lbl">Energy Avg</span></div><div class="sc-val c-green" id="avgEnergy">--</div><div class="sc-sub">percent</div><canvas class="sc-spark" id="spkEnergy" width="60" height="22"></canvas></div>
        <div class="stat-card" id="scSwaps"><div class="sc-top"><span class="sc-lbl">Hot Swaps</span></div><div class="sc-val c-orange" id="hotSwaps">0</div><div class="sc-sub">behaviors</div><canvas class="sc-spark" id="spkSwaps" width="60" height="22"></canvas></div>
        <div class="stat-card" id="scFaults"><div class="sc-top"><span class="sc-lbl">Faults</span></div><div class="sc-val c-red" id="faultsTotal">0</div><div class="sc-sub">cumulative</div><canvas class="sc-spark" id="spkFaults" width="60" height="22"></canvas></div>
        <div class="stat-card" id="scSpatial"><div class="sc-top"><span class="sc-lbl">Spatial Pts</span></div><div class="sc-val c-purple" id="spatialPoints">0</div><div class="sc-sub">memory map</div><canvas class="sc-spark" id="spkSpatial" width="60" height="22"></canvas></div>
        <div class="stat-card" id="scPktLoss"><div class="sc-top"><span class="sc-lbl">Pkt Loss</span></div><div class="sc-val c-yellow" id="packetLoss">0%</div><div class="sc-sub">mesh network</div><canvas class="sc-spark" id="spkLoss" width="60" height="22"></canvas></div>
      </div>

      <div class="sec-lbl">Tasks</div>
      <div id="taskCards"><div style="font-size:10px;color:var(--text-dim);padding:4px">No active tasks</div></div>

      <div class="sec-lbl">Behaviors</div>
      <div class="bh-list" id="behaviorsList"><div class="bh-r"><span class="bh-n">No data</span></div></div>

      <div class="sec-lbl">Node Roster</div>
      <div class="search-wrap"><input type="text" id="nodeSearch" placeholder="Filter nodes..." oninput="renderRoster()"></div>
      <div id="nodeRoster">No nodes connected</div>

      <div class="sec-lbl">Event Log</div>
      <div class="log-list" id="eventLog"><div class="log-item"><span class="log-tm">--:--</span><span>Awaiting swarm telemetry...</span></div></div>

      <div class="sec-lbl">Quick Actions</div>
      <div class="ctrls">
        <div class="btn-row">
          <button class="btn-green" onclick="sendCmd('all','estop',{engage:false})" title="Disengage all E-Stops">E-Stop Off</button>
          <button class="btn-orange" onclick="sendCmd('all','estop',{engage:true})" title="Emergency stop all nodes">E-Stop All</button>
        </div>
        <div class="btn-row">
          <button class="btn-cyan" onclick="sendCmd('all','hot_swap',{behavior:'flocking'})">All Flock</button>
          <button onclick="sendCmd('all','hot_swap',{behavior:'idle_hold'})">All Idle</button>
        </div>
      </div>
    </div>
  </div>

  <!-- TOGGLE SIDEBAR -->
  <div class="toggle-panel" id="toggleBtn" onclick="toggleSidebar()" title="Toggle sidebar">\u25C0</div>

  <!-- RIGHT PANEL -->
  <div class="panel-right">
    <div class="canvas-wrap" id="canvasContainer">
      <canvas id="swarmCanvas"></canvas>
      <div class="tooltip" id="tooltip"></div>
      <div class="legend" id="legend"></div>
      <div class="readout">
        <span id="readoutFPS">0 fps</span>&middot;<span>T+<span id="readoutTime">0</span>s</span>&middot;<span id="readoutScale">1:1</span>
      </div>
      <div class="view-toggle">
        <button id="btnNormal" class="active" onclick="setViewMode('normal')">Normal</button>
        <button id="btnHeat" onclick="setViewMode('heat')">Heatmap</button>
        <button id="btnMesh" onclick="setViewMode('meshOnly')">Mesh Only</button>
        <button id="btnTrail" onclick="setViewMode('trails')">Trails</button>
      </div>
      <div class="toast-container" id="toastContainer"></div>
      <div class="sim-ended" id="simEndedBanner">Simulation Ended \u2022 Replay Mode</div>
      <div class="detail-panel" id="detailPanel">
        <div class="dp-hdr"><b id="dpTitle">Node Details</b><button class="dp-close" onclick="closeDetail()">\u2715</button></div>
        <div class="dp-body" id="dpBody"><div style="color:var(--text-dim);text-align:center;padding:40px 0">Click a node to inspect</div></div>
      </div>
    </div>
    <div class="status-bar">
      <div class="si"><div class="sdot online" id="dotMesh"></div>Mesh: <b id="statusMesh">--</b></div>
      <div class="si">Tasks: <b id="statusTasks">0</b></div>
      <div class="si">Isolated: <b id="statusIsolated">0</b></div>
      <div class="si">LowBat: <b id="statusLowBat">0</b></div>
      <div class="si" style="margin-left:auto">Uptime: <b id="statusUptime">0s</b></div>
      <div class="si">Mode: <b id="statusViewMode">Normal</b></div>
    </div>
  </div>
</div>

<script>
// ===== STATE =====
const canvas = document.getElementById('swarmCanvas');
const ctx = canvas.getContext('2d');
const tooltip = document.getElementById('tooltip');
let swarmData = null, ws = null;
let frameCount = 0, fpsTime = performance.now(), currentFPS = 0;
let trailMap = {}, eventLog = [], history = [], selectedNodeId = null;
let viewMode = 'normal';
const MAX_LOG = 50, MAX_TRAIL = 45, MAX_HISTORY = 120;
let prevNodes = {}; // for smooth interpolation

const ROLE_CONFIG = {
  aerial_scout:   {color:'#00d4ff',icon:'\u25B2',label:'Aerial Scout',size:8},
  ground_crawler: {color:'#00f0a0',icon:'\u25A0',label:'Ground Rover',size:9},
  cargo_bot:      {color:'#ff8c3d',icon:'\u25C6',label:'Cargo Bot',size:10},
  quadruped:      {color:'#8b5cf6',icon:'\u25CF',label:'Quadruped',size:8},
  sensor_relay:   {color:'#64748b',icon:'\u2B21',label:'Sensor Relay',size:7},
};
const DC = {color:'#e2e8f0',icon:'\u25CB',label:'Unknown',size:7};

// ===== CANVAS SETUP =====
function resize(){
  const c=document.getElementById('canvasContainer');
  canvas.width=c.clientWidth*devicePixelRatio;
  canvas.height=c.clientHeight*devicePixelRatio;
  canvas.style.width=c.clientWidth+'px';
  canvas.style.height=c.clientHeight+'px';
  ctx.setTransform(devicePixelRatio,0,0,devicePixelRatio,0,0);
}
window.addEventListener('resize',resize);resize();

// ===== DATA FETCH =====
function connectWS(){
  if(ws&&ws.readyState===WebSocket.OPEN)return;
  const p=location.protocol==='https:'?'wss:':'ws:';
  ws=new WebSocket(p+'//'+location.host+'/ws/swarm');
  ws.onmessage=e=>{try{swarmData=JSON.parse(e.data);onData()}catch(ex){}};
  ws.onclose=()=>setTimeout(connectWS,1500);
  ws.onerror=()=>{};
}
connectWS();

let simActive=true;
async function fetchState(){
  try{
    const r=await fetch('/api/swarm/state');
    if(r.ok){swarmData=await r.json();onData()}
    simActive=true;
    document.getElementById('simEndedBanner').classList.remove('show');
  }catch(e){
    // Simulation may have ended - check health
    try{
      const h=await fetch('/api/health');
      if(h.ok){const hd=await h.json();simActive=hd.simulator_active||false}
    }catch(e2){}
    if(!simActive)document.getElementById('simEndedBanner').classList.add('show');
  }
}
fetchState();setInterval(fetchState,500);

// ===== MAIN DATA HANDLER =====
function onData(){
  if(!swarmData)return;
  const d=swarmData, nodes=d.nodes||[];
  const now=Math.round(d.simulation_time_s||0);

  // Store history
  history.push({
    t:now, energy:d.avg_energy_pct||0, faults:d.total_faults||0,
    nodes:d.online_nodes||0, swaps:d.total_hot_swaps||0,
    spatial:d.total_spatial_points||0, loss:(d.packet_loss_rate||0)*100
  });
  if(history.length>MAX_HISTORY)history.shift();

  // Smooth interpolation: store previous positions
  nodes.forEach(n=>{
    if(prevNodes[n.id]){n._px=prevNodes[n.id].x;n._py=prevNodes[n.id].y;n._pz=prevNodes[n.id].z}
    else{n._px=n.x;n._py=n.y;n._pz=n.z}
    prevNodes[n.id]={x:n.x,y:n.y,z:n.z};
  });

  updateStats(d,nodes,now);
  updateTasks(d);
  updateBehaviors(nodes);
  renderRoster();
  detectEvents(d,nodes,now);
  buildLegend(nodes);
}

// ===== UPDATE STATS + SPARKLINES =====
function updateStats(d,nodes,now){
  const on=d.online_nodes||0,tot=d.total_nodes||nodes.length||0;
  document.getElementById('activeNodes').textContent=on;
  document.getElementById('totalNodesLabel').textContent='of '+tot;
  document.getElementById('avgEnergy').textContent=Math.round(d.avg_energy_pct||0)+'%';
  document.getElementById('hotSwaps').textContent=d.total_hot_swaps||0;
  document.getElementById('faultsTotal').textContent=d.total_faults||0;
  document.getElementById('spatialPoints').textContent=d.total_spatial_points||0;
  document.getElementById('packetLoss').textContent=Math.round((d.packet_loss_rate||0)*100)+'%';
  document.getElementById('statusMesh').textContent=on+'/'+tot;
  document.getElementById('statusTasks').textContent=d.active_tasks||0;
  const iso=nodes.filter(n=>n.is_isolated).length;
  const lowBat=nodes.filter(n=>n.energy<20).length;
  document.getElementById('statusIsolated').textContent=iso;
  document.getElementById('statusLowBat').textContent=lowBat;
  document.getElementById('statusUptime').textContent=Math.round(d.simulation_time_s||0)+'s';
  document.getElementById('readoutTime').textContent=Math.round(d.simulation_time_s||0);
  const dot=document.getElementById('dotMesh');
  dot.className='sdot '+(on>0?(iso>0?'warn':'online'):'off');

  // Sparklines
  drawSpark('spkNodes',history.map(h=>({t:h.t,v:h.nodes})),'#00d4ff',tot);
  drawSpark('spkEnergy',history.map(h=>({t:h.t,v:h.energy})),'#00f0a0',100);
  drawSpark('spkSwaps',history.map(h=>({t:h.t,v:h.swaps})),'#ff8c3d',Math.max(1,d.total_hot_swaps||1));
  drawSpark('spkFaults',history.map(h=>({t:h.t,v:h.faults})),'#ff3b5c',Math.max(1,d.total_faults||1));
  drawSpark('spkSpatial',history.map(h=>({t:h.t,v:h.spatial})),'#8b5cf6',Math.max(1,d.total_spatial_points||1));
  drawSpark('spkLoss',history.map(h=>({t:h.t,v:h.loss})),'#facc15',100);
}

function drawSpark(canvasId,data,color,maxV){
  const c=document.getElementById(canvasId);if(!c||data.length<2)return;
  const w=c.width,h=c.height;const ctx2=c.getContext('2d');
  ctx2.clearRect(0,0,w,h);
  const pad=1,min=0,mx=Math.max(maxV,1);
  ctx2.strokeStyle=color;ctx2.lineWidth=1.2;ctx2.beginPath();
  data.forEach((p,i)=>{
    const x=pad+(i/(data.length-1))*(w-2*pad);
    const y=h-pad-((p.v-min)/(mx-min))*(h-2*pad);
    if(i===0)ctx2.moveTo(x,y);else ctx2.lineTo(x,y);
  });
  ctx2.stroke();
  // gradient fill
  const last=Math.max(0,data.length-1);
  const ly=h-pad-((data[last].v-min)/(mx-min))*(h-2*pad);
  ctx2.lineTo(pad+(last/(data.length-1))*(w-2*pad),h-pad);
  ctx2.lineTo(pad,h-pad);ctx2.closePath();
  ctx2.fillStyle=color+'15';ctx2.fill();
}

// ===== TASK CARDS =====
function updateTasks(d){
  const tc=document.getElementById('taskCards');
  if(!d.active_tasks||d.active_tasks===0){
    tc.innerHTML='<div style="font-size:10px;color:var(--text-dim);padding:4px">No active tasks</div>';
    return;
  }
  // Simulated task cards from detected objects
  const objs=d.detected_objects||{};
  const entries=Object.entries(objs);
  if(entries.length===0){
    tc.innerHTML='<div style="font-size:10px;color:var(--text-dim);padding:4px">'+d.active_tasks+' active tasks</div>';
    return;
  }
  tc.innerHTML=entries.map(([k,v],i)=>{
    const pct=Math.min(100,Math.round((d.simulation_time_s||0)/3*10));
    const pri=i===0?'high':i===1?'med':'low';
    return '<div class="task-card">'+
      '<div class="tk-top"><span class="tk-typ">'+k+'</span><span class="tk-pri '+pri+'">'+pri.toUpperCase()+'</span></div>'+
      '<div style="color:var(--text-dim)">Detected: '+v+' | Nodes assigned: '+Math.max(1,Math.ceil(v/3))+'</div>'+
      '<div class="tk-bar"><div class="tk-fill" style="width:'+pct+'%"></div></div></div>';
  }).join('');
}

function updateBehaviors(nodes){
  const bc={};nodes.forEach(n=>{const b=n.behavior||'idle';bc[b]=(bc[b]||0)+1});
  const sorted=Object.entries(bc).sort((a,b)=>b[1]-a[1]);
  const bl=document.getElementById('behaviorsList');
  if(sorted.length===0){bl.innerHTML='<div class="bh-r"><span class="bh-n">No data</span></div>';return}
  const nb=nodes.length||1;
  bl.innerHTML=sorted.map(e=>{
    const pct=Math.round((e[1]/nb)*100);
    return '<div class="bh-r"><span class="bh-n">'+e[0]+'</span><div class="bh-bar-wrap"><div class="bh-fill" style="width:'+pct+'%"></div></div><span class="bh-c">'+e[1]+'</span></div>';
  }).join('');
}

// ===== NODE ROSTER WITH SEARCH =====
let rosterFilter='';
function renderRoster(){
  if(!swarmData||!swarmData.nodes)return;
  let nodes=swarmData.nodes;
  const q=document.getElementById('nodeSearch').value.toLowerCase();
  if(q){nodes=nodes.filter(n=>n.id.toLowerCase().includes(q)||(n.role||'').toLowerCase().includes(q)||(n.behavior||'').toLowerCase().includes(q))}
  const r=document.getElementById('nodeRoster');
  r.innerHTML=nodes.slice(0,20).map(n=>{
    const rc=ROLE_CONFIG[n.role]||DC;
    const eCol=n.energy<20?'#ff3b5c':n.energy<50?'#ff8c3d':'#00f0a0';
    const sel=n.id===selectedNodeId?' sel':'';
    return '<div class="roster-row'+sel+'" onclick="selectNode(\''+n.id+'\')">'+
      '<span class="roster-ic" style="color:'+rc.color+'">'+rc.icon+'</span>'+
      '<span class="roster-nm" title="'+n.id+'">'+n.id+'</span>'+
      '<span class="roster-bh">'+(n.behavior||'idle')+'</span>'+
      '<span class="roster-en" style="color:'+eCol+'">'+n.energy+'%</span></div>';
  }).join('')+(nodes.length>20?'<div style="text-align:center;padding:4px;color:var(--text-dim);font-size:10px">+'+ (nodes.length-20) +' more</div>':'');
}

// ===== EVENT DETECTION + TOASTS =====
function detectEvents(d,nodes,now){
  nodes.forEach(n=>{
    if(n.faults>0&&n.faults!==(n._pf||0)){
      addLog(now,n.id+' \u26A0 faults: '+n.faults,'warn');
      toast(n.id+' has '+n.faults+' fault'+(n.faults>1?'s':''),'warn');
    }
    n._pf=n.faults;
    if(n.hot_swaps>0&&n.hot_swaps!==(n._ps||0)){
      addLog(now,n.id+' hot-swap \u2192 '+(n.behavior||'idle'),'good');
      toast(n.id+' hot-swapped to '+(n.behavior||'idle'),'good');
    }
    n._ps=n.hot_swaps;
    if(n.is_isolated&&!n._wi){addLog(now,n.id+' ISOLATED','err');toast(n.id+' lost mesh connection','err');n._wi=true}
    else if(!n.is_isolated&&n._wi){addLog(now,n.id+' rejoined mesh','good');toast(n.id+' reconnected to mesh','good');n._wi=false}
    if(n.energy<15&&n.energy>0&&!n._lowWarn){addLog(now,n.id+' low battery: '+n.energy+'%','warn');n._lowWarn=true}
    else if(n.energy>=15)n._lowWarn=false;
  });
}

function addLog(time,msg,cls){
  const key=msg;if(eventLog.length&&eventLog[eventLog.length-1].msg===key)return;
  eventLog.push({time,msg,cls:cls||''});if(eventLog.length>MAX_LOG)eventLog.shift();
  document.getElementById('eventLog').innerHTML=eventLog.slice().reverse().map(l=>
    '<div class="log-item"><span class="log-tm">T+'+l.time+'</span><span class="log-'+l.cls+'">'+l.msg+'</span></div>'
  ).join('');
}

function toast(msg,type){
  const tc=document.getElementById('toastContainer');
  const icons={warn:'\u26A0',err:'\u2716',good:'\u2714',info:'\u2139'};
  const t=document.createElement('div');
  t.className='toast t-'+type;
  t.innerHTML='<span class="t-ico">'+(icons[type]||'')+'</span>'+msg;
  tc.appendChild(t);
  setTimeout(()=>{if(t.parentNode)t.parentNode.removeChild(t)},4000);
}

// ===== NODE SELECTION & DETAIL PANEL =====
function selectNode(nid){
  selectedNodeId=nid;
  renderRoster();
  if(!swarmData||!swarmData.nodes)return;
  const n=swarmData.nodes.find(x=>x.id===nid);
  if(!n)return;
  const rc=ROLE_CONFIG[n.role]||DC;
  const eCol=n.energy<20?'#ff3b5c':n.energy<50?'#ff8c3d':'#00f0a0';
  document.getElementById('detailPanel').classList.add('open');
  document.getElementById('dpTitle').textContent=n.id;
  document.getElementById('dpBody').innerHTML=
    '<div class="dp-section"><h4>Overview</h4>'+
    '<div class="dp-kv"><span class="dp-k">Role</span><span class="dp-v" style="color:'+rc.color+'">'+rc.label+'</span></div>'+
    '<div class="dp-kv"><span class="dp-k">Behavior</span><span class="dp-v">'+(n.behavior||'idle')+'</span></div>'+
    '<div class="dp-kv"><span class="dp-k">State</span><span class="dp-v">'+(n.state||'running')+'</span></div>'+
    '<div class="dp-kv"><span class="dp-k">Energy</span><span class="dp-v" style="color:'+eCol+'">'+n.energy+'%</span></div>'+
    '<div class="em-mini"><div class="em-fill" style="width:'+n.energy+'%;background:'+eCol+';"></div></div></div>'+
    '<div class="dp-section"><h4>Position</h4>'+
    '<div class="dp-kv"><span class="dp-k">X</span><span class="dp-v">'+n.x.toFixed(2)+'</span></div>'+
    '<div class="dp-kv"><span class="dp-k">Y</span><span class="dp-v">'+n.y.toFixed(2)+'</span></div>'+
    '<div class="dp-kv"><span class="dp-k">Z</span><span class="dp-v">'+n.z.toFixed(2)+'</span></div>'+
    '<div class="dp-kv"><span class="dp-k">Heading</span><span class="dp-v">'+(n.heading?n.heading.toFixed(2)+' rad':'--')+'</span></div></div>'+
    '<div class="dp-section"><h4>Motors</h4>'+
    '<div class="dp-kv"><span class="dp-k">Left PWM</span><span class="dp-v">'+n.motorL+'</span></div>'+
    '<div class="dp-kv"><span class="dp-k">Right PWM</span><span class="dp-v">'+n.motorR+'</span></div></div>'+
    '<div class="dp-section"><h4>Network</h4>'+
    '<div class="dp-kv"><span class="dp-k">Neighbors</span><span class="dp-v">'+(n.neighbors||0)+'</span></div>'+
    '<div class="dp-kv"><span class="dp-k">Isolated</span><span class="dp-v">'+(n.is_isolated?'YES':'no')+'</span></div>'+
    '<div class="dp-kv"><span class="dp-k">Faults</span><span class="dp-v">'+(n.faults||0)+'</span></div>'+
    '<div class="dp-kv"><span class="dp-k">Hot Swaps</span><span class="dp-v">'+(n.hot_swaps||0)+'</span></div></div>';
}

function closeDetail(){document.getElementById('detailPanel').classList.remove('open');selectedNodeId=null;renderRoster()}

// ===== COMMANDS =====
async function sendCmd(nodeId,cmd,params){
  try{
    await fetch('/api/command',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({node_id:nodeId,command:cmd,params:params||{}})});
    toast('Sent '+cmd+' to '+(nodeId==='all'?'all nodes':nodeId),'info');
  }catch(e){toast('Command failed: '+e,'err')}
}

// ===== EXPORT =====
function exportData(){
  if(!swarmData){toast('No data to export','warn');return}
  const blob=new Blob([JSON.stringify({swarm:swarmData,history:history},null,2)],{type:'application/json'});
  const a=document.createElement('a');a.href=URL.createObjectURL(blob);
  a.download='aetherswarm_'+Date.now()+'.json';a.click();
  toast('Telemetry exported','good');
}

// ===== VIEW MODES =====
function setViewMode(m){
  viewMode=m;
  ['btnNormal','btnHeat','btnMesh','btnTrail'].forEach(id=>document.getElementById(id).classList.remove('active'));
  document.getElementById(m==='normal'?'btnNormal':m==='heat'?'btnHeat':m==='meshOnly'?'btnMesh':'btnTrail').classList.add('active');
  document.getElementById('statusViewMode').textContent=m==='normal'?'Normal':m==='heat'?'Heatmap':m==='meshOnly'?'Mesh':'Trails';
}

// ===== SIDEBAR TOGGLE =====
function toggleSidebar(){
  const p=document.getElementById('leftPanel');
  const b=document.getElementById('toggleBtn');
  p.classList.toggle('collapsed');
  b.classList.toggle('shifted');
  b.textContent=p.classList.contains('collapsed')?'\u25B6':'\u25C0';
  setTimeout(resize,350);
}

// ===== LEGEND =====
function buildLegend(nodes){
  const roles={};nodes.forEach(n=>roles[n.role]=true);
  document.getElementById('legend').innerHTML=Object.keys(roles).map(r=>{
    const rc=ROLE_CONFIG[r]||DC;
    return '<div class="lr"><div class="leg-dot" style="background:'+rc.color+';box-shadow:0 0 6px '+rc.color+';"></div>'+rc.label+'</div>';
  }).join('');
}

// ===== CANVAS DRAWING =====
let lerpFactor=0.35;
function drawSwarm(data){
  const W=canvas.width/devicePixelRatio,H=canvas.height/devicePixelRatio;
  ctx.clearRect(0,0,W,H);
  if(!data||!data.nodes||data.nodes.length===0){
    ctx.fillStyle='#64748b';ctx.font='14px Inter,sans-serif';ctx.textAlign='center';
    ctx.fillText('No swarm data - run a simulation',W/2,H/2);return;
  }
  const nodes=data.nodes;
  const cx=W/2,cy=H/2;

  // Auto-scale
  let minX=Infinity,maxX=-Infinity,minY=Infinity,maxY=-Infinity;
  nodes.forEach(n=>{if(n.x<minX)minX=n.x;if(n.x>maxX)maxX=n.x;if(n.y<minY)minY=n.y;if(n.y>maxY)maxY=n.y});
  const spanX=Math.max(maxX-minX,40),spanY=Math.max(maxY-minY,40);
  const scale=Math.min((W*0.85)/spanX,(H*0.85)/spanY);
  const ox=cx-((minX+maxX)/2)*scale,oy=cy+((minY+maxY)/2)*scale;
  document.getElementById('readoutScale').textContent='1:'+Math.round(1/scale);

  // ---- HEATMAP ----
  if(viewMode==='heat'){
    const cellSize=Math.max(spanX,spanY)/20;
    for(let gx=Math.floor(minX/cellSize)*cellSize;gx<=Math.ceil(maxX/cellSize)*cellSize;gx+=cellSize){
      for(let gy=Math.floor(minY/cellSize)*cellSize;gy<=Math.ceil(maxY/cellSize)*cellSize;gy+=cellSize){
        let density=0;
        nodes.forEach(n=>{if(n.x>=gx&&n.x<gx+cellSize&&n.y>=gy&&n.y<gy+cellSize)density++});
        const alpha=Math.min(0.7,density/nodes.length*5);
        if(alpha>0.01){
          const sx=ox+gx*scale,sy=oy-gy*scale;
          ctx.fillStyle='rgba(0,212,255,'+alpha+')';
          ctx.fillRect(sx,sy-cellSize*scale,cellSize*scale,cellSize*scale);
        }
      }
    }
  }

  // Grid
  const gs=Math.max(spanX,spanY)/5;
  ctx.strokeStyle='rgba(30,48,72,0.25)';ctx.lineWidth=0.5;
  const gStart=Math.floor(minX/gs)*gs,gEnd=Math.ceil(maxX/gs)*gs;
  for(let gx=gStart;gx<=gEnd;gx+=gs){
    const sx=ox+gx*scale;
    ctx.beginPath();ctx.moveTo(sx,0);ctx.lineTo(sx,H);ctx.stroke();
    ctx.fillStyle='rgba(100,116,139,0.25)';ctx.font='8px monospace';ctx.textAlign='center';
    ctx.fillText(Math.round(gx),sx,12);
  }
  for(let gy=gStart;gy<=gEnd;gy+=gs){
    const sy=oy-gy*scale;
    ctx.beginPath();ctx.moveTo(0,sy);ctx.lineTo(W,sy);ctx.stroke();
    ctx.fillText(Math.round(gy),14,sy+3);
  }

  // Trails
  if(viewMode!=='meshOnly'){
    nodes.forEach(n=>{
      if(!trailMap[n.id])trailMap[n.id]=[];
      trailMap[n.id].push({x:n.x,y:n.y});
      if(trailMap[n.id].length>MAX_TRAIL)trailMap[n.id].shift();
    });
    nodes.forEach(n=>{
      const trail=trailMap[n.id]||[];if(trail.length<2)return;
      const rc=ROLE_CONFIG[n.role]||DC;
      for(let i=1;i<trail.length;i++){
        const alpha=(i/trail.length*0.35).toFixed(2);
        ctx.strokeStyle=rc.color+Math.floor(parseFloat(alpha)*255).toString(16).padStart(2,'0');
        ctx.lineWidth=1.2;ctx.beginPath();
        ctx.moveTo(ox+trail[i-1].x*scale,oy-trail[i-1].y*scale);
        ctx.lineTo(ox+trail[i].x*scale,oy-trail[i].y*scale);
        ctx.stroke();
      }
    });
  }

  // Mesh connections (quality-colored)
  if(viewMode!=='trails'){
    for(let i=0;i<nodes.length;i++){
      for(let j=i+1;j<nodes.length;j++){
        const dx=nodes[i].x-nodes[j].x,dy=nodes[i].y-nodes[j].y;
        const dist=Math.sqrt(dx*dx+dy*dy);
        if(dist<35){
          const quality=1-dist/35;
          let col;
          if(quality>0.5)col='rgba(0,240,160,'+(quality*0.18).toFixed(2)+')';
          else if(quality>0.2)col='rgba(255,140,61,'+(quality*0.18).toFixed(2)+')';
          else col='rgba(255,59,92,'+(quality*0.12).toFixed(2)+')';
          ctx.strokeStyle=col;ctx.lineWidth=0.6;
          ctx.beginPath();
          ctx.moveTo(ox+nodes[i].x*scale,oy-nodes[i].y*scale);
          ctx.lineTo(ox+nodes[j].x*scale,oy-nodes[j].y*scale);
          ctx.stroke();
        }
      }
    }
  }

  // Nodes (with trajectory vectors)
  nodes.forEach(n=>{
    const lx=n._px!==undefined?(n._px+(n.x-n._px)*lerpFactor):n.x;
    const ly=n._py!==undefined?(n._py+(n.y-n._py)*lerpFactor):n.y;
    const x=ox+lx*scale,y=oy-ly*scale;
    const rc=ROLE_CONFIG[n.role]||DC;
    const isLow=n.energy<20,isSel=n.id===selectedNodeId;

    // Selection ring
    if(isSel){
      ctx.strokeStyle='#00d4ff';ctx.lineWidth=2;
      ctx.beginPath();ctx.arc(x,y,rc.size+8,0,Math.PI*2);ctx.stroke();
      ctx.strokeStyle='rgba(0,212,255,0.3)';ctx.lineWidth=1;ctx.setLineDash([3,3]);
      ctx.beginPath();ctx.arc(x,y,rc.size+11,0,Math.PI*2);ctx.stroke();ctx.setLineDash([]);
    }

    // Trajectory vector
    if(viewMode!=='meshOnly'&&n.heading!==undefined){
      const aheadLen=rc.size*2.2;
      const hx=x+Math.cos(n.heading)*aheadLen,hy=y-Math.sin(n.heading)*aheadLen;
      ctx.strokeStyle=rc.color+'88';ctx.lineWidth=1.5;ctx.beginPath();
      ctx.moveTo(x+Math.cos(n.heading)*rc.size,y-Math.sin(n.heading)*rc.size);
      ctx.lineTo(hx,hy);ctx.stroke();
      // arrowhead
      const ahLen=4;
      ctx.fillStyle=rc.color+'88';
      ctx.beginPath();ctx.moveTo(hx,hy);
      ctx.lineTo(hx-Math.cos(n.heading-1.2)*ahLen,hy+Math.sin(n.heading-1.2)*ahLen);
      ctx.lineTo(hx-Math.cos(n.heading+1.2)*ahLen,hy+Math.sin(n.heading+1.2)*ahLen);
      ctx.closePath();ctx.fill();
    }

    // Glow
    if(!n.is_isolated){ctx.shadowColor=rc.color;ctx.shadowBlur=14}else{ctx.shadowBlur=0}

    // Energy ring
    const ringR=rc.size+4;
    ctx.beginPath();
    ctx.arc(x,y,ringR,-Math.PI/2,-Math.PI/2+(n.energy/100)*Math.PI*2);
    ctx.strokeStyle=n.energy<20?'#ff3b5c':n.energy<50?'#ff8c3d':'#00f0a0';
    ctx.lineWidth=1.8;ctx.stroke();

    // Icon
    if(!n.is_isolated)ctx.shadowBlur=14;else ctx.shadowBlur=0;
    ctx.fillStyle=rc.color;
    ctx.font='bold '+(rc.size*2)+'px Inter,sans-serif';
    ctx.textAlign='center';ctx.textBaseline='middle';
    ctx.fillText(rc.icon,x,y);
    ctx.shadowBlur=0;

    // Low energy warning
    if(isLow){
      ctx.strokeStyle='#ff3b5c';ctx.lineWidth=1.5;ctx.setLineDash([2,2]);
      ctx.beginPath();ctx.arc(x,y,rc.size+6,0,Math.PI*2);ctx.stroke();ctx.setLineDash([]);
    }

    // Isolated marker
    if(n.is_isolated){
      ctx.strokeStyle='#ff3b5c';ctx.lineWidth=1;ctx.setLineDash([2,2]);
      ctx.beginPath();ctx.arc(x,y,rc.size+7,0,Math.PI*2);ctx.stroke();ctx.setLineDash([]);
    }
  });

  // FPS
  frameCount++;const nt=performance.now();
  if(nt-fpsTime>=1000){currentFPS=Math.round(frameCount/((nt-fpsTime)/1000));frameCount=0;fpsTime=nt;document.getElementById('readoutFPS').textContent=currentFPS+' fps'}
}

// ===== TOOLTIP =====
canvas.addEventListener('mousemove',function(e){
  if(!swarmData||!swarmData.nodes)return;
  const W=canvas.width/devicePixelRatio,H=canvas.height/devicePixelRatio;
  const nodes=swarmData.nodes;
  let mnX=Infinity,mxX=-Infinity,mnY=Infinity,mxY=-Infinity;
  nodes.forEach(n=>{if(n.x<mnX)mnX=n.x;if(n.x>mxX)mxX=n.x;if(n.y<mnY)mnY=n.y;if(n.y>mxY)mxY=n.y});
  const sc=Math.min((W*0.85)/Math.max(mxX-mnX,40),(H*0.85)/Math.max(mxY-mnY,40));
  const ox2=W/2-((mnX+mxX)/2)*sc,oy2=H/2+((mnY+mxY)/2)*sc;
  const mx=e.offsetX,my=e.offsetY;let found=false;
  for(let i=0;i<nodes.length;i++){
    const n=nodes[i];
    const x=ox2+n.x*sc,y=oy2-n.y*sc;
    if(Math.sqrt((mx-x)*(mx-x)+(my-y)*(my-y))<14){
      tooltip.style.display='block';
      tooltip.style.left=Math.min(e.offsetX+16,W-240)+'px';
      tooltip.style.top=Math.min(e.offsetY+16,H-240)+'px';
      const rc=ROLE_CONFIG[n.role]||DC;
      const eCol=n.energy<20?'#ff3b5c':n.energy<50?'#ff8c3d':'#00f0a0';
      tooltip.innerHTML='<div class="tt-id">'+n.id+'</div>'+
        '<div class="tt-role">'+rc.label+'</div>'+
        '<div class="tt-rw"><span class="tt-lb">Position</span><span class="tt-vl">('+n.x.toFixed(1)+', '+n.y.toFixed(1)+', '+n.z.toFixed(1)+')</span></div>'+
        '<div class="tt-rw"><span class="tt-lb">Behavior</span><span class="tt-vl">'+(n.behavior||'idle')+'</span></div>'+
        '<div class="tt-rw"><span class="tt-lb">Energy</span><span class="tt-vl" style="color:'+eCol+'">'+n.energy+'%</span></div>'+
        '<div class="tt-rw"><span class="tt-lb">Motors</span><span class="tt-vl">L:'+n.motorL+' R:'+n.motorR+'</span></div>'+
        '<div class="tt-rw"><span class="tt-lb">Neighbors</span><span class="tt-vl">'+(n.neighbors||0)+'</span></div>'+
        '<div class="tt-rw"><span class="tt-lb">Faults / Swaps</span><span class="tt-vl">'+(n.faults||0)+' / '+(n.hot_swaps||0)+'</span></div>'+
        '<div class="em-mini"><div class="em-fill" style="width:'+n.energy+'%;background:'+eCol+';"></div></div>'+
        (n.is_isolated?'<div class="tt-wrn">\u26A0 ISOLATED</div>':'');
      found=true;break;
    }
  }
  if(!found)tooltip.style.display='none';
});
canvas.addEventListener('mouseleave',()=>tooltip.style.display='none');

// ===== CLICK TO SELECT =====
canvas.addEventListener('click',function(e){
  if(!swarmData||!swarmData.nodes)return;
  const W=canvas.width/devicePixelRatio,H=canvas.height/devicePixelRatio;
  const nodes=swarmData.nodes;
  let mnX=Infinity,mxX=-Infinity,mnY=Infinity,mxY=-Infinity;
  nodes.forEach(n=>{if(n.x<mnX)mnX=n.x;if(n.x>mxX)mxX=n.x;if(n.y<mnY)mnY=n.y;if(n.y>mxY)mxY=n.y});
  const sc=Math.min((W*0.85)/Math.max(mxX-mnX,40),(H*0.85)/Math.max(mxY-mnY,40));
  const ox2=W/2-((mnX+mxX)/2)*sc,oy2=H/2+((mnY+mxY)/2)*sc;
  const mx=e.offsetX,my=e.offsetY;
  for(let i=0;i<nodes.length;i++){
    const n=nodes[i],x=ox2+n.x*sc,y=oy2-n.y*sc;
    if(Math.sqrt((mx-x)*(mx-x)+(my-y)*(my-y))<14){selectNode(n.id);return}
  }
  closeDetail();
});

// ===== KEYBOARD SHORTCUTS =====
document.addEventListener('keydown',function(e){
  switch(e.key.toLowerCase()){
    case 'f':toggleSidebar();break;
    case 'h':setViewMode('heat');break;
    case 'n':setViewMode('normal');break;
    case 'm':setViewMode('meshOnly');break;
    case 't':setViewMode('trails');break;
    case 'escape':closeDetail();break;
    case 'e':exportData();break;
  }
});

// ===== ANIMATION LOOP =====
function animate(){
  if(swarmData)drawSwarm(swarmData);
  requestAnimationFrame(animate);
}
requestAnimationFrame(animate);

// Trail cleanup
setInterval(()=>{
  const keys=Object.keys(trailMap);
  if(keys.length>60){const td=keys.slice(0,keys.length-45);td.forEach(k=>delete trailMap[k])}
},5000);

console.log('%c AetherSwarm Command Center v2.0 %cReady',
  'color:#00d4ff;font-size:16px;font-weight:bold','color:#e2e8f0');
console.log('%c Shortcuts: F=toggle sidebar, N/H/M/T=view modes, E=export, Esc=close detail',
  'color:#64748b;font-size:10px');
</script>
</body>
</html>"""
