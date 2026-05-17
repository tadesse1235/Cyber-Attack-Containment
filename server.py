import os
import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from typing import Dict, Any, List, Optional

from simulator import NetworkSimulator
from model import HeteroGNN
from train import convert_to_tensors
from rl_agent import ContainmentRLAgent

app = FastAPI(title="Cyber-Attack GNN Containment API")

# Enable CORS for local testing
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global instances of Simulator and GNN
simulator = NetworkSimulator(seed=42)
in_features = {"client": 5, "switch": 5, "router": 5, "server": 5, "firewall": 5}
model = HeteroGNN(in_features, embed_dim=32, num_layers=2)
rl_agent = ContainmentRLAgent()
rl_cumulative_reward = 0.0

# Load trained GNN weights if they exist
model_path = "gnn_model.pt"
if os.path.exists(model_path):
    try:
        model.load_state_dict(torch.load(model_path, map_location=torch.device('cpu')))
        print("Successfully loaded pre-trained GNN model weights.")
    except Exception as e:
        print(f"Error loading GNN weights: {e}. Running with uninitialized model.")
else:
    print("Pre-trained model weights not found. Run training first to get accurate predictions.")

model.eval()

# Keep a session history of graph snapshots for interactive online training
session_snapshots = []

# Pydantic models for API requests
class ContainmentRequest(BaseModel):
    nodes: Dict[str, bool] = {}  # node_id -> quarantined status
    edges: Dict[str, bool] = {}  # "u--v" -> active status

class ActionRequest(BaseModel):
    target: str  # "node_id" or "u--v"
    action: str  # "quarantine", "restore", "cut", "reconnect", "deploy_honeypot"

class ExplainRequest(BaseModel):
    node_id: str

@app.post("/api/network/reset")
def reset_network(seed: Optional[int] = 42):
    global simulator, session_snapshots
    simulator = NetworkSimulator(seed=seed)
    session_snapshots = []
    # Save the initial step
    session_snapshots.append(simulator.get_heterogeneous_data())
    return {"status": "success", "message": "Simulation reset successfully."}

@app.get("/api/network/state")
def get_network_state():
    # Retrieve the raw network state
    node_list = []
    for node_id, attr in simulator.nodes.items():
        node_list.append({
            "id": node_id,
            "type": attr["type"],
            "vulnerability": attr["vulnerability"],
            "threat_status": attr["threat_status"],
            "cpu": attr["cpu"],
            "traffic_load": attr["traffic_load"],
            "is_critical": attr["is_critical"],
            "quarantined": attr["quarantined"],
            "is_honeypot": attr.get("is_honeypot", False)
        })
        
    edge_list = []
    for (u, v), props in simulator.edges.items():
        # Avoid duplicating bidirectional connections in the visualization edge list
        # We will expose each directed edge but visualizer can group them
        edge_list.append({
            "source": u,
            "target": v,
            "base_latency": props["base_latency"],
            "latency": props["latency"],
            "capacity": props["capacity"],
            "load": props["load"],
            "active": props["active"]
        })
        
    # Get GNN predictions on current state
    gnn_preds = run_gnn_inference()
    
    return {
        "time_step": simulator.time_step,
        "attack_active": simulator.attack_active,
        "nodes": node_list,
        "edges": edge_list,
        "gnn_predictions": gnn_preds,
        "infected_count": sum(1 for n in simulator.nodes.values() if n["threat_status"] == 1),
        "total_nodes": len(simulator.nodes),
        "packet_delivery_rate": simulator.routed_history[-1] if simulator.routed_history else 1.0,
        "average_latency": simulator.latency_history[-1] if simulator.latency_history else 1.0
    }

@app.post("/api/network/step")
def step_network(payload: Optional[ContainmentRequest] = None):
    global session_snapshots
    
    # Parse containment payload
    sim_actions = {}
    if payload:
        # Node quarantines
        for node_id, quarantined in payload.nodes.items():
            sim_actions[node_id] = quarantined
        # Edge cuts
        for edge_str, active in payload.edges.items():
            if "--" in edge_str:
                u, v = edge_str.split("--")
                sim_actions[(u, v)] = active
                
    result = simulator.step(containment_actions=sim_actions)
    
    # Add snapshot to session history
    session_snapshots.append(simulator.get_heterogeneous_data())
    if len(session_snapshots) > 100:  # Keep last 100 snapshots
        session_snapshots.pop(0)
        
    return {"status": "success", "step_result": result}

@app.post("/api/network/attack")
def trigger_cyber_attack(client_id: Optional[str] = None):
    if client_id and client_id not in simulator.clients:
        raise HTTPException(status_code=400, detail="Invalid client ID.")
    
    compromised_client = simulator.trigger_attack(target_client=client_id)
    return {"status": "success", "compromised_node": compromised_client}

@app.post("/api/network/action")
def manual_action(payload: ActionRequest):
    # Perform manual quarantine or edge cut immediately
    if payload.action == "quarantine":
        if payload.target in simulator.nodes:
            simulator.nodes[payload.target]["quarantined"] = True
    elif payload.action == "restore":
        if payload.target in simulator.nodes:
            simulator.nodes[payload.target]["quarantined"] = False
    elif payload.action == "deploy_honeypot":
        if payload.target in simulator.nodes:
            simulator.deploy_honeypot(payload.target)
    elif payload.action == "cut":
        if "--" in payload.target:
            u, v = payload.target.split("--")
            if (u, v) in simulator.edges:
                simulator.edges[(u, v)]["active"] = False
            if (v, u) in simulator.edges:
                simulator.edges[(v, u)]["active"] = False
    elif payload.action == "reconnect":
        if "--" in payload.target:
            u, v = payload.target.split("--")
            if (u, v) in simulator.edges:
                simulator.edges[(u, v)]["active"] = True
            if (v, u) in simulator.edges:
                simulator.edges[(v, u)]["active"] = True
                
    simulator._sync_nx_graph()
    return {"status": "success", "message": f"Action {payload.action} executed on {payload.target}."}

@app.post("/api/network/contain")
def gnn_auto_contain(mode: str = "gnn"):
    """
    Executes containment based on the trained model predictions (GNN) or Deep RL agent.
    """
    global rl_cumulative_reward
    preds = run_gnn_inference()
    containment_count = 0
    sim_actions = {}
    
    rl_actions_taken = []
    
    for edge_id, edge_pred in preds["edges"].items():
        u, v = edge_id.split("--")
        
        if mode == "rl":
            u_threat = preds["nodes"][u]["compromise_probability"]
            v_threat = preds["nodes"][v]["compromise_probability"]
            is_critical = 1.0 if (simulator.nodes[u]["is_critical"] > 0 or simulator.nodes[v]["is_critical"] > 0) else 0.0
            q_prob = edge_pred["quarantine_probability"]
            latency = edge_pred["predicted_latency"]
            
            state_tensor = torch.tensor([u_threat, v_threat, is_critical, q_prob, latency], dtype=torch.float32)
            
            action = rl_agent.select_action(state_tensor)
            if action == 1:
                sim_actions[(u, v)] = False
                containment_count += 1
                
            rl_actions_taken.append({"state": state_tensor, "action": action})
        else:
            if edge_pred["quarantine_probability"] > 0.5:
                # Cut this link
                sim_actions[(u, v)] = False
                containment_count += 1
                
    # Track state before step for reward calculation
    prev_infected = sum(1 for n in simulator.nodes.values() if n["threat_status"] == 1)

    if containment_count > 0:
        result = simulator.step(containment_actions=sim_actions)
    else:
        result = simulator.step()
        
    if mode == "rl":
        new_infected = result["infected_count"]
        reward = 0.0
        
        # Reward for stopping infections
        if new_infected <= prev_infected:
            reward += 2.0
        else:
            reward -= (new_infected - prev_infected) * 5.0
            
        # Penalty for aggressive cutting (disruption)
        reward -= containment_count * 0.5
        
        rl_cumulative_reward += reward
        
        # Store and Train RL
        for item in rl_actions_taken:
            rl_agent.store_transition(item["state"], item["action"], reward)
        rl_agent.optimize_model()
        
        msg = f"RL Agent contained attack. Cumulative Reward: {rl_cumulative_reward}"
    else:
        if containment_count > 0:
            msg = f"GNN contained attack by severing {containment_count} compromised connections."
        else:
            msg = "GNN analyzed network. No high-risk compromised links detected. Advanced step normally."
            
    return {
        "status": "success", 
        "links_quarantined": containment_count, 
        "message": msg, 
        "rl_reward": rl_cumulative_reward
    }

@app.post("/api/model/train")
def train_online():
    """
    Triggers dynamic online model training using current session snapshot history.
    This lets the GNN adapt in real-time to active user patterns.
    """
    global model, session_snapshots
    if len(session_snapshots) < 10:
        raise HTTPException(status_code=400, detail="Not enough data points yet. Perform at least 10 simulation steps to accumulate session history.")
        
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.005)
    bce_loss = nn.BCEWithLogitsLoss()
    mse_loss = nn.MSELoss()
    
    losses = []
    
    # Train for 5 quick epochs to avoid freezing the API
    for epoch in range(5):
        epoch_loss = 0.0
        for data in session_snapshots:
            tensors = convert_to_tensors(data, device="cpu")
            optimizer.zero_grad()
            
            node_logits, edge_latency_pred, edge_quarantine_logits = model(
                tensors["x_dict"], tensors["edge_index_dict"]
            )
            
            loss_node = 0.0
            node_count = 0
            for ntype, logits in node_logits.items():
                y = tensors["y_dict"][ntype]
                if len(y) > 0:
                    loss_node += bce_loss(logits, y)
                    node_count += 1
            if node_count > 0:
                loss_node /= node_count
                
            loss_link = 0.0
            link_count = 0
            for rel, logits in edge_quarantine_logits.items():
                y = tensors["edge_targets"][rel]
                if len(y) > 0:
                    loss_link += bce_loss(logits, y)
                    link_count += 1
            if link_count > 0:
                loss_link /= link_count
                
            loss_latency = 0.0
            lat_count = 0
            for rel, preds in edge_latency_pred.items():
                y = tensors["edge_latency"][rel]
                if len(y) > 0:
                    loss_latency += mse_loss(preds, y)
                    lat_count += 1
            if lat_count > 0:
                loss_latency /= lat_count
                
            total_loss = loss_node * 1.5 + loss_link * 1.0 + loss_latency * 0.05
            total_loss.backward()
            optimizer.step()
            epoch_loss += total_loss.item()
            
        losses.append(epoch_loss / len(session_snapshots))
        
    model.eval()
    # Save the newly adapted model weights
    torch.save(model.state_dict(), model_path)
    
    return {"status": "success", "message": "Online model adaptation complete.", "epochs_trained": 5, "final_loss": losses[-1]}

@app.post("/api/network/explain")
def explain_gnn_prediction(payload: ExplainRequest):
    """
    XAI via edge perturbation. Identifies the neighbor that most influences 
    the given node's compromise probability by temporarily masking edges.
    """
    node_id = payload.node_id
    if node_id not in simulator.nodes:
        raise HTTPException(404, "Node not found")
        
    # Baseline
    base_preds = run_gnn_inference()
    if node_id not in base_preds["nodes"]:
        return {"status": "error", "message": "No prediction available."}
        
    base_prob = base_preds["nodes"][node_id]["compromise_probability"]
    
    # Get neighbors
    neighbors = list(simulator.nx_graph.neighbors(node_id)) + list(simulator.nx_graph.predecessors(node_id))
    neighbors = list(set(neighbors))
    
    influences = []
    
    for neighbor in neighbors:
        # Save edge states
        edges_to_restore = []
        if (node_id, neighbor) in simulator.edges and simulator.edges[(node_id, neighbor)]["active"]:
            simulator.edges[(node_id, neighbor)]["active"] = False
            edges_to_restore.append((node_id, neighbor))
        if (neighbor, node_id) in simulator.edges and simulator.edges[(neighbor, node_id)]["active"]:
            simulator.edges[(neighbor, node_id)]["active"] = False
            edges_to_restore.append((neighbor, node_id))
            
        if not edges_to_restore:
            continue
            
        # Rerun inference
        new_preds = run_gnn_inference()
        new_prob = new_preds["nodes"][node_id]["compromise_probability"]
        
        # Calculate drop in probability (influence)
        influence = base_prob - new_prob
        influences.append({
            "neighbor": neighbor,
            "influence": round(influence, 4),
            "edge": f"{neighbor}--{node_id}" # For visualization
        })
        
        # Restore edges
        for u, v in edges_to_restore:
            simulator.edges[(u, v)]["active"] = True
            
    # Sort by influence (highest drop first)
    influences.sort(key=lambda x: x["influence"], reverse=True)
    
    # Determine the primary threat vector
    primary_vector = influences[0] if influences and influences[0]["influence"] > 0 else None
    
    return {
        "status": "success", 
        "node": node_id,
        "base_probability": base_prob,
        "influences": influences,
        "primary_vector": primary_vector
    }


def run_gnn_inference():
    """
    Formats the active simulator state and runs a PyTorch model forward pass.
    """
    model.eval()
    data = simulator.get_heterogeneous_data()
    tensors = convert_to_tensors(data, device="cpu")
    
    with torch.no_grad():
        node_logits, edge_latency_pred, edge_quarantine_logits = model(
            tensors["x_dict"], tensors["edge_index_dict"]
        )
        
    # Format node scores
    # We map back local indexes to global node IDs
    node_preds = {}
    global_to_local = data["global_to_local"]
    
    for node_id, (ntype, local_idx) in global_to_local.items():
        logits = node_logits[ntype]
        if len(logits) > local_idx:
            prob = torch.sigmoid(logits[local_idx]).item()
        else:
            prob = 0.0
        node_preds[node_id] = {
            "compromise_probability": round(prob, 4),
            "threat_alert_level": "CRITICAL" if prob > 0.8 else "WARNING" if prob > 0.5 else "SAFE"
        }
        
    # Format edge scores
    edge_preds = {}
    for rel, logits in edge_quarantine_logits.items():
        src_type, _, dst_type = rel
        edge_index = data["edge_indices"][rel]
        
        for i in range(edge_index.shape[1]):
            src_local = edge_index[0, i]
            dst_local = edge_index[1, i]
            
            # Find global names
            src_name = None
            dst_name = None
            for node_id, (ntype, local_idx) in global_to_local.items():
                if ntype == src_type and local_idx == src_local:
                    src_name = node_id
                if ntype == dst_type and local_idx == dst_local:
                    dst_name = node_id
                    
            if src_name and dst_name:
                edge_id = f"{src_name}--{dst_name}"
                
                # Get quarantine prediction
                q_prob = torch.sigmoid(logits[i]).item()
                # Get latency prediction
                lat_pred = edge_latency_pred[rel][i].item()
                
                edge_preds[edge_id] = {
                    "quarantine_probability": round(q_prob, 4),
                    "predicted_latency": round(max(0.1, lat_pred), 2)
                }
                
    return {
        "nodes": node_preds,
        "edges": edge_preds
    }

# Mount frontend assets
os.makedirs("dashboard", exist_ok=True)
app.mount("/", StaticFiles(directory="dashboard", html=True), name="dashboard")
