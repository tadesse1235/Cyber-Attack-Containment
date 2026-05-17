// Frontend State Machine
const STATE = {
    timeStep: 0,
    nodes: [],
    edges: [],
    gnnPredictions: { nodes: {}, edges: {} },
    selectedNodeId: null,
    isPlaying: false,
    playInterval: null,
    autoGnnIsolation: false,
    containmentMode: "gnn",
    historySnapshots: 0,
    
    // Telemetry History for Chart.js
    history: {
        steps: [],
        infected: [],
        routingSuccess: [],
        latency: []
    }
};

// Global Visualizer Objects
// NOTE: vis.DataSet MUST be initialized inside DOMContentLoaded, not at module
// load time, to avoid a ReferenceError crash if the CDN hasn't evaluated yet.
let networkVisualizer = null;
let visNodesDataset = null;
let visEdgesDataset = null;
let metricsChart = null;

// Backend Endpoint Host
const API_BASE = "http://localhost:8000/api";

// Initialize Dashboard
document.addEventListener("DOMContentLoaded", () => {
    // Safety guard: ensure vis.js CDN has loaded before using it
    try {
        if (typeof vis === 'undefined') {
            throw new Error("vis-network CDN failed to load");
        }
        visNodesDataset = new vis.DataSet([]);
        visEdgesDataset = new vis.DataSet([]);
    } catch(e) {
        console.error("Graph library error:", e.message);
        const canvas = document.getElementById("network-topology-canvas");
        if (canvas) canvas.innerHTML = `<div style="color:#ff0055;padding:20px;font-family:monospace;font-size:0.85rem">[ERROR] Network graph library failed to load.<br>Check internet connection (CDN required) or use a local copy.<br><br>${e.message}</div>`;
    }

    // Chart.js init — wrapped so a CDN failure never blocks event listeners
    try {
        initCharts();
    } catch(e) {
        console.error("Chart.js init failed:", e.message);
    }

    // Event listeners MUST always be set up — this cannot be inside a try-catch that might skip it
    initEventListeners();

    // Initial network state fetch
    fetchNetworkState(true);
    
    // Auto-poll every 2 seconds
    setInterval(() => {
        if (STATE.isPlaying) {
            triggerStep();
        } else {
            fetchNetworkState();
        }
    }, 2000);

    logTerminal("[SYSTEM] Dashboard initialized. Server connection established.", "system");
});

// 1. Chart.js Setup
function initCharts() {
    const ctx = document.getElementById("live-metrics-chart").getContext("2d");
    metricsChart = new Chart(ctx, {
        type: 'line',
        data: {
            labels: [],
            datasets: [
                {
                    label: 'Infected Nodes',
                    borderColor: '#ff0055',
                    backgroundColor: 'rgba(255, 0, 85, 0.1)',
                    borderWidth: 2,
                    data: [],
                    yAxisID: 'y'
                },
                {
                    label: 'Routing Success (%)',
                    borderColor: '#00ff7f',
                    backgroundColor: 'rgba(0, 255, 127, 0.05)',
                    borderWidth: 2,
                    data: [],
                    yAxisID: 'y1'
                }
            ]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            scales: {
                x: {
                    grid: { color: '#1e293b' },
                    ticks: { color: '#94a3b8', font: { family: 'Fira Code', size: 9 } }
                },
                y: {
                    type: 'linear',
                    display: true,
                    position: 'left',
                    grid: { color: '#1e293b' },
                    ticks: { color: '#ff0055', font: { family: 'Fira Code', size: 9 } },
                    min: 0,
                    max: 30
                },
                y1: {
                    type: 'linear',
                    display: true,
                    position: 'right',
                    grid: { drawOnChartArea: false },
                    ticks: { 
                        color: '#00ff7f', 
                        font: { family: 'Fira Code', size: 9 },
                        callback: function(value) { return value + '%'; }
                    },
                    min: 0,
                    max: 100
                }
            },
            plugins: {
                legend: {
                    labels: {
                        color: '#cbd5e1',
                        font: { family: 'Outfit', size: 10 }
                    }
                }
            }
        }
    });
}

// 2. Fetch Simulator State
async function fetchNetworkState(reconstructGraph = false) {
    try {
        const response = await fetch(`${API_BASE}/network/state`);
        if (!response.ok) throw new Error("Backend server offline.");
        
        const data = await response.json();
        
        // Update local state
        STATE.timeStep = data.time_step;
        STATE.nodes = data.nodes;
        STATE.edges = data.edges;
        STATE.gnnPredictions = data.gnn_predictions;
        STATE.historySnapshots = data.time_step + 1;
        
        // Update stats
        document.getElementById("current-step").innerText = data.time_step;
        document.getElementById("infected-count").innerText = data.infected_count;
        document.getElementById("route-success-rate").innerText = Math.round(data.packet_delivery_rate * 100) + "%";
        document.getElementById("average-latency").innerText = data.average_latency.toFixed(2) + " ms";
        document.getElementById("count-snapshots").innerText = STATE.historySnapshots;
        
        // Record telemetry history
        updateHistory(data);
        
        // Render network graph
        renderNetworkGraph(reconstructGraph);

        // Update legend count badges
        updateNodeTypeCounts();
        
        // Update details panel if selected
        if (STATE.selectedNodeId) {
            showNodeDetails(STATE.selectedNodeId);
        }
        
        // Detect state changes and log to terminal alert feed
        auditInfectionsAndLogs(data);
        
    } catch (error) {
        console.error("Fetch State Error:", error);
        logTerminal(`[ERROR] Failed to fetch server state. Is FastAPI running?`, "system");
    }
}

// 3. Render Topologies with Vis.js
function renderNetworkGraph(reconstruct) {
    const nodes = [];
    const edges = [];
    
    // Style configurations for node types
    const typeStyles = {
        client: { color: '#00ffcc', shape: 'dot', size: 16 },
        switch: { color: '#cbd5e1', shape: 'square', size: 14 },
        router: { color: '#3b82f6', shape: 'triangle', size: 18 },
        firewall: { color: '#f59e0b', shape: 'hexagon', size: 20 },
        server: { color: '#ec4899', shape: 'database', size: 24 }
    };
    
    STATE.nodes.forEach(node => {
        const style = typeStyles[node.type] || { color: '#888888', shape: 'dot', size: 15 };
        let finalColor = style.color;
        let fontColor = '#ffffff';
        let border = style.color;
        let shadow = true;
        let shape = style.shape;
        
        // Honeypot override
        if (node.is_honeypot) {
            shape = 'database';
            finalColor = '#ffcc00';
            border = '#ff9900';
        }
        
        // Threat alerts and quarantines colors
        if (node.quarantined) {
            finalColor = '#334155';
            border = '#1e293b';
            fontColor = '#64748b';
        } else if (node.threat_status === 1) {
            finalColor = '#ff0055';
            border = '#ffffff';
        } else {
            // Apply a warning color if GNN predicts high threat probability (> 0.5)
            const pred = STATE.gnnPredictions.nodes[node.id];
            if (pred && pred.compromise_probability > 0.5 && !node.is_honeypot) {
                border = '#ff8800'; // Amber ring for GNN warning
            }
        }
        
        // Generate tooltip label
        const prob = STATE.gnnPredictions.nodes[node.id] ? 
            (STATE.gnnPredictions.nodes[node.id].compromise_probability * 100).toFixed(1) + "%" : "0.0%";
            
        const title = `
            <strong>${node.id.toUpperCase()} (${node.type.toUpperCase()})</strong><br/>
            Vulnerability: ${node.vulnerability}<br/>
            CPU: ${(node.cpu * 100).toFixed(0)}%<br/>
            Traffic: ${node.traffic_load.toFixed(1)} p/s<br/>
            Threat Level: ${node.threat_status === 1 ? "COMPROMISED" : "CLEAN"}<br/>
            GNN Compromise Probability: <strong>${prob}</strong>
        `;
        
        nodes.push({
            id: node.id,
            label: node.is_honeypot ? '🍯 Honeypot' : node.id.split('_')[1] || node.id,
            title: title,
            shape: shape,
            size: style.size,
            color: {
                background: finalColor,
                border: border,
                highlight: { background: '#00f0ff', border: '#ffffff' }
            },
            font: { color: fontColor, face: 'Outfit', size: 12 },
            borderWidth: node.threat_status === 1 ? 3 : 2,
            shadow: shadow
        });
    });
    
    // Setup edges
    const seenEdges = new Set();
    
    STATE.edges.forEach(edge => {
        // Build bidirectional keys to avoid rendering overlapping arrows
        const key1 = `${edge.source}--${edge.target}`;
        const key2 = `${edge.target}--${edge.source}`;
        
        if (seenEdges.has(key2)) return; // Already rendered reverse
        seenEdges.add(key1);
        
        let edgeColor = edge.active ? '#475569' : '#1e293b';
        let width = 2;
        let dashes = !edge.active;
        
        // Visualize network traffic load
        if (edge.active && edge.load > 0) {
            width = 2 + Math.min(6, edge.load * 1.5);
            edgeColor = '#00f0ff'; // Neon blue for routing traffic
        }
        
        // Highlight edges recommended for quarantine by GNN (prob > 0.5)
        const pred1 = STATE.gnnPredictions.edges[key1];
        const pred2 = STATE.gnnPredictions.edges[key2];
        const maxProb = Math.max(
            pred1 ? pred1.quarantine_probability : 0,
            pred2 ? pred2.quarantine_probability : 0
        );
        
        let shadow = false;
        if (edge.active && maxProb > 0.5) {
            edgeColor = '#ff8800'; // Amber warning color
            width = 3.5;
            dashes = true; // Suggest cutting
            shadow = { enabled: true, color: '#ff8800', size: 10 };
        }
        
        edges.push({
            id: key1,
            from: edge.source,
            to: edge.target,
            width: width,
            color: edgeColor,
            dashes: dashes,
            shadow: shadow,
            arrows: { to: { enabled: edge.active, scaleFactor: 0.5 } }
        });
    });
    
    // Guard: only render if vis.js loaded successfully
    if (!visNodesDataset || !visEdgesDataset) return;

    if (reconstruct || !networkVisualizer) {
        visNodesDataset.clear();
        visNodesDataset.add(nodes);
        
        visEdgesDataset.clear();
        visEdgesDataset.add(edges);
        
        const container = document.getElementById("network-topology-canvas");
        const visData = { nodes: visNodesDataset, edges: visEdgesDataset };
        
        const options = {
            nodes: { shadow: true },
            edges: { smooth: { type: 'continuous', roundness: 0.5 } },
            physics: {
                stabilization: true,
                barnesHut: {
                    gravitationalConstant: -1800,
                    centralGravity: 0.25,
                    springLength: 100,
                    springConstant: 0.04
                }
            },
            interaction: { hover: true, tooltipDelay: 100 }
        };
        
        networkVisualizer = new vis.Network(container, visData, options);
        
        // Node selection event
        networkVisualizer.on("click", (params) => {
            if (params.nodes.length > 0) {
                STATE.selectedNodeId = params.nodes[0];
                showNodeDetails(STATE.selectedNodeId);
            } else {
                STATE.selectedNodeId = null;
                hideNodeDetails();
            }
        });
    } else {
        // Perform smooth updates of node styles and edges without resetting coordinate layout
        nodes.forEach(n => {
            if (visNodesDataset.get(n.id)) {
                visNodesDataset.update(n);
            }
        });
        edges.forEach(e => {
            if (visEdgesDataset.get(e.id)) {
                visEdgesDataset.update(e);
            }
        });
    }
}

// 4. Update Detailed Telemetry Auditor
function showNodeDetails(nodeId) {
    const node = STATE.nodes.find(n => n.id === nodeId);
    if (!node) return;
    
    const detailPanel = document.getElementById("detail-panel");
    const placeholder = detailPanel.querySelector(".detail-placeholder");
    const content = document.getElementById("detail-content");
    
    placeholder.classList.add("hidden");
    content.classList.remove("hidden");
    
    // Fill values
    document.getElementById("detail-node-type").innerText = node.type.toUpperCase();
    document.getElementById("detail-node-id").innerText = node.id.toUpperCase();
    
    // Threat badge
    const badge = document.getElementById("detail-threat-status");
    if (node.threat_status === 1) {
        badge.innerHTML = `<span class="badge danger">COMPROMISED</span>`;
    } else {
        badge.innerHTML = `<span class="badge safe">CLEAN</span>`;
    }
    
    // GNN probability
    const pred = STATE.gnnPredictions.nodes[node.id];
    const probVal = pred ? (pred.compromise_probability * 100).toFixed(2) + "%" : "0.00%";
    const probAlert = pred ? pred.threat_alert_level : "SAFE";
    
    let probClass = "safe";
    if (probAlert === "CRITICAL") probClass = "danger";
    else if (probAlert === "WARNING") probClass = "warn";
    
    document.getElementById("detail-gnn-prob").innerHTML = `<span class="badge ${probClass}">${probVal} [${probAlert}]</span>`;
    
    // Other features
    document.getElementById("detail-vulnerability").innerText = node.vulnerability.toFixed(2);
    document.getElementById("detail-cpu").innerText = (node.cpu * 100).toFixed(1) + "%";
    document.getElementById("detail-traffic").innerText = node.traffic_load.toFixed(1) + " packets/sec";
    
    // Quarantine button state
    const quarantineText = document.getElementById("detail-quarantined");
    const qButton = document.getElementById("btn-node-quarantine");
    
    if (node.quarantined) {
        quarantineText.innerHTML = `<span class="badge danger">QUARANTINED</span>`;
        qButton.innerText = "🛡️ RESTORE NODE CONNECTION";
        qButton.className = "btn primary-btn block-btn";
    } else {
        quarantineText.innerHTML = `<span class="badge safe">NORMAL OPERATIONS</span>`;
        qButton.innerText = "🛡️ QUARANTINE NODE";
        qButton.className = "btn danger-btn block-btn";
    }
}

function hideNodeDetails() {
    const detailPanel = document.getElementById("detail-panel");
    const placeholder = detailPanel.querySelector(".detail-placeholder");
    const content = document.getElementById("detail-content");
    
    placeholder.classList.remove("hidden");
    content.classList.add("hidden");
}

// 5. Simulation Event Audits & scrolling logs
let previousThreats = {};
function auditInfectionsAndLogs(data) {
    data.nodes.forEach(node => {
        const prev = previousThreats[node.id];
        if (prev !== undefined && prev === 0 && node.threat_status === 1) {
            logTerminal(`[INCIDENT] Node ${node.id.toUpperCase()} (${node.type.toUpperCase()}) infected by lateral spread!`, "attack");
        }
        previousThreats[node.id] = node.threat_status;
    });
}

function logTerminal(text, type = "system") {
    const terminal = document.getElementById("terminal-log");
    const line = document.createElement("div");
    line.className = `log-line ${type}`;
    
    const time = new Date().toLocaleTimeString();
    line.innerText = `[${time}] ${text}`;
    
    terminal.appendChild(line);
    // Scroll to bottom
    terminal.scrollTop = terminal.scrollHeight;
}

// 6. Update Rolling Telemetry History Charts
function updateHistory(data) {
    const maxDataPoints = 20;
    
    STATE.history.steps.push(data.time_step);
    STATE.history.infected.push(data.infected_count);
    STATE.history.routingSuccess.push(Math.round(data.packet_delivery_rate * 100));
    
    if (STATE.history.steps.length > maxDataPoints) {
        STATE.history.steps.shift();
        STATE.history.infected.shift();
        STATE.history.routingSuccess.shift();
    }
    
    // Update chart
    metricsChart.data.labels = STATE.history.steps;
    metricsChart.data.datasets[0].data = STATE.history.infected;
    metricsChart.data.datasets[1].data = STATE.history.routingSuccess;
    
    // Scale max range dynamically based on total nodes count
    metricsChart.options.scales.y.max = data.total_nodes;
    
    metricsChart.update();
}

// 7. Backend Action Triggers
async function triggerStep() {
    try {
        let endpoint = `${API_BASE}/network/step`;
        
        // If GNN auto-isolation is checked, we bypass normal step and let GNN contain
        if (STATE.autoGnnIsolation) {
            endpoint = `${API_BASE}/network/contain?mode=${STATE.containmentMode}`;
        }
        
        const response = await fetch(endpoint, { method: "POST" });
        const result = await response.json();
        
        if (STATE.autoGnnIsolation && result.links_quarantined > 0) {
            logTerminal(`[GNN ACTION] ${result.message}`, "model");
        } else if (STATE.autoGnnIsolation) {
            logTerminal(`[GNN ANALYZED] No high-risk compromised links detected. Advanced step.`, "model");
        } else {
            logTerminal(`[SIM] Advanced step ${STATE.timeStep + 1}. Traffic simulated.`, "system");
        }
        
        fetchNetworkState();
    } catch (e) {
        console.error("Step failed:", e);
        logTerminal(`[ERROR] Step trigger failed. Check server status.`, "system");
    }
}

function triggerAttack() {
    fetch(`${API_BASE}/network/attack`, { method: "POST" })
        .then(res => res.json())
        .then(data => {
            logTerminal(`[THREAT ALERT] Phishing payload detonated on ${data.compromised_node}!`, "attack");
            fetchNetworkState();
        });
}

function deployHoneypot(targetId) {
    logTerminal(`[ACTIVE DEFENSE] Deploying Honeypot attached to ${targetId}...`, "system");
    fetch(`${API_BASE}/network/action`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ action: "deploy_honeypot", target: targetId })
    })
    .then(res => res.json())
    .then(data => {
        logTerminal(`[ACTIVE DEFENSE] Honeypot online. Ready to trap lateral movement.`, "success");
        fetchNetworkState();
    });
}

function explainGNN(nodeId) {
    logTerminal(`[XAI EXPLAINER] Running perturbation analysis on ${nodeId}...`, "model");
    fetch(`${API_BASE}/network/explain`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ node_id: nodeId })
    })
    .then(res => res.json())
    .then(data => {
        if (data.status === "error") {
            logTerminal(`[XAI EXPLAINER] ${data.message}`, "warning");
            return;
        }
        
        if (data.primary_vector) {
            const inf = data.primary_vector;
            logTerminal(`[XAI EXPLAINER] Evidence found! Node ${inf.neighbor.toUpperCase()} is the primary threat vector for ${nodeId.toUpperCase()} (Influence: ${(inf.influence * 100).toFixed(1)}%).`, "attack");
            
            // Visually highlight the edge
            let edgeId1 = `${inf.neighbor}--${nodeId}`;
            let edgeId2 = `${nodeId}--${inf.neighbor}`;
            
            let edgeToUpdate = visEdgesDataset.get(edgeId1) || visEdgesDataset.get(edgeId2);
            if (edgeToUpdate) {
                visEdgesDataset.update({
                    id: edgeToUpdate.id,
                    color: { color: '#ff0055', highlight: '#ff0055' },
                    width: 4,
                    dashes: [5, 5],
                    shadow: { enabled: true, color: '#ff0055', size: 15 }
                });
            }
        } else {
            logTerminal(`[XAI EXPLAINER] No strong external influence found for ${nodeId.toUpperCase()}. Threat score is likely intrinsic.`, "model");
        }
    });
}

async function triggerReset() {
    try {
        const response = await fetch(`${API_BASE}/network/reset`, { method: "POST" });
        const result = await response.json();
        
        STATE.history.steps = [];
        STATE.history.infected = [];
        STATE.history.routingSuccess = [];
        previousThreats = {};
        STATE.selectedNodeId = null;
        
        hideNodeDetails();
        logTerminal(`[SYSTEM] Network reset back to baseline normal operations.`, "success");
        fetchNetworkState(true); // Complete rebuild
    } catch (e) {
        logTerminal(`[ERROR] Reset failed.`, "system");
    }
}

function toggleNodeQuarantine(nodeId) {
    const node = STATE.nodes.find(n => n.id === nodeId);
    if (!node) return;
    
    const action = node.quarantined ? "restore" : "quarantine";
    fetch(`${API_BASE}/network/action`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ target: nodeId, action: action })
    })
    .then(res => {
        if (res.ok) {
            const text = action === "quarantine" ? 
                `[ISOLATION] Manually quarantined Node ${nodeId.toUpperCase()}.` :
                `[RESTORED] Restored network trunk connection for Node ${nodeId.toUpperCase()}.`;
            logTerminal(text, action === "quarantine" ? "warning" : "success");
            fetchNetworkState();
        }
    })
    .catch(e => {
        logTerminal(`[ERROR] Action trigger failed.`, "system");
    });
}

async function triggerOnlineTraining() {
    const statusDiv = document.getElementById("online-train-status");
    statusDiv.innerText = "Adapting GNN weights to active state logs...";
    statusDiv.className = "online-status-text warning-text";
    
    try {
        const response = await fetch(`${API_BASE}/model/train`, { method: "POST" });
        if (!response.ok) {
            const errData = await response.json();
            throw new Error(errData.detail || "Adaptation error");
        }
        
        const result = await response.json();
        statusDiv.innerText = `Calibrated GNN in ${result.epochs_trained} quick epochs! Final Loss: ${result.final_loss.toFixed(4)}`;
        statusDiv.className = "online-status-text success-text";
        logTerminal(`[MODEL COGNITIVE] GNN model fine-tuned. Saved adapted weights. Loss decreased to ${result.final_loss.toFixed(4)}.`, "model");
        
        // Reload metrics plots
        document.getElementById("model-training-image").src = "training_metrics.png?t=" + new Date().getTime();
        
        fetchNetworkState();
    } catch (e) {
        statusDiv.innerText = `Calibration failed: ${e.message}`;
        statusDiv.className = "online-status-text danger-text";
        logTerminal(`[MODEL ERROR] Online calibration failed: ${e.message}`, "system");
    }
}

// 8. Setup HTML Event Listeners
function initEventListeners() {
    document.getElementById("btn-step").addEventListener("click", () => {
        triggerStep();
    });
    
    document.getElementById("btn-play").addEventListener("click", () => {
        const playBtn = document.getElementById("btn-play");
        STATE.isPlaying = !STATE.isPlaying;
        
        if (STATE.isPlaying) {
            playBtn.innerHTML = `<span class="btn-icon">⏸</span> PAUSE`;
            playBtn.className = "btn primary-btn active";
            logTerminal(`[SYSTEM] Enabled automatic simulator steps.`, "system");
        } else {
            playBtn.innerHTML = `<span class="btn-icon">🔄</span> AUTO-RUN`;
            playBtn.className = "btn";
            logTerminal(`[SYSTEM] Suspended automatic simulator steps.`, "system");
        }
    });
    
    document.getElementById("btn-reset").addEventListener("click", () => {
        // Pause auto runs
        if (STATE.isPlaying) {
            document.getElementById("btn-play").click();
        }
        triggerReset();
    });
    
    document.getElementById("btn-attack").addEventListener("click", () => {
        triggerAttack();
    });
    
    document.getElementById("btn-contain").addEventListener("click", () => {
        // Manual containment trigger
        STATE.autoGnnIsolation = false; // Bypass toggle
        document.getElementById("toggle-auto-gnn").checked = false;
        
        logTerminal(`[INFERENCE] Requesting containment analysis (${STATE.containmentMode.toUpperCase()})...`, "model");
        
        // Post containment actions
        fetch(`${API_BASE}/network/contain?mode=${STATE.containmentMode}`, { method: "POST" })
            .then(res => res.json())
            .then(result => {
                logTerminal(`[INFERENCE] ${result.message}`, "model");
                if (result.rl_reward !== undefined) {
                    document.getElementById("rl-reward-val").innerText = result.rl_reward.toFixed(2);
                }
                fetchNetworkState();
            });
    });
    
    document.getElementById("toggle-rl-mode").addEventListener("change", (e) => {
        STATE.containmentMode = e.target.checked ? "rl" : "gnn";
        const label = document.getElementById("policy-mode-label");
        const rewardContainer = document.getElementById("rl-reward-container");
        
        if (STATE.containmentMode === "rl") {
            label.innerText = "RL Agent";
            label.style.color = "#a020f0"; // Purple
            rewardContainer.classList.remove("hidden");
            logTerminal(`[SYSTEM] Switched to Deep RL Containment Strategy. Agent will optimize rewards online.`, "system");
        } else {
            label.innerText = "GNN";
            label.style.color = "var(--primary)";
            rewardContainer.classList.add("hidden");
            logTerminal(`[SYSTEM] Switched to Base GNN Threshold Containment.`, "system");
        }
    });
    
    document.getElementById("toggle-auto-gnn").addEventListener("change", (e) => {
        STATE.autoGnnIsolation = e.target.checked;
        if (STATE.autoGnnIsolation) {
            logTerminal(`[CONTAINMENT] Auto-containment ENABLED using ${STATE.containmentMode.toUpperCase()} policy.`, "model");
        } else {
            logTerminal(`[CONTAINMENT] Auto-containment DISABLED. Simulator routing is unmanaged.`, "system");
        }
    });
    
    document.getElementById("btn-node-quarantine").addEventListener("click", () => {
        if (STATE.selectedNodeId) {
            toggleNodeQuarantine(STATE.selectedNodeId);
        } else {
            logTerminal("[UI WARNING] Please select a node from the graph first to isolate it.", "warning");
        }
    });

    document.getElementById("btn-explain-gnn").addEventListener("click", () => {
        if (STATE.selectedNodeId) {
            explainGNN(STATE.selectedNodeId);
        } else {
            logTerminal("[UI WARNING] Please select an infected node first to explain its threat score.", "warning");
        }
    });

    document.getElementById("btn-deploy-honeypot").addEventListener("click", () => {
        if (STATE.selectedNodeId) {
            deployHoneypot(STATE.selectedNodeId);
        } else {
            logTerminal("[UI WARNING] Please select a router or switch first to attach the honeypot.", "warning");
        }
    });
    
    document.getElementById("btn-online-train").addEventListener("click", () => {
        triggerOnlineTraining();
    });

    // Legend filter buttons — highlight nodes by type
    const legendBtns = document.querySelectorAll(".legend-btn[data-type]");
    legendBtns.forEach(btn => {
        btn.addEventListener("click", () => {
            const type = btn.dataset.type;
            const isAlreadyActive = btn.classList.contains("active");

            // Deactivate all filter buttons
            legendBtns.forEach(b => b.classList.remove("active"));

            if (isAlreadyActive) {
                // Toggle off — restore full graph
                filterByNodeType(null);
                logTerminal(`[FILTER] Cleared node filter. Showing all 29 nodes.`, "system");
            } else {
                btn.classList.add("active");
                filterByNodeType(type);
                const count = STATE.nodes.filter(n => n.type === type).length;
                logTerminal(`[FILTER] Highlighting ${count} ${type.toUpperCase()} node(s). Others dimmed.`, "system");
            }
        });
    });

    // ⊗ ALL — clear filter
    document.getElementById("filter-clear").addEventListener("click", () => {
        legendBtns.forEach(b => b.classList.remove("active"));
        filterByNodeType(null);
        logTerminal(`[FILTER] Cleared. All nodes restored.`, "system");
    });
}

// 9. Filter / Highlight nodes by type in Vis.js graph
function filterByNodeType(type) {
    if (!visNodesDataset) return;

    const updates = STATE.nodes.map(node => {
        if (type === null || node.type === type) {
            // Restore full styling — use same color map as renderNetworkGraph
            const typeStyles = {
                client:   { color: '#00ffcc', shape: 'dot',      size: 16 },
                switch:   { color: '#cbd5e1', shape: 'square',   size: 14 },
                router:   { color: '#3b82f6', shape: 'triangle', size: 18 },
                firewall: { color: '#f59e0b', shape: 'hexagon',  size: 20 },
                server:   { color: '#ec4899', shape: 'database', size: 24 }
            };
            const style = typeStyles[node.type] || { color: '#888', size: 14 };
            
            let bg = style.color;
            if (node.is_honeypot) bg = '#ffcc00';
            if (node.threat_status === 1) bg = '#ff0055';
            if (node.quarantined) bg = '#334155';
            
            return {
                id: node.id,
                color: {
                    background: bg,
                    border: bg,
                    highlight: { background: '#00f0ff', border: '#ffffff' }
                },
                opacity: 1.0,
                size: style.size,
                font: { color: '#ffffff' }
            };
        } else {
            // Dim non-matching nodes
            return {
                id: node.id,
                color: {
                    background: '#1a2035',
                    border: '#2a3350',
                    highlight: { background: '#2a3350', border: '#2a3350' }
                },
                opacity: 0.25,
                font: { color: '#334155' }
            };
        }
    });

    updates.forEach(u => {
        if (visNodesDataset.get(u.id)) visNodesDataset.update(u);
    });
}

// 10. Update node type count badges in legend buttons
function updateNodeTypeCounts() {
    const types = ['client', 'switch', 'router', 'firewall', 'server'];
    types.forEach(type => {
        const count = STATE.nodes.filter(n => n.type === type).length;
        const el = document.getElementById(`count-${type}`);
        if (el) el.innerText = count;
    });
}

