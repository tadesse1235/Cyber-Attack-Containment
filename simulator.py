import random
import networkx as nx
import numpy as np

class NetworkSimulator:
    def __init__(self, num_clients=15, num_switches=5, num_routers=4, num_servers=3, num_firewalls=2, seed=42):
        random.seed(seed)
        np.random.seed(seed)
        
        self.num_clients = num_clients
        self.num_switches = num_switches
        self.num_routers = num_routers
        self.num_servers = num_servers
        self.num_firewalls = num_firewalls
        
        self.reset()

    def reset(self):
        self.time_step = 0
        self.nodes = {}
        self.edges = {}  # Format: (u, v) -> dict of properties
        self.nx_graph = nx.DiGraph()
        
        # Initialize node IDs
        self.clients = [f"client_{i}" for i in range(self.num_clients)]
        self.switches = [f"switch_{i}" for i in range(self.num_switches)]
        self.routers = [f"router_{i}" for i in range(self.num_routers)]
        self.servers = [f"server_{i}" for i in range(self.num_servers)]
        self.firewalls = [f"firewall_{i}" for i in range(self.num_firewalls)]
        self.honeypots = []

        
        # Create all nodes with attributes
        # Features: [vulnerability, threat_status, cpu, traffic_load, is_critical]
        for node_id in self.clients:
            self.nodes[node_id] = {
                "id": node_id,
                "type": "client",
                "vulnerability": round(random.uniform(0.5, 0.9), 2),
                "threat_status": 0,  # 0: Clean, 1: Compromised
                "cpu": 0.1,
                "traffic_load": 0.0,
                "is_critical": 0.0,
                "quarantined": False
            }
            
        for node_id in self.switches:
            self.nodes[node_id] = {
                "id": node_id,
                "type": "switch",
                "vulnerability": round(random.uniform(0.3, 0.6), 2),
                "threat_status": 0,
                "cpu": 0.1,
                "traffic_load": 0.0,
                "is_critical": 0.0,
                "quarantined": False
            }
            
        for node_id in self.routers:
            self.nodes[node_id] = {
                "id": node_id,
                "type": "router",
                "vulnerability": round(random.uniform(0.1, 0.4), 2),
                "threat_status": 0,
                "cpu": 0.1,
                "traffic_load": 0.0,
                "is_critical": 0.0,
                "quarantined": False
            }
            
        for node_id in self.servers:
            self.nodes[node_id] = {
                "id": node_id,
                "type": "server",
                "vulnerability": round(random.uniform(0.2, 0.5), 2),
                "threat_status": 0,
                "cpu": 0.1,
                "traffic_load": 0.0,
                "is_critical": 1.0,
                "quarantined": False
            }
            
        for node_id in self.firewalls:
            self.nodes[node_id] = {
                "id": node_id,
                "type": "firewall",
                "vulnerability": round(random.uniform(0.05, 0.2), 2),
                "threat_status": 0,
                "cpu": 0.1,
                "traffic_load": 0.0,
                "is_critical": 0.5,
                "quarantined": False
            }

        # Setup Topology
        # 1. Clients connect to Switches (many-to-one or many-to-some)
        for i, client in enumerate(self.clients):
            sw = self.switches[i % self.num_switches]
            self._add_edge(client, sw, base_latency=1.0, capacity=1.0)
            
        # 2. Switches connect to Firewalls or Routers
        for i, sw in enumerate(self.switches):
            # Connect switches to routers or firewalls
            if i % 2 == 0:
                fw = self.firewalls[i % self.num_firewalls]
                self._add_edge(sw, fw, base_latency=2.0, capacity=5.0)
                # Firewall connects to router
                router = self.routers[i % self.num_routers]
                self._add_edge(fw, router, base_latency=2.0, capacity=5.0)
            else:
                router = self.routers[i % self.num_routers]
                self._add_edge(sw, router, base_latency=2.0, capacity=5.0)
                
        # 3. Router backbone (fully connected or mesh)
        for i in range(self.num_routers):
            for j in range(i + 1, self.num_routers):
                if random.random() > 0.3:
                    self._add_edge(self.routers[i], self.routers[j], base_latency=5.0, capacity=10.0)
                    self._add_edge(self.routers[j], self.routers[i], base_latency=5.0, capacity=10.0)
                    
        # 4. Routers connect to Servers
        for i, server in enumerate(self.servers):
            # Servers connect to a couple of routers for redundancy
            router1 = self.routers[i % self.num_routers]
            router2 = self.routers[(i + 1) % self.num_routers]
            self._add_edge(router1, server, base_latency=2.0, capacity=10.0)
            self._add_edge(router2, server, base_latency=2.0, capacity=10.0)
            
        self._sync_nx_graph()
        self.attack_active = False
        self.infected_history = []
        self.routed_history = []
        self.latency_history = []
        
    def _add_edge(self, u, v, base_latency=1.0, capacity=1.0):
        # Bi-directional in IT networks, represented as two directed edges
        props1 = {"base_latency": base_latency, "latency": base_latency, "capacity": capacity, "active": True, "load": 0.0}
        props2 = {"base_latency": base_latency, "latency": base_latency, "capacity": capacity, "active": True, "load": 0.0}
        self.edges[(u, v)] = props1
        self.edges[(v, u)] = props2

    def _sync_nx_graph(self):
        self.nx_graph.clear()
        for node_id, attr in self.nodes.items():
            if not attr["quarantined"]:
                self.nx_graph.add_node(node_id, **attr)
                
        for (u, v), props in self.edges.items():
            if props["active"] and not self.nodes[u]["quarantined"] and not self.nodes[v]["quarantined"]:
                # Weight of edge for routing is dynamic latency
                self.nx_graph.add_edge(u, v, weight=props["latency"], **props)

    def trigger_attack(self, target_client=None):
        if target_client is None:
            # Infect a random client
            target_client = random.choice(self.clients)
        
        self.nodes[target_client]["threat_status"] = 1
        self.attack_active = True
        return target_client

    def deploy_honeypot(self, target_node_id):
        """
        Deploys a decoy server (Honeypot) connected to the target node.
        Honeypots have 1.0 vulnerability to attract malware but don't propagate it further.
        """
        hp_id = f"honeypot_{len(self.honeypots)}"
        self.honeypots.append(hp_id)
        
        # Add the node
        self.nodes[hp_id] = {
            "id": hp_id,
            "type": "server",  # Masquerade as a server to the GNN
            "vulnerability": 1.0,  # Highly vulnerable to attract attack
            "threat_status": 0,
            "cpu": 0.05,
            "traffic_load": 0.0,
            "is_critical": 0.0,  # Not actually critical
            "quarantined": False,
            "is_honeypot": True
        }
        
        # Add edge to the target
        self._add_edge(target_node_id, hp_id, base_latency=1.0, capacity=10.0)
        self._sync_nx_graph()
        return hp_id

    def step(self, containment_actions=None):
        """
        containment_actions: dict with edge cuts e.g., {(u, v): False} or node quarantines {node_id: True}
        """
        self.time_step += 1
        
        # Apply containment actions
        if containment_actions:
            for entity, val in containment_actions.items():
                if isinstance(entity, tuple) and len(entity) == 2:
                    u, v = entity
                    if (u, v) in self.edges:
                        self.edges[(u, v)]["active"] = val
                        # Also disable reverse path for bidirectional cuts
                        if (v, u) in self.edges:
                            self.edges[(v, u)]["active"] = val
                elif isinstance(entity, str):
                    if entity in self.nodes:
                        self.nodes[entity]["quarantined"] = val
                        
        self._sync_nx_graph()
        
        # 1. Update Traffic & Latencies
        self._simulate_traffic()
        
        # 2. Attack Propagation (Lateral movement)
        if self.attack_active:
            self._propagate_attack()
            
        self._sync_nx_graph()
        
        # Track statistics
        infected_count = sum(1 for n in self.nodes.values() if n["threat_status"] == 1)
        self.infected_history.append(infected_count)
        
        # Return summary
        return {
            "step": self.time_step,
            "infected_count": infected_count,
            "attack_active": self.attack_active
        }
        
    def _simulate_traffic(self):
        # Reset current traffic loads
        for node in self.nodes.values():
            node["traffic_load"] = 0.0
            node["cpu"] = 0.1
        for edge in self.edges.values():
            edge["load"] = 0.0
            
        successful_routes = 0
        total_attempts = 30
        latencies = []
        
        # Random traffic generation (Clients -> Servers, and Servers -> Clients)
        for _ in range(total_attempts):
            src = random.choice(self.clients)
            dst = random.choice(self.servers)
            
            # 50% chance reverse path
            if random.random() > 0.5:
                src, dst = dst, src
                
            if self.nodes[src]["quarantined"] or self.nodes[dst]["quarantined"]:
                continue
                
            # Dynamic routing using Dijkstra
            try:
                path = nx.shortest_path(self.nx_graph, source=src, target=dst, weight="weight")
                successful_routes += 1
                
                # Dynamic load allocation along the path
                path_latency = 0.0
                for i in range(len(path) - 1):
                    u, v = path[i], path[i+1]
                    self.edges[(u, v)]["load"] += 0.1
                    self.nodes[u]["traffic_load"] += 1.0
                    self.nodes[v]["traffic_load"] += 1.0
                    
                    # Update latency based on edge capacity congestion
                    capacity = self.edges[(u, v)]["capacity"]
                    load = self.edges[(u, v)]["load"]
                    congestion_factor = 1.0 + (load / capacity) ** 2
                    self.edges[(u, v)]["latency"] = self.edges[(u, v)]["base_latency"] * congestion_factor
                    path_latency += self.edges[(u, v)]["latency"]
                    
                latencies.append(path_latency)
            except (nx.NetworkXNoPath, nx.NodeNotFound):
                # Routing failed (containment or attack quarantine severed the link)
                pass
                
        # Update CPU loads based on traffic
        for node_id, node in self.nodes.items():
            if not node["quarantined"]:
                node["cpu"] = min(0.95, 0.1 + (node["traffic_load"] * 0.05))
                
        self.routed_history.append(successful_routes / max(1, total_attempts))
        self.latency_history.append(np.mean(latencies) if latencies else 0.0)

    def _propagate_attack(self):
        # We need a copy of the threat status to calculate propagation updates in parallel
        current_threats = {node_id: attr["threat_status"] for node_id, attr in self.nodes.items()}
        new_infections = []
        
        for (u, v), props in self.edges.items():
            # Infection propagates from u -> v
            # Rules:
            # - Source u must be compromised (threat_status == 1)
            # - Destination v must be clean (threat_status == 0) and not quarantined
            # - The link must be active (not quarantined/cut)
            if current_threats[u] == 1 and current_threats[v] == 0:
                if props["active"] and not self.nodes[u]["quarantined"] and not self.nodes[v]["quarantined"]:
                    # Compute dynamic spreading rate
                    vuln = self.nodes[v]["vulnerability"]
                    
                    # Base propagation probability
                    prob = vuln * 0.4
                    
                    # Honeypot sink: If source is a honeypot, malware is trapped (cannot spread out)
                    if self.nodes[u].get("is_honeypot", False):
                        prob = 0.0
                    
                    # Firewall suppression
                    if self.nodes[u]["type"] == "firewall" or self.nodes[v]["type"] == "firewall":
                        prob *= 0.15  # Firewalls highly suppress lateral propagation
                        
                    if random.random() < prob:
                        new_infections.append(v)
                        
        for infected_node in new_infections:
            self.nodes[infected_node]["threat_status"] = 1

    def get_heterogeneous_data(self):
        """
        Formats the current network state for consumption by our custom Hetero-GNN.
        Returns node features per type, and edge indices per relation type.
        """
        # Node Type Mapping
        node_types = ["client", "switch", "router", "server", "firewall"]
        
        # 1. Collect nodes and build mapping from global ID to type-specific local indices
        type_nodes = {t: [] for t in node_types}
        node_global_to_local = {}
        
        for node_id, attr in self.nodes.items():
            ntype = attr["type"]
            local_idx = len(type_nodes[ntype])
            type_nodes[ntype].append(attr)
            node_global_to_local[node_id] = (ntype, local_idx)
            
        # 2. Extract node features [vulnerability, threat_status, cpu, traffic_load, is_critical]
        # In a real setup, threat_status for training might be partially masked or we might predict future compromise.
        # To make it realistic, GNN takes vulnerability, cpu, traffic_load, is_critical, and some historical threat alerts,
        # and outputs the probability of lateral breach (threat_status) and best link to quarantine.
        node_features = {}
        node_labels = {}
        
        for ntype, attr_list in type_nodes.items():
            feats = []
            labels = []
            for attr in attr_list:
                # Node feature vector (5 dims)
                feats.append([
                    attr["vulnerability"],
                    1.0 if attr["quarantined"] else 0.0,
                    attr["cpu"],
                    attr["traffic_load"] / 20.0,  # Normalize
                    attr["is_critical"]
                ])
                # Training target: True compromised status (for intrusion detection task)
                labels.append(float(attr["threat_status"]))
                
            node_features[ntype] = np.array(feats, dtype=np.float32)
            node_labels[ntype] = np.array(labels, dtype=np.float32)
            
        # 3. Extract edge indices by relation type
        # Relations: (src_type, connects, dst_type)
        relations = [
            ("client", "connects", "switch"),
            ("switch", "connects", "client"),
            ("switch", "connects", "router"),
            ("router", "connects", "switch"),
            ("router", "connects", "router"),
            ("router", "connects", "server"),
            ("server", "connects", "router"),
            ("router", "connects", "firewall"),
            ("firewall", "connects", "router"),
            ("switch", "connects", "firewall"),
            ("firewall", "connects", "switch")
        ]
        
        edge_indices = {rel: ([], []) for rel in relations}
        edge_active = {rel: [] for rel in relations}
        edge_latency = {rel: [] for rel in relations}
        edge_targets = {rel: [] for rel in relations}  # Quarantine labels
        
        for (u, v), props in self.edges.items():
            src_type, src_idx = node_global_to_local[u]
            dst_type, dst_idx = node_global_to_local[v]
            
            # Find matching relation
            rel = (src_type, "connects", dst_type)
            if rel in edge_indices:
                edge_indices[rel][0].append(src_idx)
                edge_indices[rel][1].append(dst_idx)
                edge_active[rel].append(1.0 if props["active"] else 0.0)
                edge_latency[rel].append(props["latency"])
                
                # Label for quarantine recommendation:
                # If source is compromised and destination is critical or compromised, recommend cutting this link.
                should_quarantine = 0.0
                if self.nodes[u]["threat_status"] == 1 and (self.nodes[v]["threat_status"] == 1 or self.nodes[v]["is_critical"] > 0.0):
                    should_quarantine = 1.0
                edge_targets[rel].append(should_quarantine)
                
        # Convert edge indices to numpy arrays
        for rel in relations:
            edge_indices[rel] = np.array(edge_indices[rel], dtype=np.int64)
            edge_active[rel] = np.array(edge_active[rel], dtype=np.float32)
            edge_latency[rel] = np.array(edge_latency[rel], dtype=np.float32)
            edge_targets[rel] = np.array(edge_targets[rel], dtype=np.float32)
            
        return {
            "node_features": node_features,
            "node_labels": node_labels,
            "edge_indices": edge_indices,
            "edge_active": edge_active,
            "edge_latency": edge_latency,
            "edge_targets": edge_targets,
            "global_to_local": node_global_to_local
        }
