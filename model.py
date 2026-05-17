import torch
import torch.nn as nn
import torch.nn.functional as F

class HeteroNodeProjection(nn.Module):
    """
    Projects varying input features of different node types into a unified latent space.
    """
    def __init__(self, in_features_dict, embed_dim):
        super().__init__()
        self.projections = nn.ModuleDict({
            ntype: nn.Linear(in_dim, embed_dim)
            for ntype, in_dim in in_features_dict.items()
        })

    def forward(self, x_dict):
        out = {}
        for ntype, x in x_dict.items():
            if ntype in self.projections:
                out[ntype] = F.elu(self.projections[ntype](x))
            else:
                out[ntype] = x
        return out


class HeteroGNNConv(nn.Module):
    """
    A single Heterogeneous Graph Convolution Layer.
    Performs message-passing over multiple relations and aggregates incoming messages for each node type.
    """
    def __init__(self, embed_dim, relations):
        super().__init__()
        self.embed_dim = embed_dim
        self.relations = relations  # List of tuples: (src_type, relation_name, dst_type)
        
        # Relation-specific projections: W_r for each relation
        self.rel_projs = nn.ModuleDict()
        for rel in self.relations:
            rel_str = "__".join(rel)
            self.rel_projs[rel_str] = nn.Linear(embed_dim, embed_dim)
            
        # Destination node type aggregation: linear transform after collecting all messages
        dst_types = set(rel[2] for rel in self.relations)
        self.dst_updates = nn.ModuleDict({
            dtype: nn.Sequential(
                nn.Linear(embed_dim, embed_dim),
                nn.LayerNorm(embed_dim),
                nn.ELU()
            ) for dtype in dst_types
        })

    def forward(self, x_dict, edge_index_dict):
        """
        x_dict: {node_type: Tensor of shape (num_nodes, embed_dim)}
        edge_index_dict: {(src_type, relation, dst_type): Tensor of shape (2, num_edges)}
        """
        # Dictionary to store accumulated messages for each destination node type
        messages_dict = {ntype: torch.zeros_like(x) for ntype, x in x_dict.items()}
        counts_dict = {ntype: torch.zeros(x.size(0), 1, device=x.device) for ntype, x in x_dict.items()}

        # 1. Message generation and scatter-aggregation per relation
        for rel in self.relations:
            rel_str = "__".join(rel)
            src_type, _, dst_type = rel
            
            if rel not in edge_index_dict or edge_index_dict[rel].shape[1] == 0:
                continue
                
            edge_index = edge_index_dict[rel]
            src_indices = edge_index[0]
            dst_indices = edge_index[1]
            
            # Project source features specifically for this relation
            proj_src = self.rel_projs[rel_str](x_dict[src_type])
            
            # Gather features of source nodes linked by edges
            # Shape: (num_edges, embed_dim)
            gathered_feats = proj_src[src_indices]
            
            # Aggregate to destination nodes (using pure PyTorch index_add_)
            messages_dict[dst_type].index_add_(0, dst_indices, gathered_feats)
            
            # Track degree for normalization
            ones = torch.ones(len(dst_indices), 1, device=x_dict[dst_type].device)
            counts_dict[dst_type].index_add_(0, dst_indices, ones)
            
        # 2. Normalize and apply destination node type updates
        out_dict = {}
        for ntype, x in x_dict.items():
            messages = messages_dict[ntype]
            counts = torch.clamp(counts_dict[ntype], min=1.0)
            normalized_msg = messages / counts
            
            if ntype in self.dst_updates:
                # Update embedding using aggregated messages and a residual connection
                updated = self.dst_updates[ntype](normalized_msg)
                out_dict[ntype] = F.elu(updated + x)  # Residual connection + activation
            else:
                out_dict[ntype] = x
                
        return out_dict


class HeteroGNN(nn.Module):
    """
    Full Heterogeneous GNN model stacking projection, multiple conv layers, and task decoders.
    """
    def __init__(self, in_features_dict, embed_dim=32, num_layers=2):
        super().__init__()
        self.relations = [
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
        
        # 1. Feature projection to unified dimension
        self.projection = HeteroNodeProjection(in_features_dict, embed_dim)
        
        # 2. Stacking Convolution Layers
        self.convs = nn.ModuleList([
            HeteroGNNConv(embed_dim, self.relations)
            for _ in range(num_layers)
        ])
        
        # 3. Task Decoders
        # Decoder A: Node Intrusion/Compromise Predictor (Node classification)
        self.node_decoders = nn.ModuleDict({
            ntype: nn.Sequential(
                nn.Linear(embed_dim, 16),
                nn.ELU(),
                nn.Linear(16, 1)
            ) for ntype in in_features_dict.keys()
        })
        
        # Decoder B: Edge Latency Regressor (Edge regression)
        # Reconstructs latency for a given link from src & dst node embeddings
        self.latency_decoders = nn.ModuleDict()
        # Decoder C: Link Containment Recommender (Edge classification)
        # Predicts if an edge should be quarantined
        self.containment_decoders = nn.ModuleDict()
        
        for rel in self.relations:
            rel_str = "__".join(rel)
            # Edge decoders take concatenated src & dst embeddings (embed_dim * 2 -> output)
            self.latency_decoders[rel_str] = nn.Sequential(
                nn.Linear(embed_dim * 2, 16),
                nn.ELU(),
                nn.Linear(16, 1)
            )
            self.containment_decoders[rel_str] = nn.Sequential(
                nn.Linear(embed_dim * 2, 16),
                nn.ELU(),
                nn.Linear(16, 1)
            )

    def forward(self, x_dict, edge_index_dict):
        """
        Returns predictions:
          node_compromise_logits: {node_type: Tensor (num_nodes, 1)}
          edge_latency_predictions: {rel: Tensor (num_edges, 1)}
          edge_quarantine_logits: {rel: Tensor (num_edges, 1)}
        """
        # 1. Project input features
        h_dict = self.projection(x_dict)
        
        # 2. Convolve message passings
        for conv in self.convs:
            h_dict = conv(h_dict, edge_index_dict)
            
        # 3. Decode outputs
        node_compromise_logits = {}
        for ntype, h in h_dict.items():
            node_compromise_logits[ntype] = self.node_decoders[ntype](h)
            
        edge_latency_predictions = {}
        edge_quarantine_logits = {}
        
        for rel in self.relations:
            rel_str = "__".join(rel)
            if rel not in edge_index_dict or edge_index_dict[rel].shape[1] == 0:
                continue
                
            edge_index = edge_index_dict[rel]
            src_type, _, dst_type = rel
            
            src_indices = edge_index[0]
            dst_indices = edge_index[1]
            
            # Map edge nodes to their current representations
            src_h = h_dict[src_type][src_indices]
            dst_h = h_dict[dst_type][dst_indices]
            
            # Concatenate features
            edge_h = torch.cat([src_h, dst_h], dim=-1)
            
            # Run decoders
            edge_latency_predictions[rel] = self.latency_decoders[rel_str](edge_h)
            edge_quarantine_logits[rel] = self.containment_decoders[rel_str](edge_h)
            
        return node_compromise_logits, edge_latency_predictions, edge_quarantine_logits
