import os
import random
import torch
import torch.nn as nn
import numpy as np
from sklearn.metrics import roc_auc_score, f1_score, mean_absolute_error
import matplotlib.pyplot as plt

from simulator import NetworkSimulator
from model import HeteroGNN

# Set random seeds for reproducibility
random.seed(42)
np.random.seed(42)
torch.manual_seed(42)

def generate_dataset(num_simulations=5, steps_per_sim=40):
    """
    Synthesizes a dataset of heterogeneous graph snapshots by running the network simulator.
    """
    print(f"Generating training data: running {num_simulations} simulations of {steps_per_sim} steps...")
    dataset = []
    
    for sim_idx in range(num_simulations):
        # Create simulator with different seeds
        sim = NetworkSimulator(seed=100 + sim_idx)
        
        # Trigger attack at step 5
        for t in range(steps_per_sim):
            if t == 5:
                sim.trigger_attack()
            
            # Step the simulation (stochastic propagation & traffic)
            sim.step()
            
            # Extract GNN-compatible data
            data = sim.get_heterogeneous_data()
            dataset.append(data)
            
    print(f"Dataset generated. Total graph snapshots: {len(dataset)}")
    return dataset


def convert_to_tensors(data_dict, device="cpu"):
    """
    Converts numpy arrays in the data dictionary to PyTorch tensors and moves to device.
    """
    node_features = {ntype: torch.tensor(feats, dtype=torch.float32, device=device) 
                     for ntype, feats in data_dict["node_features"].items()}
    node_labels = {ntype: torch.tensor(labels, dtype=torch.float32, device=device).unsqueeze(-1) 
                   for ntype, labels in data_dict["node_labels"].items()}
    
    edge_indices = {rel: torch.tensor(indices, dtype=torch.long, device=device) 
                    for rel, indices in data_dict["edge_indices"].items()}
    edge_targets = {rel: torch.tensor(targets, dtype=torch.float32, device=device).unsqueeze(-1) 
                    for rel, targets in data_dict["edge_targets"].items()}
    edge_latency = {rel: torch.tensor(latency, dtype=torch.float32, device=device).unsqueeze(-1) 
                    for rel, latency in data_dict["edge_latency"].items()}
    
    return {
        "x_dict": node_features,
        "y_dict": node_labels,
        "edge_index_dict": edge_indices,
        "edge_targets": edge_targets,
        "edge_latency": edge_latency
    }


def train_model(dataset, epochs=40, lr=0.005, device="cpu"):
    # 1. Initialize custom HeteroGNN
    # Node features all have 5 features
    in_features = {
        "client": 5,
        "switch": 5,
        "router": 5,
        "server": 5,
        "firewall": 5
    }
    
    model = HeteroGNN(in_features, embed_dim=32, num_layers=2).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    
    bce_loss = nn.BCEWithLogitsLoss()
    mse_loss = nn.MSELoss()
    
    # Train/Val Split (80/20)
    split_idx = int(len(dataset) * 0.8)
    train_data = dataset[:split_idx]
    val_data = dataset[split_idx:]
    
    train_losses = []
    val_losses = []
    val_roc_aucs = []
    
    print("Beginning GNN training loop...")
    for epoch in range(epochs):
        model.train()
        epoch_loss = 0.0
        random.shuffle(train_data)
        
        for data in train_data:
            tensors = convert_to_tensors(data, device)
            
            optimizer.zero_grad()
            
            # Forward pass
            node_logits, edge_latency_pred, edge_quarantine_logits = model(
                tensors["x_dict"], tensors["edge_index_dict"]
            )
            
            # Loss A: Node compromise prediction (Lateral threat detection)
            loss_node = 0.0
            node_count = 0
            for ntype, logits in node_logits.items():
                y = tensors["y_dict"][ntype]
                if len(y) > 0:
                    loss_node += bce_loss(logits, y)
                    node_count += 1
            if node_count > 0:
                loss_node /= node_count
                
            # Loss B: Link containment isolation suggestion
            loss_link = 0.0
            link_count = 0
            for rel, logits in edge_quarantine_logits.items():
                y = tensors["edge_targets"][rel]
                if len(y) > 0:
                    loss_link += bce_loss(logits, y)
                    link_count += 1
            if link_count > 0:
                loss_link /= link_count
                
            # Loss C: Edge dynamic latency regression
            loss_latency = 0.0
            lat_count = 0
            for rel, preds in edge_latency_pred.items():
                y = tensors["edge_latency"][rel]
                if len(y) > 0:
                    loss_latency += mse_loss(preds, y)
                    lat_count += 1
            if lat_count > 0:
                loss_latency /= lat_count
                
            # Multi-task loss combining intrusion, containment, and path latency
            total_loss = loss_node * 1.5 + loss_link * 1.0 + loss_latency * 0.05
            
            total_loss.backward()
            optimizer.step()
            
            epoch_loss += total_loss.item()
            
        epoch_loss /= len(train_data)
        train_losses.append(epoch_loss)
        
        # Validation
        model.eval()
        epoch_val_loss = 0.0
        
        # Collect values for computing ROC-AUC
        all_node_y = []
        all_node_preds = []
        
        with torch.no_grad():
            for data in val_data:
                tensors = convert_to_tensors(data, device)
                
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
                        
                        # Save validation lists for metrics
                        probs = torch.sigmoid(logits).cpu().numpy().flatten()
                        all_node_y.extend(y.cpu().numpy().flatten())
                        all_node_preds.extend(probs)
                        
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
                    
                total_val_loss = loss_node * 1.5 + loss_link * 1.0 + loss_latency * 0.05
                epoch_val_loss += total_val_loss.item()
                
        epoch_val_loss /= len(val_data)
        val_losses.append(epoch_val_loss)
        
        # Calculate Validation ROC-AUC for lateral threat detection
        try:
            val_auc = roc_auc_score(all_node_y, all_node_preds)
        except ValueError:
            val_auc = 0.5  # Edge case if val set has only one class
            
        val_roc_aucs.append(val_auc)
        
        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"Epoch {epoch+1:02d}/{epochs:02d} | Train Loss: {epoch_loss:.4f} | Val Loss: {epoch_val_loss:.4f} | Val Intrusion ROC-AUC: {val_auc:.4f}")
            
    print("Training finished successfully!")
    
    # Save training plots
    os.makedirs("dashboard", exist_ok=True)
    plot_training_metrics(train_losses, val_losses, val_roc_aucs)
    
    # Save weights
    torch.save(model.state_dict(), "gnn_model.pt")
    print("Pre-trained model saved to 'gnn_model.pt'.")
    
    return model, {
        "final_train_loss": train_losses[-1],
        "final_val_loss": val_losses[-1],
        "final_val_auc": val_roc_aucs[-1]
    }

def plot_training_metrics(train_losses, val_losses, val_roc_aucs):
    """
    Generates and saves professional dark-themed charts matching dashboard aesthetics.
    """
    plt.style.use('dark_background')
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Color palette
    color_primary = "#00f0ff"    # Cyan
    color_secondary = "#a020f0"  # Purple
    color_success = "#00ff7f"    # Neon green
    
    # Loss curves
    ax1.plot(train_losses, label="Train Loss", color=color_primary, linewidth=2)
    ax1.plot(val_losses, label="Val Loss", color=color_secondary, linewidth=2, linestyle="--")
    ax1.set_title("Multi-Task Training Loss Convergence", fontsize=12, pad=10, color="white")
    ax1.set_xlabel("Epochs", fontsize=10)
    ax1.set_ylabel("Loss", fontsize=10)
    ax1.grid(color="#333333", linestyle=":", linewidth=0.5)
    ax1.legend(loc="upper right", framealpha=0.2)
    
    # AUC curve
    ax2.plot(val_roc_aucs, label="Intrusion Detection ROC-AUC", color=color_success, linewidth=2)
    ax2.axhline(0.85, color="red", linestyle=":", label="Production Threshold (0.85)")
    ax2.set_title("Validation Intrusion Detection Accuracy", fontsize=12, pad=10, color="white")
    ax2.set_xlabel("Epochs", fontsize=10)
    ax2.set_ylabel("ROC-AUC Score", fontsize=10)
    ax2.set_ylim(0.45, 1.05)
    ax2.grid(color="#333333", linestyle=":", linewidth=0.5)
    ax2.legend(loc="lower right", framealpha=0.2)
    
    plt.tight_layout()
    plt.savefig("dashboard/training_metrics.png", dpi=150, transparent=True)
    plt.close()
    print("Saved training progress plot to 'dashboard/training_metrics.png'.")


if __name__ == "__main__":
    # Generate data
    dataset = generate_dataset(num_simulations=6, steps_per_sim=40)
    
    # Train
    train_model(dataset, epochs=30, lr=0.005)
