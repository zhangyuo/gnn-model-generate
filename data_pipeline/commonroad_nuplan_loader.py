#!/usr/bin/env python
# coding:utf-8
"""
CommonRoad-NuPlan Dataset Processing Pipeline

Features:
  1. Load raw .pt (HeteroData) files
  2. Heterogeneous graph -> Homogeneous graph conversion (with real lanelet features)
  3. Traffic congestion label generation (free-flow / transitional / congested)
  4. Save as standard PyG dataset (processed_dataset.pt)

Data source: https://zenodo.org/records/7595744
Raw format: CommonRoadDataTemporal from commonroad-geometric (PyG HeteroData)
"""
import os
import sys
import types
import numpy as np
from typing import List, Optional, Tuple

import torch
from torch_geometric.data import Data, HeteroData
from torch_geometric.data.storage import NodeStorage, EdgeStorage

# Script directory for locating data
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# Default paths for raw and processed data
RAW_DATA_DIR = os.path.join(SCRIPT_DIR, "dataset", "commonroad_nuplan")
RAW_PT_DIR = os.path.join(RAW_DATA_DIR, "boston_split", "graph_dataset", "graph_dataset")
PROCESSED_PATH = os.path.join(SCRIPT_DIR, "dataset", "commonroad_nuplan_processed.pt")

# Label names
LABEL_NAMES = {0: "free-flow", 1: "transitional", 2: "congested"}


# ============================================================
# Stub registration (enables torch.load to deserialize commonroad_geometric custom classes)
# ============================================================
def _register_commonroad_stubs():
    for mod_name in [
        "commonroad_geometric",
        "commonroad_geometric.dataset",
        "commonroad_geometric.dataset.commonroad_data",
        "commonroad_geometric.dataset.commonroad_data_temporal",
    ]:
        if mod_name not in sys.modules:
            sys.modules[mod_name] = types.ModuleType(mod_name)

    class VirtualAttributesNodeStorage(NodeStorage):
        pass

    class VirtualAttributesEdgeStorage(EdgeStorage):
        pass

    class CommonRoadDataTemporal(HeteroData):
        pass

    sys.modules["commonroad_geometric.dataset.commonroad_data"].VirtualAttributesNodeStorage = VirtualAttributesNodeStorage
    sys.modules["commonroad_geometric.dataset.commonroad_data"].VirtualAttributesEdgeStorage = VirtualAttributesEdgeStorage
    sys.modules["commonroad_geometric.dataset.commonroad_data_temporal"].CommonRoadDataTemporal = CommonRoadDataTemporal


_register_commonroad_stubs()


# ============================================================
# Core functions
# ============================================================

def load_raw_graphs(data_dir: str = RAW_PT_DIR, max_samples: Optional[int] = None) -> List:
    """Load raw .pt heterogeneous graph files."""
    if not os.path.exists(data_dir):
        raise FileNotFoundError(f"Data directory not found: {data_dir}")

    pt_files = sorted([
        os.path.join(data_dir, f)
        for f in os.listdir(data_dir)
        if f.endswith(".pt")
    ])
    if not pt_files:
        raise FileNotFoundError(f"No .pt files found in {data_dir}")

    if max_samples:
        pt_files = pt_files[:max_samples]

    graphs = []
    failed = 0
    for f in pt_files:
        try:
            graphs.append(torch.load(f, weights_only=False, map_location="cpu"))
        except Exception:
            failed += 1

    print(f"Loaded {len(graphs)} raw scene graphs" + (f", {failed} failed" if failed else ""))
    return graphs


def hetero_to_homogeneous(hetero_data) -> Data:
    """
    Heterogeneous graph -> Homogeneous graph.

    Feature construction:
      - vehicle: original x (11 dims)
      - lanelet: built from length/curvature/orientation/width (6 dims), zero-padded to 11
      - all nodes get 2-dim one-hot type encoding appended
      - final feature dim: 13
    """
    node_types = hetero_data.node_types
    edge_types = hetero_data.edge_types
    type_to_id = {t: i for i, t in enumerate(node_types)}

    # --- Build node features ---
    node_features = {}
    for ntype in node_types:
        store = hetero_data[ntype]
        if hasattr(store, 'x') and store.x is not None and store.x.size(1) > 0:
            node_features[ntype] = store.x
        elif ntype == 'lanelet':
            # Build lanelet features from named attributes
            parts = []
            for attr in ['length', 'curvature', 'orientation']:
                val = getattr(store, attr, None)
                if val is not None:
                    parts.append(val if val.dim() > 1 else val.unsqueeze(-1))
            if hasattr(store, 'width') and store.width is not None and store.width.numel() > 0:
                w = store.width
                parts.append(w[:, [0, w.size(1) // 2, -1]] if w.size(1) >= 3 else w)
            if parts:
                node_features[ntype] = torch.cat(parts, dim=-1)

    max_feat_dim = max((f.size(1) for f in node_features.values()), default=0)

    all_x = []
    node_type_list = []
    for ntype in node_types:
        store = hetero_data[ntype]
        if ntype in node_features:
            feat = node_features[ntype]
            n = feat.size(0)
            pad_dim = max_feat_dim - feat.size(1)
            if pad_dim > 0:
                feat = torch.cat([feat, torch.zeros(n, pad_dim)], dim=-1)
        elif hasattr(store, 'num_nodes'):
            n = store.num_nodes
            feat = torch.zeros(n, max_feat_dim)
        else:
            continue
        type_enc = torch.zeros(n, len(node_types))
        type_enc[:, type_to_id[ntype]] = 1.0
        all_x.append(torch.cat([feat, type_enc], dim=-1))
        node_type_list.extend([type_to_id[ntype]] * n)

    # --- Build edges ---
    cumulative_nodes = {}
    offset = 0
    for ntype in node_types:
        cumulative_nodes[ntype] = offset
        store = hetero_data[ntype]
        if hasattr(store, 'x') and store.x is not None:
            offset += store.x.size(0)
        elif hasattr(store, 'num_nodes'):
            offset += store.num_nodes

    all_edges = []
    for etype in edge_types:
        src_type, _, dst_type = etype
        store = hetero_data[etype]
        if hasattr(store, 'edge_index') and store.edge_index is not None:
            ei = store.edge_index.clone()
            ei[0] += cumulative_nodes.get(src_type, 0)
            ei[1] += cumulative_nodes.get(dst_type, 0)
            all_edges.append(ei)

    x = torch.cat(all_x, dim=0) if all_x else torch.zeros(0)
    edge_index = torch.cat(all_edges, dim=1) if all_edges else torch.zeros(2, 0, dtype=torch.long)
    node_type = torch.tensor(node_type_list, dtype=torch.long)

    return Data(x=x, edge_index=edge_index, node_type=node_type)


def compute_congestion_labels(graphs: List) -> List[int]:
    """
    Traffic congestion labels: free-flow(0) / transitional(1) / congested(2)

    Congestion index = normalize(vehicle_density_per_frame) - normalize(avg_speed)
    Split into 3 classes at 33rd/67th percentiles.
    """
    avg_speeds = []
    vehicle_densities = []

    for g in graphs:
        vx = g['vehicle'].x
        batch = g['vehicle'].batch
        n_frames = batch.max().item() + 1
        nv = g['vehicle'].num_nodes

        avg_speeds.append(vx[:, 0].mean().item())
        vehicle_densities.append(nv / n_frames)

    speeds = np.array(avg_speeds)
    densities = np.array(vehicle_densities)

    s_norm = (speeds - speeds.mean()) / (speeds.std() + 1e-8)
    d_norm = (densities - densities.mean()) / (densities.std() + 1e-8)
    congestion_index = d_norm - s_norm

    thresholds = np.percentile(congestion_index, [33, 67])
    return np.digitize(congestion_index, thresholds).tolist()


def build_dataset(
    raw_dir: str = RAW_PT_DIR,
    max_samples: Optional[int] = None,
) -> Tuple[List[Data], List[int]]:
    """
    Full pipeline: load raw data -> convert -> label -> return PyG Data list.
    """
    # 1. Load
    raw_graphs = load_raw_graphs(raw_dir, max_samples)
    if not raw_graphs:
        return [], []

    # 2. Compute labels (on heterogeneous graphs, requires vehicle subgraph info)
    labels = compute_congestion_labels(raw_graphs)

    # 3. Convert to homogeneous graphs + assign labels
    dataset = []
    for g, label in zip(raw_graphs, labels):
        h = hetero_to_homogeneous(g)
        h.y = torch.tensor([label], dtype=torch.long)
        dataset.append(h)

    return dataset, labels


def save_dataset(dataset: List[Data], labels: List[int], save_path: str = PROCESSED_PATH):
    """Save the processed dataset."""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    torch.save({
        'graphs': dataset,
        'labels': labels,
        'label_names': LABEL_NAMES,
        'num_classes': len(LABEL_NAMES),
        'num_node_features': dataset[0].x.size(1) if dataset else 0,
    }, save_path)
    print(f"Dataset saved: {save_path}")
    print(f"  File size: {os.path.getsize(save_path) / 1024 / 1024:.1f} MB")


def load_dataset(load_path: str = PROCESSED_PATH) -> dict:
    """Load the processed dataset."""
    if not os.path.exists(load_path):
        raise FileNotFoundError(
            f"Processed dataset not found: {load_path}\n"
            f"Please run first: python {os.path.basename(__file__)}"
        )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = torch.load(load_path, weights_only=False, map_location=device)
    print(f"Dataset loaded: {load_path}")
    print(f"  Graphs: {len(data['graphs'])}, Classes: {data['num_classes']}, "
          f"Node features: {data['num_node_features']}")
    return data


def print_dataset_summary(dataset: List[Data], labels: List[int]):
    """Print dataset statistics summary."""
    n = len(dataset)
    nodes = [d.num_nodes for d in dataset]
    edges = [d.num_edges for d in dataset]

    print("\n" + "=" * 60)
    print("Dataset Summary")
    print("=" * 60)
    print(f"Graphs:        {n}")
    print(f"Node features: {dataset[0].x.size(1)}")
    print(f"Classes:       {len(LABEL_NAMES)}")
    print(f"Nodes:         min={min(nodes)}, max={max(nodes)}, mean={np.mean(nodes):.0f}")
    print(f"Edges:         min={min(edges)}, max={max(edges)}, mean={np.mean(edges):.0f}")

    print(f"\nLabel distribution:")
    for i, name in LABEL_NAMES.items():
        count = labels.count(i)
        print(f"  Class {i} ({name}): {count} ({100 * count / n:.1f}%)")

    print(f"\nSample: {dataset[0]}")
    print("=" * 60)


# ============================================================
# Main: Process raw data -> Save standard dataset
# ============================================================
if __name__ == "__main__":
    if os.path.exists(PROCESSED_PATH):
        # Dataset already exists, load and display
        data = load_dataset(PROCESSED_PATH)
        print_dataset_summary(data['graphs'], data['labels'])
        print(f"\nDataset already exists. To regenerate, delete: {PROCESSED_PATH}")
    else:
        # Process all raw data
        print("Processing CommonRoad-NuPlan dataset...")
        dataset, labels = build_dataset(max_samples=None)

        if dataset:
            print_dataset_summary(dataset, labels)
            save_dataset(dataset, labels)
            print("\nUsage:")
            print("  from commonroad_nuplan_loader import load_dataset")
            print("  data = load_dataset()")
            print("  graphs, labels = data['graphs'], data['labels']")
