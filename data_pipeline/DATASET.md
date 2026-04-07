# CommonRoad-NuPlan Graph Classification Dataset

## Overview

A graph classification dataset for autonomous driving traffic scenario analysis. Each graph represents a **20-frame spatio-temporal traffic scenario** from the Boston area, stored as a PyG (PyTorch Geometric) `Data` object with a traffic congestion label.

**You will receive one file**: `commonroad_nuplan_processed.pt` (643.6 MB)

| Property | Value |
| --- | --- |
| Total graphs | 756 |
| Node feature dim | 13 |
| Number of classes | 3 |
| Avg nodes per graph | 7,642 |
| Avg edges per graph | 27,061 |
| Avg node degree | 3.54 |
| Graph density | 0.000515 |

## Prerequisites

```bash
# Required packages
pip install torch
pip install torch_geometric
pip install scikit-learn   # for train/test split in examples
```

Tested with Python 3.10, PyTorch 2.x, PyG 2.x. CUDA is optional (CPU works but slower for training).

## File Structure

Loading the `.pt` file returns a Python dictionary:

```python
data = torch.load("commonroad_nuplan_processed.pt", weights_only=False, map_location=device)
```

```
data (dict)
├── 'graphs'            List[Data]   756 PyG Data objects
├── 'labels'            List[int]    756 labels, values in {0, 1, 2}
├── 'label_names'       dict         {0: "free-flow", 1: "transitional", 2: "congested"}
├── 'num_classes'       int          3
└── 'num_node_features' int          13
```

Each `Data` object contains:

```
Data(
    x          = Tensor [num_nodes, 13]     # node feature matrix
    edge_index = Tensor [2, num_edges]      # edge connectivity (COO format)
    node_type  = Tensor [num_nodes]         # 0 = vehicle, 1 = lanelet
    y          = Tensor [1]                 # graph label (0, 1, or 2)
)
```

> **Note**: Edge attributes (`edge_attr`) from the original heterogeneous graphs are not included in the processed dataset. Only the graph topology (`edge_index`) is preserved. If you need edge features, you would need to regenerate from the raw data (see Appendix).

## Quick Verification

Run this after downloading to verify the file is intact:

```python
import torch

data = torch.load("commonroad_nuplan_processed.pt", weights_only=False, map_location="cpu")

graphs = data['graphs']
labels = data['labels']

print(f"Graphs:          {len(graphs)}")              # 756
print(f"Classes:         {data['num_classes']}")       # 3
print(f"Feature dim:     {data['num_node_features']}") # 13
print(f"Label names:     {data['label_names']}")
print(f"First graph:     {graphs[0]}")
print(f"Label dist:      { {v: labels.count(v) for v in [0,1,2]} }")

# Expected output:
# Graphs:          756
# Classes:         3
# Feature dim:     13
# Label names:     {0: 'free-flow', 1: 'transitional', 2: 'congested'}
# First graph:     Data(x=[7989, 13], edge_index=[2, 26870], node_type=[7989], y=[1])
# Label dist:      {0: 250, 1: 256, 2: 250}
```

## Labels

Each graph is labeled by a **traffic congestion index**:

```
congestion_index = normalize(vehicle_density_per_frame) - normalize(avg_vehicle_speed)
```

Split into 3 classes at the 33rd and 67th percentiles:

| Class | Name | Description | Count | Ratio |
| --- | --- | --- | --- | --- |
| 0 | Free-flow | Low density, high speed | 250 | 33.1% |
| 1 | Transitional | Moderate traffic | 256 | 33.9% |
| 2 | Congested | High density, low speed | 250 | 33.1% |

## Graph Structure

### What is one graph?

Each graph is a **spatio-temporal traffic scenario**: 20 consecutive frames of an autonomous driving scene, stacked into a single graph. The nodes from all frames are flattened into one node list, connected by both spatial edges (within a frame) and temporal edges (across frames).

### Spatio-Temporal Graph Illustration

Using `data-0002-0000.pt` as an example (149 vehicles + 7,840 lanelets = 7,989 nodes):

```
                       ┌──────────────────────────────────────────────────────────────┐
                       │                    One Graph (one .pt file)                   │
                       │        Total: 149 vehicles + 7,840 lanelets = 7,989 nodes    │
                       │               26,870 edges (5 types merged)                  │
                       └──────────────────────────────────────────────────────────────┘

 Frame 0   🚗0  🚗1  🚗2  🚗3  🚗4  🚗5  🚗6       🛣️[0..391]  (392 lanelets)
            │╲   │╲   │╲   │╲   │╲   │╲   │╲
            │ ╲  │ ╲  │ ╲  │ ╲  │ ╲  │ ╲  │ ╲       temporal edges: same vehicle
            │  ╲ │  ╲ │  ╲ │  ╲ │  ╲ │  ╲ │  ╲      tracked across frames
            ▼   ▼▼   ▼▼   ▼▼   ▼▼   ▼▼   ▼▼   ▼
 Frame 1   🚗7  🚗8  🚗9  🚗10 🚗11 🚗12 🚗13      🛣️[392..783]
            │╲   │╲   │╲   │╲   │╲   │╲   │╲
            ▼  ╲ ▼  ╲ ▼  ╲ ▼  ╲ ▼  ╲ ▼  ╲ ▼  ╲
 Frame 2   🚗14 🚗15 🚗16 🚗17 🚗18 🚗19 🚗20      🛣️[784..1175]
            :    :    :    :    :    :    :
           ...  ...  ...  ...  ...  ...  ...          (20 frames total)
            :    :    :    :    :    :    :    :
 Frame 19  🚗141 🚗142 🚗143 🚗144 🚗145 🚗146 🚗147 🚗148   🛣️[7448..7839]
```

**Within each frame** (spatial edges):

```
  🚗 ←── V2V ──→ 🚗     vehicle-to-vehicle interaction
  🚗 ←── V2L ──→ 🛣️     vehicle-to-lanelet occupancy
  🛣️ ←── L2L ──→ 🛣️     road topology (successor, predecessor, adjacent)
```

**Across frames** (temporal edges):

```
  🚗(frame 0) ──temporal──→ 🚗(frame 1)    same physical vehicle, next frame
  🚗(frame 0) ──temporal──→ 🚗(frame 2)    same physical vehicle, two frames later

  Example:
    vehicle[0] (frame 0)  →  vehicle[7]  (frame 1)     # car A at t=0 → car A at t=1
    vehicle[1] (frame 0)  →  vehicle[8]  (frame 1)     # car B at t=0 → car B at t=1
    vehicle[0] (frame 0)  →  vehicle[14] (frame 2)     # car A at t=0 → car A at t=2
```

**After conversion** (what you receive):

```
  Data(x=[7989, 13], edge_index=[2, 26870], node_type=[7989], y=[1])
        ▲        ▲                    ▲                          ▲
        │        │                    │                          └─ congestion label
        │        │                    └─ all 5 edge types merged into one edge set
        │        └─ 11-dim features + 2-dim one-hot type encoding
        └─ 149 vehicles + 7840 lanelets, flattened into one node list
```

### Node composition

| Type | Avg count per graph | Percentage | Description |
| --- | --- | --- | --- |
| vehicle | ~157 (across 20 frames) | ~2% | Traffic participants (cars, trucks, etc.) |
| lanelet | ~7,485 (across 20 frames) | ~98% | Road lane segments |

Use `node_type` to separate them:

```python
g = graphs[0]
vehicle_mask = (g.node_type == 0)   # vehicle nodes
lanelet_mask = (g.node_type == 1)   # lanelet nodes
vehicle_features = g.x[vehicle_mask]  # [149, 13]
lanelet_features = g.x[lanelet_mask]  # [7840, 13]
```

### Edge composition (merged)

All 5 original edge types are merged into a single `edge_index`. No edge type labels are stored.

| Original edge type | Avg edges | Description |
| --- | --- | --- |
| vehicle → vehicle (spatial) | 953 | Interaction between nearby vehicles (same frame) |
| lanelet → lanelet | 22,489 | Road network topology |
| vehicle → lanelet | 200 | Which lane a vehicle is on |
| lanelet → vehicle | 200 | Reverse of above |
| vehicle → vehicle (temporal) | 1,536 | Same vehicle tracked across time frames |

## Node Features (13 dimensions)

All features are **z-score normalized** (mean ≈ 0, std ≈ 1). The two node types share the same 13-dim feature vector, but occupy different dimensions:

```
               dim:  0    1    2    3    4    5    6    7    8    9   10   11   12
              ┌────┬────┬────┬────┬────┬────┬────┬────┬────┬────┬────┬────┬────┐
  vehicle     │spd │ 0  │ 0  │ 0  │a_x │a_y │hdg │len │wid │sz1 │sz2 │ 1  │ 0  │
              ├────┼────┼────┼────┼────┼────┼────┼────┼────┼────┼────┼────┼────┤
  lanelet     │len │crv │ori │w_s │w_m │w_e │ 0  │ 0  │ 0  │ 0  │ 0  │ 0  │ 1  │
              └────┴────┴────┴────┴────┴────┴────┴────┴────┴────┴────┴────┴────┘
                        active features              zero-padded       type
```

### Vehicle nodes (dim 11 = 1, dim 12 = 0)

| Dim | Feature | Description | Mean | Std | Min | Max |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | Speed | Vehicle speed | 0.14 | 1.10 | -0.82 | 4.06 |
| 1 | (unused) | Always zero | 0 | 0 | 0 | 0 |
| 2 | (unused) | Always zero | 0 | 0 | 0 | 0 |
| 3 | (unused) | Always zero | 0 | 0 | 0 | 0 |
| 4 | Acceleration x | Longitudinal acceleration | 0.02 | 1.12 | -2.38 | 1.59 |
| 5 | Acceleration y | Lateral acceleration | -0.25 | 1.01 | -1.47 | 1.22 |
| 6 | Heading | Vehicle heading angle | -0.06 | 1.00 | -1.83 | 1.30 |
| 7 | Length | Vehicle body length | 0.00 | 1.00 | -0.84 | 6.51 |
| 8 | Width | Vehicle body width | 0.03 | 0.97 | -1.35 | 3.60 |
| 9 | Size param 1 | Additional size parameter | 0.01 | 1.00 | -0.70 | 1.43 |
| 10 | Size param 2 | Additional size parameter | -0.13 | 0.94 | -0.69 | 1.45 |
| 11 | Type: vehicle | One-hot indicator = 1 | 1 | 0 | 1 | 1 |
| 12 | Type: lanelet | One-hot indicator = 0 | 0 | 0 | 0 | 0 |

### Lanelet nodes (dim 11 = 0, dim 12 = 1)

| Dim | Feature | Description | Mean | Std | Min | Max |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | Lane length | Length of the lane segment | -0.04 | 1.02 | -3.83 | 1.45 |
| 1 | Curvature | Lane curvature | 0.02 | 1.09 | -0.34 | 50.73 |
| 2 | Orientation | Lane heading direction | 0.36 | 1.74 | -3.14 | 3.14 |
| 3 | Width (start) | Lane width at start point | 0.02 | 1.08 | -1.56 | 14.95 |
| 4 | Width (middle) | Lane width at midpoint | 0.02 | 1.08 | -1.83 | 15.24 |
| 5 | Width (end) | Lane width at end point | 0.02 | 1.08 | -1.57 | 15.09 |
| 6–10 | (zero-padded) | Padding to align with vehicle | 0 | 0 | 0 | 0 |
| 11 | Type: vehicle | One-hot indicator = 0 | 0 | 0 | 0 | 0 |
| 12 | Type: lanelet | One-hot indicator = 1 | 1 | 0 | 1 | 1 |

Dims 11–12 are **one-hot node type indicators**. This allows a standard homogeneous GNN to learn different behaviors for vehicle vs. lanelet nodes without requiring a heterogeneous GNN architecture.

## Usage

### Loading the dataset

```python
import torch
from torch_geometric.loader import DataLoader

# Load the processed dataset
DATASET_PATH = "path/to/commonroad_nuplan_processed.pt"  # adjust to your location

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
data = torch.load(DATASET_PATH, weights_only=False, map_location=device)

graphs = data['graphs']             # List[Data], len=756
labels = data['labels']             # List[int], values in {0, 1, 2}
n_classes = data['num_classes']     # 3
n_features = data['num_node_features']  # 13

# Inspect one graph
g = graphs[0]
print(g)  # Data(x=[7989, 13], edge_index=[2, 26870], node_type=[7989], y=[1])
```

### Iterating with PyG DataLoader

```python
loader = DataLoader(graphs, batch_size=4, shuffle=True)

for batch in loader:
    # batch.x:          [total_nodes_in_batch, 13]
    # batch.edge_index: [2, total_edges_in_batch]
    # batch.y:          [4]                         (one label per graph)
    # batch.batch:      [total_nodes_in_batch]      (maps each node to its graph)
    ...
```

### GNN Training Example (Graph Classification)

A minimal GIN (Graph Isomorphism Network) training example:

```python
import torch
import torch.nn.functional as F
from torch_geometric.nn import GINConv, global_mean_pool
from torch_geometric.loader import DataLoader
from sklearn.model_selection import train_test_split

# ---- 1. Load data ----
DATASET_PATH = "path/to/commonroad_nuplan_processed.pt"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
data = torch.load(DATASET_PATH, weights_only=False, map_location=device)

graphs = data['graphs']
n_classes = data['num_classes']         # 3
n_features = data['num_node_features']  # 13

# ---- 2. Train/test split ----
train_graphs, test_graphs = train_test_split(graphs, test_size=0.2, random_state=42)
train_loader = DataLoader(train_graphs, batch_size=8, shuffle=True)
test_loader = DataLoader(test_graphs, batch_size=8)

# ---- 3. Define model ----
class GINClassifier(torch.nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim):
        super().__init__()
        # Two GIN layers
        mlp1 = torch.nn.Sequential(
            torch.nn.Linear(in_dim, hidden_dim),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden_dim, hidden_dim),
        )
        mlp2 = torch.nn.Sequential(
            torch.nn.Linear(hidden_dim, hidden_dim),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden_dim, hidden_dim),
        )
        self.conv1 = GINConv(mlp1)
        self.conv2 = GINConv(mlp2)
        self.classifier = torch.nn.Linear(hidden_dim, out_dim)

    def forward(self, x, edge_index, batch):
        # Node-level message passing
        x = F.relu(self.conv1(x, edge_index))
        x = F.relu(self.conv2(x, edge_index))
        # Graph-level readout
        x = global_mean_pool(x, batch)
        return self.classifier(x)

model = GINClassifier(n_features, 64, n_classes).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# ---- 4. Training loop ----
for epoch in range(50):
    model.train()
    total_loss = 0
    for batch in train_loader:
        batch = batch.to(device)
        out = model(batch.x, batch.edge_index, batch.batch)
        loss = F.cross_entropy(out, batch.y.squeeze())
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * batch.num_graphs

    # ---- 5. Evaluation ----
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for batch in test_loader:
            batch = batch.to(device)
            pred = model(batch.x, batch.edge_index, batch.batch).argmax(dim=1)
            correct += (pred == batch.y.squeeze()).sum().item()
            total += batch.num_graphs

    if (epoch + 1) % 10 == 0:
        print(f"Epoch {epoch+1:3d}  Loss: {total_loss/len(train_graphs):.4f}  "
              f"Test Acc: {correct/total:.4f}")
```

### Important: Large Graph Considerations

Each graph in this dataset is **significantly larger than typical graph classification benchmarks**:

| Dataset | Avg Nodes | Avg Edges |
| --- | --- | --- |
| MUTAG | 18 | 20 |
| PROTEINS | 39 | 73 |
| IMDB-BINARY | 20 | 97 |
| **This dataset** | **7,642** | **27,061** |

This has direct consequences for training:

**Memory**: A single graph with ~8K nodes and ~27K edges already consumes substantial GPU memory. With `batch_size=8`, a batch contains ~60K nodes. Reduce `batch_size` (even to 1) if you encounter OOM errors, or use gradient accumulation.

**Speed**: Message passing over ~27K edges per graph is expensive. A full epoch over 756 graphs can be slow.

**Optimization strategies**:

| Strategy | Description |
| --- | --- |
| **Subgraph sampling** | Use `torch_geometric.loader.ClusterLoader` or `NeighborLoader` to sample subgraphs instead of loading full graphs |
| **Vehicle-only subgraph** | Drop lanelet nodes (98% of nodes) and keep only vehicle V2V + temporal edges for a lightweight version |
| **Reduce GNN depth** | 2 layers is usually sufficient; deeper models amplify cost without clear gains on large sparse graphs |
| **Use GCN over GIN** | GCN is ~2x faster than GIN per layer (simple mean aggregation vs MLP + sum), with comparable accuracy in practice |
| **Mixed precision** | `torch.cuda.amp.autocast()` can cut memory usage and speed up training on modern GPUs |
| **Pre-compute pooling** | For very large graphs, apply a graph coarsening step (e.g., `graclus`) before GNN to reduce node count |

## Appendix: Raw Data Details

> **This section is for reference only.** You do not need the raw data to use this dataset. It documents how the processed dataset was generated from the original source.

### Source

- **Original dataset**: [CommonRoad-NuPlan Scenario Dataset](https://zenodo.org/records/7595744)
- **City**: Boston
- **Generated by**: [commonroad-geometric](https://github.com/CommonRoad/commonroad-geometric) library
- **Raw format**: `CommonRoadDataTemporal` (PyG HeteroData subclass)
- **Raw files**: 756 `.pt` files (HeteroData format)

### Raw HeteroData structure (per .pt file)

```text
CommonRoadDataTemporal
├── vehicle (node type)
│   ├── x:           [N_v, 11]     node features (speed, accel, heading, size)
│   ├── pos:         [N_v, 2]      absolute position (x, y)
│   ├── orientation: [N_v, 1]      heading angle
│   ├── vertices:    [N_v, 10]     vehicle bounding box corners
│   ├── is_ego_mask: [N_v, 1]      ego vehicle flag
│   ├── id:          [N_v, 1]      vehicle tracking ID
│   ├── batch:       [N_v]         frame index (0..19)
│   └── ptr:         [21]          frame boundary pointers
│
├── lanelet (node type)
│   ├── x:              [N_l, 0]      empty (features in named attrs below)
│   ├── length:         [N_l, 1]      lane segment length
│   ├── curvature:      [N_l, 1]      lane curvature
│   ├── orientation:    [N_l, 1]      lane heading
│   ├── width:          [N_l, 10]     lane width at 10 sample points
│   ├── center_vertices:[N_l, 20]     center line (10 points x 2D)
│   ├── left_vertices:  [N_l, 20]     left boundary
│   ├── right_vertices: [N_l, 20]     right boundary
│   ├── batch:          [N_l]         frame index (0..19)
│   └── ...
│
├── (vehicle, to, vehicle)          # spatial: V2V interaction
│   ├── edge_index: [2, E_vv]
│   ├── edge_attr:  [E_vv, 9]      relative position, velocity, distance, etc.
│   └── distance:   [E_vv, 1]
│
├── (lanelet, to, lanelet)          # spatial: road topology
│   ├── edge_index: [2, E_ll]
│   ├── type:       [E_ll, 1]      relation type (0-9: successor, predecessor, adjacent...)
│   ├── distance:   [E_ll, 1]
│   └── ...
│
├── (vehicle, to, lanelet)          # spatial: lane occupancy
│   ├── edge_index: [2, E_vl]
│   └── edge_attr:  [E_vl, 6]      lateral offset, arclength, etc.
│
├── (lanelet, to, vehicle)          # spatial: reverse of above
│   └── edge_index: [2, E_lv]
│
└── (vehicle, temporal, vehicle)    # temporal: same vehicle across frames
    ├── edge_index: [2, E_t]
    ├── edge_attr:  [E_t, 1]       time difference
    └── t_src:      [E_t, 1]       source frame index
```

### Regenerating the dataset

The processing pipeline (`commonroad_nuplan_loader.py`) performs:

1. Load all 756 raw `.pt` HeteroData files
2. Compute congestion labels from vehicle speed and density
3. Convert each heterogeneous graph to a homogeneous `Data` object:
   - Vehicle features: use original 11-dim `x`
   - Lanelet features: build 6-dim vector from `length`, `curvature`, `orientation`, `width`, then zero-pad to 11
   - Append 2-dim one-hot node type encoding (total: 13 dims)
   - Merge all 5 edge types into a single `edge_index`
4. Save as `commonroad_nuplan_processed.pt`

To regenerate, delete the processed file and run:

```bash
python commonroad_nuplan_loader.py
```
