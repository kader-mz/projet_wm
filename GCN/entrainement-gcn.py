import torch
import torch.nn.functional as F
from torch_geometric.nn import GCNConv
import time
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from torch_geometric.data import Data

# Chargement des données (adapte si besoin)
train_df: pd.DataFrame = pd.read_excel("C:\\Users\\kader\\Desktop\\TP-F\\train_gnn.xlsx")

# Encodage des nœuds (users/books)
user_ids = train_df["user_id"].unique()
book_ids = train_df["book_id"].unique()
user_map = {u: i for i, u in enumerate(user_ids)}
book_map = {b: i + len(user_ids) for i, b in enumerate(book_ids)}

src = train_df["user_id"].map(user_map).values
dst = train_df["book_id"].map(book_map).values
edge_index = torch.tensor(np.vstack([src, dst]), dtype=torch.long)

# Poids (final_score) – Option : Normalise à [0,1] si négatifs posent pb
edge_weight = torch.tensor(train_df["final_score"].values, dtype=torch.float)
# Optionnel : Normalise (commente si pas besoin)
min_score, max_score = edge_weight.min(), edge_weight.max()
edge_weight = (edge_weight - min_score) / (max_score - min_score)  # → [0,1]

num_nodes = len(user_map) + len(book_map)
data = Data(edge_index=edge_index, edge_weight=edge_weight, num_nodes=num_nodes)
print(data)

# Device (CPU sur ton PC Iris Xe)
device = torch.device("cpu")
print("Device :", device)
data = data.to(device)

# Modèle amélioré avec dropout
class GCN(torch.nn.Module):
    def __init__(self, num_nodes, hidden_dim=64):
        super().__init__()
        self.embedding = torch.nn.Embedding(num_nodes, hidden_dim)
        self.conv1 = GCNConv(hidden_dim, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, 1)
        self.dropout = torch.nn.Dropout(0.3)  # Ajout pour régulariser

    def forward(self, data):
        x = self.embedding.weight
        edge_index = data.edge_index
        edge_weight = data.edge_weight

        x = self.conv1(x, edge_index, edge_weight)
        x = F.relu(x)
        x = self.dropout(x)
        x = self.conv2(x, edge_index, edge_weight)
        return x.squeeze()

model = GCN(num_nodes=data.num_nodes, hidden_dim=64).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)  # Baisse lr pour mieux converger
criterion = torch.nn.MSELoss()

epochs = 100  # Plus pour voir convergence
losses = []
prev_loss = float('inf')  # Pour early stopping

start_time = time.time()

for epoch in range(epochs):
    model.train()
    optimizer.zero_grad()

    node_outputs = model(data)
    src, dst = data.edge_index
    predictions = node_outputs[src]  # Option : + node_outputs[dst] pour bipartite ?
    targets = data.edge_weight

    loss = criterion(predictions, targets)
    loss.backward()
    optimizer.step()

    losses.append(loss.item())

    if epoch % 10 == 0:
        print(f"Epoch {epoch:03d} | Loss = {loss.item():.4f}")

    # Early stopping si stagnation
    if abs(prev_loss - loss.item()) < 1e-4:  # Tolérance petite
        print(f"Arrêt précoce à epoch {epoch} (perte stable)")
        break
    prev_loss = loss.item()

end_time = time.time()
print("⏱️ Temps d'entraînement :", round(end_time - start_time, 2), "secondes")

# Debug losses
print("Pertes : Min =", min(losses), "| Max =", max(losses), "| Moyenne =", np.mean(losses))

# Plot corrigé avec bon scaling
plt.figure(figsize=(10, 6))
plt.plot(range(len(losses)), losses, marker='o', linestyle='-', color='b')  # Ajout marker pour visibilité
plt.xlim(0, len(losses))  # Force axe x de 0 à nb epochs
if losses:  # Si non vide
    plt.ylim(min(losses) - 0.1, max(losses) + 0.1)  # Bon zoom sur y
plt.xlabel("Epoch")
plt.ylabel("Loss (MSE)")
plt.title("GCN Training Loss")
plt.grid(True)
plt.show()