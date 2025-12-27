import torch
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv
import time
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from torch_geometric.data import Data

# ----------------------------------------------------------------------
# 1. Chemin vers ton fichier (adapte selon ton ordinateur)
# ----------------------------------------------------------------------
EXCEL_PATH = r"C:\Users\kader\Desktop\TP-F\train_gnn.xlsx"  # ← change si nécessaire

print("Chargement des données depuis :", EXCEL_PATH)
try:
    train_df = pd.read_excel(EXCEL_PATH)
    print("Données chargées →", train_df.shape)
except FileNotFoundError:
    print(f"ERREUR : Le fichier {EXCEL_PATH} n'existe pas !")
    exit(1)
except Exception as e:
    print("Erreur lors du chargement :", e)
    exit(1)

# ----------------------------------------------------------------------
# 2. Création du mapping users et books
# ----------------------------------------------------------------------
user_ids = train_df["user_id"].unique()
book_ids = train_df["book_id"].unique()

user_map = {u: i for i, u in enumerate(user_ids)}
book_map = {b: i + len(user_ids) for i, b in enumerate(book_ids)}

print(f"Nombre d'utilisateurs uniques : {len(user_ids)}")
print(f"Nombre de livres uniques : {len(book_ids)}")

# ----------------------------------------------------------------------
# 3. Construction des arêtes (user → book)
# ----------------------------------------------------------------------
src = train_df["user_id"].map(user_map).values
dst = train_df["book_id"].map(book_map).values

edge_index = torch.tensor(np.vstack([src, dst]), dtype=torch.long)

# ----------------------------------------------------------------------
# 4. Poids des arêtes = final_score (avec normalisation [0,1])
# ----------------------------------------------------------------------
edge_weight_raw = torch.tensor(train_df["final_score"].values, dtype=torch.float)

# Normalisation recommandée (sinon MSE explose avec valeurs négatives)
min_val, max_val = edge_weight_raw.min(), edge_weight_raw.max()
if max_val > min_val:
    edge_weight = (edge_weight_raw - min_val) / (max_val - min_val)
    print(f"final_score normalisé → [{edge_weight.min():.3f}, {edge_weight.max():.3f}]")
else:
    edge_weight = torch.zeros_like(edge_weight_raw)
    print("Attention : tous les final_score identiques → normalisation impossible")

# ----------------------------------------------------------------------
# 5. Création de l'objet Data PyG
# ----------------------------------------------------------------------
num_nodes = len(user_map) + len(book_map)
data = Data(
    edge_index=edge_index,
    edge_weight=edge_weight,
    num_nodes=num_nodes
)

print("\nGraphe créé :")
print(data)

# ----------------------------------------------------------------------
# 6. Device (CPU sur ton ordinateur local)
# ----------------------------------------------------------------------
device = torch.device("cpu")  # Pas de GPU sur Iris Xe
print("\nDevice utilisé :", device)
data = data.to(device)

# ----------------------------------------------------------------------
# 7. Modèle GraphSAGE
# ----------------------------------------------------------------------
class GraphSAGE(torch.nn.Module):
    def __init__(self, num_nodes, hidden_dim=64):
        super().__init__()
        self.embedding = torch.nn.Embedding(num_nodes, hidden_dim)
        self.conv1 = SAGEConv(hidden_dim, hidden_dim, aggr="mean")
        self.conv2 = SAGEConv(hidden_dim, 1, aggr="mean")
        self.dropout = torch.nn.Dropout(0.3)

    def forward(self, data):
        x = self.embedding.weight
        edge_index = data.edge_index

        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = self.dropout(x)
        x = self.conv2(x, edge_index)
        return x.squeeze()

# ----------------------------------------------------------------------
# 8. Instanciation et entraînement
# ----------------------------------------------------------------------
model = GraphSAGE(
    num_nodes=data.num_nodes,
    hidden_dim=64
).to(device)

optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
criterion = torch.nn.MSELoss()

epochs = 100
losses = []
prev_loss = float("inf")

print("\nDémarrage de l'entraînement GraphSAGE...")
start_time = time.time()

for epoch in range(epochs):
    model.train()
    optimizer.zero_grad()

    node_outputs = model(data)
    src, dst = data.edge_index
    predictions = node_outputs[src]  # prédiction sur les users (sources)
    targets = data.edge_weight

    loss = criterion(predictions, targets)
    loss.backward()
    optimizer.step()

    current_loss = loss.item()
    losses.append(current_loss)

    if epoch % 10 == 0:
        print(f"[GraphSAGE] Epoch {epoch:03d}/{epochs-1} | Loss = {current_loss:.4f}")

    # Early stopping simple
    if abs(prev_loss - current_loss) < 1e-4:
        print(f"Arrêt précoce à epoch {epoch} (perte stable)")
        break
    prev_loss = current_loss

end_time = time.time()
print(f"\nEntraînement terminé en {round(end_time - start_time, 2)} secondes")

# ----------------------------------------------------------------------
# 9. Affichage des résultats
# ----------------------------------------------------------------------
if losses:
    print("\nStatistiques pertes :")
    print(f"  → Min    : {min(losses):.4f}")
    print(f"  → Max    : {max(losses):.4f}")
    print(f"  → Moyenne: {np.mean(losses):.4f}")
else:
    print("Aucune perte enregistrée → problème pendant l'entraînement")

# Courbe
plt.figure(figsize=(10, 6))
plt.plot(range(len(losses)), losses, marker='o', markersize=4, color='darkorange', label='GraphSAGE Loss')
plt.xlabel("Epoch")
plt.ylabel("Loss (MSE sur scores normalisés)")
plt.title("Évolution de la perte - GraphSAGE")
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.show()