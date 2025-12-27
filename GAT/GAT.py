# =============================================================================
# GAT.py - Script complet corrigé pour exécution locale (Windows/Python)
# =============================================================================

# 1. Installation des dépendances (exécuter manuellement si besoin via pip)
# pip install scikit-learn torch-geometric -f https://data.pyg.org/whl/torch-2.5.0+cpu.html
# (Les warnings sur pyg-lib etc. sont normaux sur CPU Windows, ignore-les)

# 2. Imports
import torch
import torch.nn.functional as F
from torch_geometric.nn import GATConv
from sklearn.metrics import mean_squared_error, mean_absolute_error  # Ajout corrigé
import math
import time
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from torch_geometric.data import Data

# ----------------------------------------------------------------------
# 3. Chemin vers ton fichier Excel (adapte si besoin)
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
# 4. Création du mapping users et books
# ----------------------------------------------------------------------
user_ids = train_df["user_id"].unique()
book_ids = train_df["book_id"].unique()

user_map = {u: i for i, u in enumerate(user_ids)}
book_map = {b: i + len(user_ids) for i, b in enumerate(book_ids)}

print(f"Nombre d'utilisateurs uniques : {len(user_ids)}")
print(f"Nombre de livres uniques : {len(book_ids)}")

# ----------------------------------------------------------------------
# 5. Construction des arêtes (user → book)
# ----------------------------------------------------------------------
src = train_df["user_id"].map(user_map).values
dst = train_df["book_id"].map(book_map).values

edge_index = torch.tensor(np.vstack([src, dst]), dtype=torch.long)

# ----------------------------------------------------------------------
# 6. Poids des arêtes = final_score (avec normalisation [0,1])
# ----------------------------------------------------------------------
edge_weight_raw = torch.tensor(train_df["final_score"].values, dtype=torch.float)

# Normalisation (recommandée pour MSE stable)
min_val, max_val = edge_weight_raw.min(), edge_weight_raw.max()
if max_val > min_val:
    edge_weight = (edge_weight_raw - min_val) / (max_val - min_val)
    print(f"final_score normalisé → [{edge_weight.min():.3f}, {edge_weight.max():.3f}]")
else:
    edge_weight = torch.zeros_like(edge_weight_raw)
    print("Attention : tous les final_score identiques → normalisation impossible")

# ----------------------------------------------------------------------
# 7. Création de l'objet Data PyG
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
# 8. Device (CPU sur ton ordinateur local)
# ----------------------------------------------------------------------
device = torch.device("cpu")  # Pas de GPU sur Iris Xe
print("\nDevice utilisé :", device)
data = data.to(device)

# ----------------------------------------------------------------------
# 9. Modèle GAT
# ----------------------------------------------------------------------
class GAT(torch.nn.Module):
    def __init__(self, num_nodes, hidden_dim=64, heads=4):
        super().__init__()
        self.embedding = torch.nn.Embedding(num_nodes, hidden_dim)
        self.gat1 = GATConv(hidden_dim, hidden_dim, heads=heads, concat=True, dropout=0.3)
        self.gat2 = GATConv(hidden_dim * heads, 1, heads=1, concat=False, dropout=0.3)

    def forward(self, data):
        x = self.embedding.weight
        edge_index = data.edge_index
        # Note : GAT n'utilise pas edge_weight directement, mais on peut l'ajouter si besoin

        x = self.gat1(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=0.3, training=self.training)
        x = self.gat2(x, edge_index)
        return x.squeeze()

# ----------------------------------------------------------------------
# 10. Instanciation et entraînement
# ----------------------------------------------------------------------
model_gat = GAT(num_nodes=data.num_nodes, hidden_dim=64).to(device)
optimizer = torch.optim.Adam(model_gat.parameters(), lr=0.001)
criterion = torch.nn.MSELoss()

epochs = 100
losses_gat = []
prev_loss = float('inf')

print("\nDémarrage de l'entraînement GAT...")
start_time = time.time()

for epoch in range(epochs):
    model_gat.train()
    optimizer.zero_grad()

    node_outputs = model_gat(data)
    src, dst = data.edge_index
    predictions = node_outputs[src]  # prédiction pour les users (sources)
    targets = data.edge_weight

    loss = criterion(predictions, targets)
    loss.backward()
    optimizer.step()

    current_loss = loss.item()
    losses_gat.append(current_loss)

    if epoch % 10 == 0:
        print(f"[GAT] Epoch {epoch:03d}/{epochs-1} | Loss = {current_loss:.4f}")

    # Early stopping
    if abs(prev_loss - current_loss) < 1e-4:
        print(f"Arrêt précoce à epoch {epoch} (perte stable)")
        break
    prev_loss = current_loss

end_time = time.time()
print(f"\nEntraînement terminé en {round(end_time - start_time, 2)} secondes")

# ----------------------------------------------------------------------
# 11. Évaluation (RMSE/MAE sur le train pour test simple)
# ----------------------------------------------------------------------
model_gat.eval()
with torch.no_grad():
    node_outputs = model_gat(data)
    predictions = node_outputs[data.edge_index[0]].cpu().numpy()  # src = users
    targets = data.edge_weight.cpu().numpy()

rmse = math.sqrt(mean_squared_error(targets, predictions))
mae = mean_absolute_error(targets, predictions)
print(f"\n✅ Évaluation GAT (sur train) : RMSE = {rmse:.4f}, MAE = {mae:.4f}")

# ----------------------------------------------------------------------
# 12. Courbe de perte
# ----------------------------------------------------------------------
plt.figure(figsize=(10, 6))
plt.plot(range(len(losses_gat)), losses_gat, marker='o', linestyle='-', color='r', label='GAT Loss')
plt.xlim(0, len(losses_gat))
if losses_gat:
    plt.ylim(min(losses_gat) - 0.05 * (max(losses_gat)-min(losses_gat)), max(losses_gat) + 0.05 * (max(losses_gat)-min(losses_gat)))
plt.xlabel("Epoch")
plt.ylabel("Loss (MSE)")
plt.title("Évolution de la perte - GAT")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()