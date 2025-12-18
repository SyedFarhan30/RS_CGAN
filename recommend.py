import torch
import numpy as np

def recommend_topk(G, user_id, user_pos_set, k=10, device="cpu"):
    G.eval()
    u = torch.tensor([user_id], dtype=torch.long).to(device)
    scores = G(u).squeeze(0).detach().cpu().numpy()

    for seen in user_pos_set:
        scores[seen] = -1e9

    return np.argsort(-scores)[:k].tolist()
