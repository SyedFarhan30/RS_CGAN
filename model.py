import torch
import torch.nn as nn

class Generator(nn.Module):
    def __init__(self, num_users, num_items, embed_dim=32, noise_dim=16, hidden=128):
        super().__init__()
        self.noise_dim = noise_dim
        self.user_emb = nn.Embedding(num_users, embed_dim)
        self.fc = nn.Sequential(
            nn.Linear(embed_dim + noise_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, num_items)
        )

    def forward(self, user_ids):
        b = user_ids.size(0)
        z = torch.randn(b, self.noise_dim, device=user_ids.device)
        u = self.user_emb(user_ids)
        return self.fc(torch.cat([u, z], dim=1))


class Discriminator(nn.Module):
    def __init__(self, num_users, num_items, embed_dim=32, hidden=128):
        super().__init__()
        self.user_emb = nn.Embedding(num_users, embed_dim)
        self.item_emb = nn.Embedding(num_items, embed_dim)
        self.fc = nn.Sequential(
            nn.Linear(embed_dim * 2, hidden),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden, 1),
            nn.Sigmoid()
        )

    def forward(self, user_ids, item_ids):
        u = self.user_emb(user_ids)
        i = self.item_emb(item_ids)
        return self.fc(torch.cat([u, i], dim=1))
