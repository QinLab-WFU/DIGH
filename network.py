import torch
from torch import nn

class Encoder(nn.Module):

    def __init__(self, visual_dim=512, semantic_dim=512, latent_dim=512):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(visual_dim + semantic_dim, 2048), nn.ReLU())
        self.mean = nn.Linear(2048, latent_dim)
        self.log_var = nn.Linear(2048, latent_dim)
        self.apply(init_weights)

    def forward(self, x, c=None):
        if c is not None:
            x = torch.cat([x, c], dim=1)
        x = self.net(x)
        mean = self.mean(x)
        log_var = self.log_var(x)
        return mean, log_var


class Decoder(nn.Module):

    def __init__(self, visual_dim=512, semantic_dim=512, latent_dim=512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim + semantic_dim, 2048), nn.ReLU(),
            nn.Linear(2048, visual_dim))
        self.apply(init_weights)

    def forward(self, x):
        out = self.net(x)
        return out


class HashLayer(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, int(in_dim / 2))
        self.fc2 = nn.Linear(int(in_dim / 2), int(in_dim / 2))
        self.fc3 = nn.Linear(int(in_dim / 2), out_dim)
        self.drop = nn.Dropout()

        self.activation = nn.LeakyReLU()
        self.apply(init_weights)

    def forward(self, x):
        for fc in [self.fc1, self.fc2]:
            x = self.activation(fc(x))
            x = self.drop(x)
        x = self.fc3(x)
        return x


def init_weights(m):
    if m.__class__.__name__.find("Linear") != -1:
        m.weight.data.normal_(0.0, 0.02)
        m.bias.data.fill_(0)


class DIGH(nn.Module):
    def __init__(self, embed_dims, visual_dim=512, semantic_dim=512):
        super().__init__()

        self.visual_dim = visual_dim
        self.semantic_dim = semantic_dim
        self.encoder = Encoder(visual_dim=visual_dim, semantic_dim=semantic_dim)
        self.decoder = Decoder(visual_dim=visual_dim, semantic_dim=semantic_dim)


        self.semantic_projector = (
            nn.Identity()
            if semantic_dim == visual_dim
            else nn.Linear(semantic_dim, visual_dim)
        )
        if isinstance(self.semantic_projector, nn.Linear):
            init_weights(self.semantic_projector)
        self.hash_layer = HashLayer(in_dim=visual_dim, out_dim=embed_dims)

    def project_semantics(self, x):
        return self.semantic_projector(x)

    def forward(self, x):
        x = self.hash_layer(x)
        return x
