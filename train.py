import torch
import torch.nn.functional as F
from loss import DIGHLoss
from utils import prepare_semantics, s_gen_topk_features, gen_syn_data


def batches(features, labels, batch_size):
    order = torch.randperm(len(labels), device=labels.device)
    for indices in order.split(batch_size):
        yield features[indices], labels[indices]


def train_vae(model, optimizer, criterion, seen_features, seen_labels,
              seen_classes, semantics, neighbors, class_features, config):
    model.train()
    for _ in range(config.vae_passes):
        for features, labels in batches(seen_features, seen_labels, config.batch_size):
            reference = s_gen_topk_features(labels, seen_classes, neighbors, class_features)
            class_indices = (labels[:, None] == seen_classes).nonzero()[:, 1]
            condition = semantics[class_indices]
            mean, log_var = model.encoder(reference, condition)
            z = mean + torch.exp(0.5 * log_var) * torch.randn_like(mean)
            reconstructed = F.normalize(model.decoder(torch.cat([z, condition], dim=1)), dim=-1)
            projected = F.normalize(model.project_semantics(condition), dim=-1)
            alignment = criterion.fwd_con_loss(reconstructed, projected, config.temperature)
            reconstruction = criterion.fwd_rec_loss(reconstructed, features, mean, log_var)
            loss = config.contrastive_weight * alignment + config.reconstruction_weight * reconstruction
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()


def train_hash(model, optimizer, criterion, features, labels, config):
    model.train()
    for _ in range(config.hash_passes):
        for batch_features, batch_labels in batches(features, labels, config.batch_size):
            representations = model(batch_features)
            loss = criterion.fwd_dml_loss(representations, batch_labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()


def train(model, seen_features, seen_labels, seen_classes, unseen_classes,
          seen_semantics, unseen_semantics, config):
    """Inputs: frozen normalized features and integer class labels on one device.
    Semantic rows must follow the supplied class-ID order.
    """
    criterion = DIGHLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate,
                                 weight_decay=config.weight_decay)
    seen_semantics, unseen_semantics, seen_neighbors, unseen_neighbors = prepare_semantics(
        seen_semantics, unseen_semantics)
    class_features = [seen_features[seen_labels == c] for c in seen_classes]
    for _ in range(config.outer_epochs):
        train_vae(model, optimizer, criterion, seen_features, seen_labels,
                  seen_classes, seen_semantics, seen_neighbors, class_features, config)
        model.eval()
        synthetic_features, synthetic_labels = gen_syn_data(
            model, unseen_classes, unseen_neighbors, unseen_semantics,
            class_features, config.synthetic_per_class)
        features = torch.cat([seen_features, synthetic_features])
        labels = torch.cat([seen_labels, synthetic_labels])
        train_hash(model, optimizer, criterion, features, labels, config)
    return model


@torch.no_grad()
def binary_codes(model, features):
    model.eval()
    return model(features).sign()
