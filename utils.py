import torch
import torch.nn.functional as F


@torch.no_grad()
def prepare_semantics(seen_semantics, unseen_semantics, topk=2):
    """Remove the leading singular direction and find semantic neighbors."""
    semantics = torch.cat([seen_semantics, unseen_semantics], dim=0)
    u, _, _ = torch.linalg.svd(semantics)
    projection = u[:, 1:] @ u[:, 1:].T
    semantics = projection @ semantics
    n_seen = len(seen_semantics)
    seen, unseen = semantics[:n_seen], semantics[n_seen:]
    similarity = F.cosine_similarity(seen[:, None], seen[None, :], dim=2)

    seen_neighbors = similarity.topk(topk + 1, dim=1).indices[:, 1:]
    similarity = F.cosine_similarity(unseen[:, None], seen[None, :], dim=2)
    unseen_neighbors = similarity.topk(topk, dim=1).indices
    return seen, unseen, seen_neighbors, unseen_neighbors


def s_gen_topk_features(labels, s_classes, s_topk_idx_mat, s_idx2feas, weights=None):
    if weights is None:
        weights = [0.8, 0.2]

    batch_mixed_feas = []
    for i in (labels.unsqueeze(1) == s_classes).nonzero()[:, 1]:
        mixed_feas = 0

        for x, w in enumerate(weights):
            topx_idx = s_topk_idx_mat[i][x]
            topx_feas = s_idx2feas[topx_idx]
            random_idx = torch.randint(0, topx_feas.size(0), (1,))
            mixed_feas += w * topx_feas[random_idx]
        batch_mixed_feas.append(mixed_feas)
    return torch.cat(batch_mixed_feas)


def u_gen_topk_features(u_topk_idxes, s_idx2feas, syn_num, weights=None):
    if weights is None:
        weights = [0.8, 0.2]

    mixed_feas = 0
    for i, w in enumerate(weights):
        topx_feas = s_idx2feas[u_topk_idxes[i]]
        n_samples = topx_feas.size(0)
        remainder = syn_num % n_samples
        feas = topx_feas.repeat(syn_num // n_samples, 1)
        if remainder != 0:
            random_idxes = torch.randint(0, topx_feas.size(0), (remainder,))
            extra_feas = topx_feas[random_idxes]
            feas = torch.cat([feas, extra_feas])
        mixed_feas += w * feas
    return mixed_feas


def gen_syn_data(net, u_classes, u_topk_idx_mat, u_txt_embs, s_idx2feas, syn_num):
    syn_f, syn_l = [], []
    for i, l in enumerate(u_classes):
        txt_feas = u_txt_embs[i].repeat(syn_num, 1)


        img_feas = u_gen_topk_features(u_topk_idx_mat[i], s_idx2feas, syn_num)

        with torch.no_grad():

            mean, log_var = net.encoder(img_feas, txt_feas)
            std = torch.exp(0.5 * log_var)
            noise = torch.randn(mean.shape, device=mean.device)
            z = std * noise + mean

            syn_feas = net.decoder(torch.cat((z, txt_feas), dim=1))
            syn_feas = syn_feas / syn_feas.norm(dim=-1, keepdim=True)
        syn_f.append(syn_feas)
        syn_l.append(l.repeat(syn_num))
    syn_f = torch.cat(syn_f)
    syn_l = torch.cat(syn_l)
    return syn_f, syn_l
