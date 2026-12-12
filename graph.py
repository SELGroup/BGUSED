"""Fixed incidence data shared across all training epochs of a block."""

import numpy as np
import torch
import torch.nn.functional as F


class BlockGraph:
    def __init__(self, posts, attrs, edges, weights, device):
        # Match dense assignment for repeated (post, attribute) pairs: last wins.
        vertex = np.concatenate(edges).astype(np.int64, copy=False)
        edge = np.repeat(np.arange(len(edges), dtype=np.int64), list(map(len, edges)))
        weight = np.concatenate(weights).astype(np.float32, copy=False)
        keys = vertex * len(edges) + edge
        _, reverse = np.unique(keys[::-1], return_index=True)
        keep = len(keys) - 1 - reverse
        keep = keep[weight[keep] != 0]
        vertex, edge, weight = vertex[keep], edge[keep], weight[keep]
        self.vertex = torch.as_tensor(vertex, device=device)
        self.edge = torch.as_tensor(edge, device=device)
        self.w = torch.as_tensor(weight[:, None], device=device)

        # Self-loops participate in message passing only.
        mask = edge < attrs
        v, e, w = vertex[mask], edge[mask], weight[mask]
        self.attrs = attrs
        self.positive = torch.as_tensor(v * attrs + e, device=device)
        self.population = posts * attrs - len(v)
        self.nneg = min(len(v), self.population)
        self.boundaries = self.positive - torch.arange(len(v), device=device)
        pos = torch.as_tensor(w, device=device)
        self.labels = torch.cat((torch.ones_like(pos), pos.new_zeros(self.nneg)))
        self.weights = torch.cat((pos, pos.mean().expand(self.nneg))) if len(v) else pos
        self.weight_sum = self.weights.sum() + 1e-12

        degree = np.bincount(e[np.abs(w) > 1e-12], minlength=attrs)
        eligible = degree >= 2
        active = eligible[e]
        v, e, w = v[active], eligible.cumsum()[e[active]] - 1, w[active]
        count = int(eligible.sum())
        indices = torch.as_tensor(np.stack((e, v)), device=device)
        values = torch.as_tensor(w, device=device)
        self.ht = torch.sparse_coo_tensor(indices, values, (count, posts)).coalesce()
        dv = np.bincount(v, weights=w, minlength=posts)
        du = np.bincount(e, weights=w, minlength=count)
        self.dv = torch.as_tensor(dv[:, None], dtype=torch.float32, device=device)
        self.du = torch.as_tensor(du[:, None], dtype=torch.float32, device=device)
        self.volume = self.dv.sum()

    def negatives(self, steps, seed):
        """Sample without replacement per epoch, in bounded batches."""
        rng = np.random.default_rng(seed)
        for start in range(0, steps, 32):
            size = min(32, steps - start)
            ranks = np.stack([rng.choice(self.population, self.nneg, replace=False, shuffle=False)
                              for _ in range(size)])
            ranks = torch.as_tensor(ranks, dtype=torch.long, device=self.positive.device)
            # Skip occupied positions when mapping complement ranks to flat IDs.
            yield from (ranks + torch.searchsorted(self.boundaries, ranks, right=True)).unbind()

    def reconstruction(self, z, he, negative):
        if not self.positive.numel():
            return z.sum() * 0.0
        ids = torch.cat((self.positive, negative))
        distance = torch.norm(z[ids // self.attrs] - he[ids % self.attrs], dim=1)
        losses = F.binary_cross_entropy_with_logits(2.0 - distance, self.labels, reduction="none")
        return (losses * self.weights).sum() / self.weight_sum

    def entropy(self, c):
        if not self.ht.size(0):
            return c.sum() * 0.0
        # Reassociate (C @ C.T) @ dv to avoid the posts-by-posts matrix.
        vc = c.T @ self.dv
        parent = c @ vc
        valid = (self.dv > 0) & (parent > 0)
        ratio = torch.where(valid, self.dv, 1.0) / torch.where(valid, parent, 1.0)
        vertex_loss = -((self.dv / self.volume) * torch.log2(ratio)).sum()

        hc = torch.sparse.mm(self.ht, c)
        hlog = torch.sparse.mm(self.ht, torch.log(c + 1e-12))
        geometric = torch.exp(hlog / (self.du + 1e-12))
        cut = ((1.0 - geometric) * hc).sum(dim=0).unsqueeze(1)
        fraction = torch.where(vc > 0, vc / self.volume, 1.0)
        return vertex_loss - ((cut / self.volume) * torch.log2(fraction)).sum()
