import torch
import torch.nn as nn
import torch.nn.functional as F


@torch.no_grad()
def distributed_sinkhorn(out, sinkhorn_iterations=3, epsilon=0.05):
    # Exact ClusPro-style Sinkhorn + hard Gumbel conversion.
    out = torch.nan_to_num(out.float(), nan=0.0, posinf=0.0, neginf=0.0)
    transport = torch.exp((out / max(epsilon, 1e-6)).clamp(min=-50.0, max=50.0)).t()  # K x B
    B = transport.shape[1]
    K = transport.shape[0]

    transport = transport / transport.sum().clamp_min(1e-12)
    for _ in range(sinkhorn_iterations):
        transport = transport / transport.sum(dim=1, keepdim=True).clamp_min(1e-12)
        transport = transport / max(K, 1)
        transport = transport / transport.sum(dim=0, keepdim=True).clamp_min(1e-12)
        transport = transport / max(B, 1)

    transport = transport * B
    transport = transport.t().contiguous()  # B x K
    transport = torch.nan_to_num(transport, nan=0.0, posinf=0.0, neginf=0.0)
    indices = torch.argmax(transport, dim=1)
    transport = F.gumbel_softmax(transport, tau=0.5, hard=True)
    transport = torch.nan_to_num(transport, nan=0.0, posinf=0.0, neginf=0.0)
    return transport, indices


class ProtoBank(nn.Module):
    def __init__(self, num_classes, K, D, momentum=0.99, queue_len=5):
        super().__init__()
        self.K = K
        self.momentum = momentum
        self.queue_len = queue_len
        self.D = D
        self.num_classes = num_classes
        self.register_buffer(
            "protos",
            F.normalize(torch.randn(num_classes, K, D), dim=-1),
        )
        # ClusPro-style global queue over (class_id, cluster_id) indices.
        # Shape: (num_classes * K, queue_len, D)
        self.register_buffer(
            "queue",
            F.normalize(torch.randn(num_classes * K, queue_len, D), dim=-1),
        )
        # Queue pointer per global cluster index.
        # Shape: (num_classes * K,)
        self.register_buffer(
            "queue_ptr",
            torch.zeros(num_classes * K, dtype=torch.long),
        )

    @torch.no_grad()
    def flatten_protos(self):
        return F.normalize(self.protos, dim=-1).reshape(-1, self.D)

    @torch.no_grad()
    def assign_global_labels(self, features, labels, temperature=0.1, sinkhorn_iterations=3, sinkhorn_epsilon=0.05):
        del temperature  # retained for API compat; effective temp is epsilon inside Sinkhorn.
        feat_n = F.normalize(features.float(), dim=-1)
        feat_n = torch.nan_to_num(feat_n, nan=0.0, posinf=0.0, neginf=0.0)
        unique_labels = torch.unique(labels)
        global_labels = labels.new_zeros(labels.shape[0], dtype=torch.long)
        
        for class_idx in unique_labels:
            class_idx_int = int(class_idx.item())
            class_mask = labels == class_idx
            class_features = feat_n[class_mask]
            if class_features.numel() == 0:
                continue
            class_protos = F.normalize(self.protos[class_idx_int], dim=-1)
            class_protos = torch.nan_to_num(class_protos, nan=0.0, posinf=0.0, neginf=0.0)

            sims = class_features @ class_protos.t()
            # Single temperature: distributed_sinkhorn applies exp(sims / epsilon).
            # Dividing again by safe_temp here would give effective temp = temp * epsilon,
            # collapsing the assignment toward argmax and risking FP32 overflow.
            _, local_indices = distributed_sinkhorn(
                sims.detach(),
                sinkhorn_iterations=sinkhorn_iterations,
                epsilon=sinkhorn_epsilon,
            )
            global_labels[class_mask] = local_indices.long() + (self.K * class_idx_int)

        return global_labels

    @torch.no_grad()
    def enqueue_with_global_labels(self, features, global_labels):
        feat_n = F.normalize(features.float(), dim=-1)
        feat_n = torch.nan_to_num(feat_n, nan=0.0, posinf=0.0, neginf=0.0)
        for sample_idx in range(feat_n.shape[0]):
            global_idx = int(global_labels[sample_idx].item())
            ptr = int(self.queue_ptr[global_idx].item())
            self.queue[global_idx, ptr, :] = feat_n[sample_idx]
            self.queue_ptr[global_idx] = (ptr + 1) % self.queue_len

    @torch.no_grad()
    def update(self, features, labels, temperature=0.1, sinkhorn_iterations=3, sinkhorn_epsilon=0.05):
        del temperature  # retained for API compat; effective temp is epsilon inside Sinkhorn.
        feat_n = F.normalize(features.float(), dim=-1)
        feat_n = torch.nan_to_num(feat_n, nan=0.0, posinf=0.0, neginf=0.0)
        unique_labels = torch.unique(labels)
        global_labels = labels.new_zeros(labels.shape[0], dtype=torch.long)

        for class_idx in unique_labels:
            class_idx_int = int(class_idx.item())
            class_mask = labels == class_idx
            class_features = feat_n[class_mask]
            if class_features.numel() == 0:
                continue
            class_protos = F.normalize(self.protos[class_idx_int], dim=-1)
            class_protos = torch.nan_to_num(class_protos, nan=0.0, posinf=0.0, neginf=0.0)

            sims = class_features @ class_protos.t()
            # Pass raw sims (no extra / safe_temp): distributed_sinkhorn already
            # applies exp(sims / epsilon) internally. See assign_global_labels.
            q, local_indices = distributed_sinkhorn(
                sims.detach(),
                sinkhorn_iterations=sinkhorn_iterations,
                epsilon=sinkhorn_epsilon,
            )
            q = torch.nan_to_num(q, nan=0.0, posinf=0.0, neginf=0.0)

            f = q.t() @ class_features
            f = F.normalize(f, p=2, dim=-1)
            n = torch.sum(q, dim=0)

            updated = class_protos.clone()
            valid = n != 0
            if valid.any():
                updated[valid, :] = class_protos[valid, :] * self.momentum + f[valid, :] * (1 - self.momentum)
            self.protos[class_idx_int] = torch.nan_to_num(
                F.normalize(updated, dim=-1),
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            )

            global_labels[class_mask] = local_indices.long() + (self.K * class_idx_int)

        self.enqueue_with_global_labels(features, global_labels)
        return global_labels


def nearest_proto_score(feat, proto_bank, scale=True):
    feat_n = F.normalize(feat.float(), dim=-1)
    proto_n = F.normalize(proto_bank.float(), dim=-1)
    sims = torch.einsum("bd,ckd->bck", feat_n, proto_n)
    logits, _ = sims.max(dim=-1)
    if scale:
        logits = logits * 0.5 + 0.5
    return logits


def cluspro_center_contrastive_loss(
    feat,
    global_labels,
    primary_bank,
    secondary_bank,
    temperature=0.07,
    primary_queue=None,
    secondary_queue=None,
):
    """Prototype-based contrastive loss with optional rolling-queue negatives.

    Memory layout (in order, so `global_labels` — which index into the first
    block — remain valid):
        [primary_protos ; secondary_protos ; primary_queue ; secondary_queue]

    `primary_bank`  : (C_p, K, D)  — positives live here.
    `secondary_bank`: (C_s, K, D)  — cross-modal negatives.
    `primary_queue` : (C_p*K, Q, D) optional rolling queue of past features
                      for the primary modality. Adds `C_p*K*Q` negatives.
    `secondary_queue`: same shape for secondary modality.
    """
    D = feat.shape[-1]
    feat_n = F.normalize(feat.float(), dim=-1)
    feat_n = torch.nan_to_num(feat_n, nan=0.0, posinf=0.0, neginf=0.0)

    primary = F.normalize(primary_bank.float(), dim=-1).reshape(-1, D)
    secondary = F.normalize(secondary_bank.float(), dim=-1).reshape(-1, D)
    primary = torch.nan_to_num(primary, nan=0.0, posinf=0.0, neginf=0.0)
    secondary = torch.nan_to_num(secondary, nan=0.0, posinf=0.0, neginf=0.0)

    memory_parts = [primary, secondary]
    if primary_queue is not None:
        pq = F.normalize(primary_queue.float(), dim=-1).reshape(-1, D)
        pq = torch.nan_to_num(pq, nan=0.0, posinf=0.0, neginf=0.0)
        memory_parts.append(pq)
    if secondary_queue is not None:
        sq = F.normalize(secondary_queue.float(), dim=-1).reshape(-1, D)
        sq = torch.nan_to_num(sq, nan=0.0, posinf=0.0, neginf=0.0)
        memory_parts.append(sq)

    memory = torch.cat(memory_parts, dim=0).detach()
    memory = torch.nan_to_num(memory, nan=0.0, posinf=0.0, neginf=0.0)
    logits = feat_n @ memory.t()
    logits = torch.nan_to_num(logits, nan=0.0, posinf=50.0, neginf=-50.0)
    logits = logits / max(float(temperature), 1e-6)
    return F.cross_entropy(logits, global_labels.long())


# ---------------------------------------------------------------------------
# Maximal Coding Rate Reduction (MCR²) loss for prototype clusters.
#
# Adapted from:
#   "Zero-Shot Compositional Video Learning with Coding Rate Reduction"
#   (ICCV 2025, Jung et al.)
#   /scratch/rpp/C2Csetup/coding rate reduction/zs-comp-mcr2/modules/resampler.py
#
# The MCR² objective maximises  ΔR = R(Z) - R_c(Z)
#   R(Z)   = expansion rate  = (1/2) log det(I + α Z Z^T)       [all features]
#   R_c(Z) = compression rate = Σ_j (|π_j|/N)(1/2) log det(...) [per-class]
#
# Here we use MODALITY-LEVEL subgroups: all object prototypes form one
# subgroup, all verb prototypes another.  This pushes the verb and object
# prototype manifolds apart (inter-primitive decorrelation) while leaving
# intra-class K-cluster diversity to ClusPro (no per-class compression).
# ---------------------------------------------------------------------------


def _coding_rate(Z, eps=0.1):
    """Log-det coding rate of a set of feature vectors.

    R(Z) = (D / 2) * log det(I + (D / (N * eps)) * Z^T Z)

    Args:
        Z: (N, D) — L2-normalised feature vectors.
        eps: coding precision (smaller = sharper).

    Returns:
        Scalar rate value.
    """
    N, D = Z.shape
    if N == 0:
        return Z.new_tensor(0.0)

    # Compute log-det in float64 for numerical stability.
    Z64 = Z.double()
    alpha = D / max(N * eps, 1e-6)
    cov = alpha * (Z64.t() @ Z64)  # (D, D)
    I = torch.eye(D, device=Z.device, dtype=torch.float64)
    mat = I + cov
    # Small jitter guards against near-singular covariance in early training.
    mat = mat + 1e-6 * I

    if not torch.isfinite(mat).all():
        return Z.new_tensor(0.0)

    sign, logdet = torch.linalg.slogdet(mat)
    if (sign <= 0).item() or (not torch.isfinite(logdet).item()):
        return Z.new_tensor(0.0)

    return (0.5 * logdet).to(dtype=Z.dtype)


def mcr2_loss(
    obj_protos,
    verb_protos,
    eps=0.1,
):
    """MCR² loss with modality-level subgroups (verb vs object).

    Two subgroups only:
        - all object prototypes (num_objs · K_o points)
        - all verb prototypes   (num_verbs · K_v points)

    R_all spreads every prototype apart; R_c compresses within each
    modality.  Net effect: the verb and object prototype manifolds get
    pushed apart, while intra-class K-cluster diversity is left untouched
    (ClusPro's Sinkhorn assignment handles that).

    Args:
        obj_protos:  (num_objs, K_o, D)  — current object prototype bank.
        verb_protos: (num_verbs, K_v, D) — current verb prototype bank.
        eps: coding precision (default 0.1, matching MCR2 repo).

    Returns:
        Scalar loss (= −ΔR).
    """
    D = obj_protos.shape[-1]

    obj_flat = F.normalize(obj_protos.reshape(-1, D).float(), dim=-1)
    verb_flat = F.normalize(verb_protos.reshape(-1, D).float(), dim=-1)

    all_protos = torch.cat([obj_flat, verb_flat], dim=0)
    N = all_protos.shape[0]
    N_obj = obj_flat.shape[0]
    N_verb = verb_flat.shape[0]

    # R(Z): expansion rate over ALL prototypes.
    R_all = _coding_rate(all_protos, eps=eps)

    # R_c(Z): weighted sum of per-modality rates (2 subgroups).
    R_comp = (N_obj / N) * _coding_rate(obj_flat, eps=eps) \
           + (N_verb / N) * _coding_rate(verb_flat, eps=eps)

    # ΔR = R_all − R_comp.  Maximise ΔR ⇒ loss = −ΔR.
    delta_R = R_all - R_comp
    # Margin-bounded: loss is relu(target_margin - delta_R), which goes to 0 once
    # the verb/obj manifolds are separated enough (delta_R >= target_margin).
    # Prevents runaway where the encoder sacrifices semantic content for
    # unbounded orthogonality (observed as train loss → -∞).
    target_margin = 8.0
    loss = F.relu(target_margin - delta_R)
    # Numerical safety — log-det on near-singular covariance can produce NaN/Inf.
    if not torch.isfinite(loss):
        loss = loss.new_tensor(0.0, requires_grad=True)
    return loss
