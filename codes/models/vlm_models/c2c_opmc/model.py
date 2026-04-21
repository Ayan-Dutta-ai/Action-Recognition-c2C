import torch
import torch.nn as nn
import torch.nn.functional as F

from clip import clip
from einops import rearrange

from models.vlm_models.text_learner import get_text_learner


class MLP(nn.Module):
    def __init__(self, inp_dim, out_dim, num_layers=1, relu=True, bias=True, dropout=False, norm=False, layers=[]):
        super().__init__()
        mod = []
        incoming = inp_dim
        for layer_ind in range(num_layers - 1):
            outgoing = incoming if len(layers) == 0 else layers[layer_ind]
            mod.append(nn.Linear(incoming, outgoing, bias=bias))
            incoming = outgoing
            if norm:
                mod.append(nn.LayerNorm(outgoing))
            mod.append(nn.ReLU(inplace=True))
            if dropout:
                mod.append(nn.Dropout(p=0.5))
        mod.append(nn.Linear(incoming, out_dim, bias=bias))
        if relu:
            mod.append(nn.ReLU(inplace=True))
        self.mod = nn.Sequential(*mod)

    def forward(self, x):
        return self.mod(x)


class MLP_ST(nn.Module):
    def __init__(self, inp_dim, out_dim, num_layers=1, relu=True, bias=True, dropout=False, norm=False, layers=[]):
        super().__init__()
        mod = []
        incoming = inp_dim
        for layer_ind in range(num_layers - 1):
            outgoing = incoming if len(layers) == 0 else layers[layer_ind]
            mod.append(nn.Conv1d(incoming, outgoing, kernel_size=3, bias=bias, padding=1))
            incoming = outgoing
            if norm:
                mod.append(nn.LayerNorm(outgoing))
            mod.append(nn.ReLU(inplace=True))
            if dropout:
                mod.append(nn.Dropout(p=0.5))
        mod.append(nn.Conv1d(incoming, out_dim, kernel_size=3, bias=bias, padding=1))
        if relu:
            mod.append(nn.ReLU(inplace=True))
        self.mod = nn.Sequential(*mod)

    def forward(self, x):
        for layer in self.mod:
            if isinstance(layer, nn.LayerNorm):
                x = x.transpose(1, 2)
                x = layer(x)
                x = x.transpose(1, 2)
            else:
                x = layer(x)
        return x


class TextEncoder(nn.Module):
    def __init__(self, cfg, clip_model):
        super().__init__()
        self.transformer = clip_model.transformer
        self.ln_final = clip_model.ln_final
        self.text_projection = clip_model.text_projection
        for block in self.transformer.resblocks:
            block.attn_mask = block.attn_mask[:cfg.ctx_length, :cfg.ctx_length]

    def forward(self, x, tokenized_prompts):
        x = x.permute(1, 0, 2)
        x = self.transformer(x)
        x = x.permute(1, 0, 2)
        x = self.ln_final(x)
        x = x[torch.arange(x.shape[0], device=x.device), tokenized_prompts.argmax(dim=-1)] @ self.text_projection
        return x


class VideoEncoder(nn.Module):
    def __init__(self, cfg, clip_model):
        super().__init__()
        from models.vlm_models.AIM import get_aim

        self.visual = get_aim(cfg)
        self.clip_proj = clip_model.visual.proj
        self.num_frames = cfg.num_frames

    def forward(self, x):
        out = self.visual(x)
        if self.clip_proj is not None:
            out = out @ self.clip_proj
        return rearrange(out, "(b t) d -> b d t", t=self.num_frames)


class FeatureQueue(nn.Module):
    """FIFO queue of L2-normalized features + their class labels.

    Used as a bank of past-batch hard negatives for text-anchored InfoNCE.
    Queue is class-aware: same-class entries are masked out of the negative
    set so the queue contributes hard negatives only.
    """

    def __init__(self, dim, queue_size=4096):
        super().__init__()
        self.queue_size = int(queue_size)
        self.register_buffer("queue", F.normalize(torch.randn(self.queue_size, dim), dim=-1))
        self.register_buffer("labels", torch.full((self.queue_size,), -1, dtype=torch.long))
        self.register_buffer("ptr", torch.zeros(1, dtype=torch.long))

    @torch.no_grad()
    def enqueue(self, feats, labels):
        feats = feats.detach()
        labels = labels.detach()
        n = feats.shape[0]
        if n == 0:
            return
        ptr = int(self.ptr.item())
        end = ptr + n
        if end <= self.queue_size:
            self.queue[ptr:end] = feats
            self.labels[ptr:end] = labels
        else:
            first = self.queue_size - ptr
            self.queue[ptr:] = feats[:first]
            self.labels[ptr:] = labels[:first]
            rem = n - first
            self.queue[:rem] = feats[first:]
            self.labels[:rem] = labels[first:]
        self.ptr[0] = end % self.queue_size


class CustomCLIPOPMC(nn.Module):
    def __init__(self, cfg, train_dataset, clip_model):
        super().__init__()
        self.cfg = cfg
        self.num_verbs = len(train_dataset.attrs)
        self.num_objs = len(train_dataset.objs)

        self.verb_prompt_learner = get_text_learner(cfg, train_dataset, clip_model, "verb")
        self.verb_tokenized_prompts = self.verb_prompt_learner.token_ids
        self.obj_prompt_learner = get_text_learner(cfg, train_dataset, clip_model, "object")
        self.obj_tokenized_prompts = self.obj_prompt_learner.token_ids

        self.text_encoder = TextEncoder(cfg, clip_model)
        self.video_encoder = VideoEncoder(cfg, clip_model)
        self.logit_scale = clip_model.logit_scale

        try:
            fc_emb = cfg.fc_emb.split(",")
        except Exception:
            fc_emb = [cfg.fc_emb]
        layers = [int(item) for item in fc_emb]

        feat_dim = int(cfg.feat_dim)
        emb_dim = int(cfg.emb_dim)

        self.c2c_feat_dim = feat_dim
        self.c2c_emb_dim = emb_dim
        # Joint projection matrix is 2 * emb_dim: first half for object subspace,
        # second half for verb/attribute subspace.
        self.c2c_proj_dim = 2 * emb_dim
        self.c2c_split_dim = emb_dim
        self.c2c_A_raw = nn.Parameter(
            torch.randn(self.c2c_proj_dim, self.c2c_proj_dim) * getattr(cfg, "cayley_init_scale", 0.01)
        )

        # Single branch: OE1/VE1 + Cayley split produces o_feat/v_feat used for
        # both independent logits AND the conditional module.  Removing the
        # separate OE2/VE2 branch so that ClusPro + MCR² losses directly shape
        # the features that feed the final composition prediction.
        self.c2c_OE1 = MLP(feat_dim, emb_dim, relu=cfg.relu, num_layers=cfg.nlayers, dropout=False, norm=True, layers=layers)
        self.c2c_VE1 = MLP_ST(feat_dim, emb_dim, relu=cfg.relu, num_layers=cfg.nlayers, dropout=False, norm=True, layers=layers)

        self.c2c_f_v_e_o_com = nn.Linear(2 * emb_dim, emb_dim, bias=True)
        self.c2c_f_o_e_v_com = nn.Linear(2 * emb_dim, emb_dim, bias=True)
        self.c2c_text_v = nn.Linear(feat_dim, emb_dim, bias=True)
        self.c2c_text_o = nn.Linear(feat_dim, emb_dim, bias=True)

        # Learnable scalar (via sigmoid) that blends conditional vs independent
        # composition prediction. Conditional path (p_v_con_o, p_o_con_v) fits seen
        # pairs well but extrapolates poorly to unseen. Independent path
        # (verb_logit * obj_logit) generalizes better since it never trained on the
        # joint pair distribution. Init at 0 (sigmoid → 0.5, equal blend).
        self.c2c_composition_alpha = nn.Parameter(torch.zeros(1))

        # Text-anchored contrastive: feature queues of past video features.
        # Provides extra hard negatives beyond the small text-class set.
        self.text_contrastive_temperature = getattr(cfg, "text_contrastive_temperature", 0.07)
        text_queue_size = getattr(cfg, "text_queue_size", 4096)
        self.verb_feat_queue = FeatureQueue(dim=emb_dim, queue_size=text_queue_size)
        self.obj_feat_queue = FeatureQueue(dim=emb_dim, queue_size=text_queue_size)

    def get_orthogonal_basis(self):
        skew = (self.c2c_A_raw - self.c2c_A_raw.t()) / 2.0
        eye = torch.eye(self.c2c_A_raw.shape[0], device=self.c2c_A_raw.device, dtype=self.c2c_A_raw.dtype)
        # Right-ordered Cayley map from the original design:
        # U = (I - A)(I + A)^(-1)
        return torch.linalg.solve((eye + skew).t(), (eye - skew).t()).t()

    def cayley_project(self, obj_feat_pre, verb_feat_pre):
        # Concatenate object and verb pre-features, then project through
        # a shared orthogonal basis of size (2*emb_dim, 2*emb_dim).
        feat_joint = torch.cat([obj_feat_pre, verb_feat_pre], dim=-1)
        basis = self.get_orthogonal_basis().to(dtype=feat_joint.dtype)

        basis_obj = basis[:, :self.c2c_split_dim]
        basis_verb = basis[:, self.c2c_split_dim:]

        obj_feat = feat_joint @ basis_obj
        verb_feat = feat_joint @ basis_verb
        return obj_feat, verb_feat

    def condition_module(self, v_feat_c, o_feat_c, v_emb, o_emb, n_o, b, c, n_v):
        v_emb_normed = F.normalize(v_emb, dim=1)
        o_emb_normed = F.normalize(o_emb, dim=1)

        f_v_e_o = self.c2c_f_v_e_o_com(
            torch.cat(
                [v_feat_c.unsqueeze(1).repeat(1, n_o, 1), o_emb.unsqueeze(0).repeat(b, 1, 1)],
                dim=-1,
            ).view(-1, c * 2)
        )
        f_v_e_o_norm = F.normalize(f_v_e_o, dim=-1).view(b, n_o, c)

        f_o_e_v = self.c2c_f_o_e_v_com(
            torch.cat(
                [o_feat_c.unsqueeze(1).repeat(1, n_v, 1), v_emb.unsqueeze(0).repeat(b, 1, 1)],
                dim=-1,
            ).view(-1, c * 2)
        )
        f_o_e_v_norm = F.normalize(f_o_e_v, dim=-1).view(b, n_v, c)

        p_v_con_o = torch.einsum("bnc,mc->bnm", f_v_e_o_norm, v_emb_normed) * 0.5 + 0.5
        p_v_con_o = p_v_con_o.permute(0, 2, 1)
        p_o_con_v = torch.einsum("bnc,mc->bnm", f_o_e_v_norm, o_emb_normed) * 0.5 + 0.5
        return p_v_con_o, p_o_con_v

    def text_anchored_contrastive_losses(
        self,
        v_feat_normed,
        batch_verb,
        o_feat_normed,
        batch_obj,
        verb_text_norm,
        obj_text_norm,
    ):
        """CLIP-style InfoNCE: video feature anchored to its class text embedding.

        Negatives = other class text embeddings + queue of past video features
        (with same-class queue entries masked out so they don't act as negatives).
        Replaces ClusPro contrastive entirely — text embeddings are stable,
        well-separated anchors, removing the random-init prototype noise.
        """
        T = self.text_contrastive_temperature

        def _info_nce(feat_normed, labels, text_normed, queue):
            text_logits = feat_normed @ text_normed.t()  # (B, num_classes)
            queue_feats = queue.queue  # (Q, D)
            queue_labels = queue.labels  # (Q,)
            queue_logits = feat_normed @ queue_feats.t()  # (B, Q)
            same_class = labels.unsqueeze(1) == queue_labels.unsqueeze(0)
            uninitialized = queue_labels.unsqueeze(0).expand_as(queue_logits) < 0
            queue_logits = queue_logits.masked_fill(same_class | uninitialized, -1e4)
            all_logits = torch.cat([text_logits, queue_logits], dim=1) / T
            return F.cross_entropy(all_logits, labels)

        loss_verb_nce = _info_nce(v_feat_normed, batch_verb, verb_text_norm, self.verb_feat_queue)
        loss_obj_nce = _info_nce(o_feat_normed, batch_obj, obj_text_norm, self.obj_feat_queue)

        # Enqueue current batch features after computing loss.
        self.verb_feat_queue.enqueue(v_feat_normed, batch_verb)
        self.obj_feat_queue.enqueue(o_feat_normed, batch_obj)

        return loss_verb_nce + loss_obj_nce

    def forward(self, video, pairs=None, alpha=None):
        verb_prompts = self.verb_prompt_learner()
        verb_text_features = self.text_encoder(verb_prompts, self.verb_tokenized_prompts)
        verb_text_features = self.c2c_text_v(verb_text_features)

        obj_prompts = self.obj_prompt_learner()
        obj_text_features = self.text_encoder(obj_prompts, self.obj_tokenized_prompts)
        obj_text_features = self.c2c_text_o(obj_text_features)

        video_features = self.video_encoder(video)

        static_feat = video_features.mean(dim=-1)
        dynamic_feat = self.c2c_VE1(video_features).mean(dim=-1)
        static_feat = self.c2c_OE1(static_feat)
        o_feat, v_feat = self.cayley_project(static_feat, dynamic_feat)
        o_feat_normed = F.normalize(o_feat, dim=1)
        v_feat_normed = F.normalize(v_feat, dim=1)

        # Keep C2C cosine logits for CE losses; ClusPro-style losses are added
        # through the auxiliary queue/prototype branch.
        verb_text_features_norm = F.normalize(verb_text_features, dim=-1)
        obj_text_features_norm = F.normalize(obj_text_features, dim=-1)
        verb_logits = v_feat_normed @ verb_text_features_norm.t()
        obj_logits = o_feat_normed @ obj_text_features_norm.t()
        verb_logits = verb_logits * 0.5 + 0.5
        obj_logits = obj_logits * 0.5 + 0.5

        b = video_features.shape[0]
        c = verb_text_features.shape[-1]
        n_v = verb_logits.shape[-1]
        n_o = obj_logits.shape[-1]

        # Reuse Branch-1 features for the conditional module so every loss
        # (component CE, ClusPro contrastive, MCR²) shapes the same representation
        # that drives the final composition prediction.
        p_v_con_o, p_o_con_v = self.condition_module(
            v_feat,
            o_feat,
            verb_text_features,
            obj_text_features,
            n_o,
            b,
            c,
            n_v,
        )
        p_pair_o = p_v_con_o * obj_logits.unsqueeze(1)
        p_pair_v = p_o_con_v * verb_logits.unsqueeze(-1)

        # Independent path: pure product of independent verb and object scores.
        # No conditional reweighting => no joint-pair memorization => generalizes
        # better to unseen (verb, obj) compositions at test time.
        # Shape: (B, n_v, n_o) — same as p_pair_v / p_pair_o.
        p_pair_indep = verb_logits.unsqueeze(-1) * obj_logits.unsqueeze(1)

        # Blend: alpha * conditional + (1 - alpha) * independent.
        # The conditional path is split across p_pair_v + p_pair_o; we distribute
        # the independent term equally so the SUM (p_pair_v + p_pair_o) reconstructs
        #   alpha * (cond_v + cond_o) + (1 - alpha) * 2 * indep
        # Downstream code that uses (p_pair_v + p_pair_o) keeps working unchanged.
        comp_alpha = torch.sigmoid(self.c2c_composition_alpha)
        p_pair_v = comp_alpha * p_pair_v + (1.0 - comp_alpha) * p_pair_indep
        p_pair_o = comp_alpha * p_pair_o + (1.0 - comp_alpha) * p_pair_indep

        if self.training:
            return (
                verb_logits, obj_logits, p_pair_v, p_pair_o,
                video_features, v_feat, o_feat, p_v_con_o, p_o_con_v,
                verb_text_features_norm, obj_text_features_norm,
            )

        verb_idx, obj_idx = pairs[:, 0], pairs[:, 1]
        pair_o_logits = p_pair_o[:, verb_idx, obj_idx]
        pair_v_logits = p_pair_v[:, verb_idx, obj_idx]

        # CGE-style feasibility calibration (Naeem CVPR'21): bias pair logits by
        # cosine similarity between verb-text and object-text embeddings. Pairs
        # whose primitives are semantically compatible in CLIP text space get a
        # small boost — helps unseen-pair ranking. Gated by cfg.feasibility_beta
        # (default 0.0 → disabled, so baseline c2c_opmc is unchanged).
        feas_beta = float(getattr(self.cfg, "feasibility_beta", 0.0))
        if feas_beta > 0.0:
            feasibility = verb_text_features_norm @ obj_text_features_norm.t()
            feas_for_pair = feasibility[verb_idx, obj_idx]
            feas_bias = feas_beta * feas_for_pair.unsqueeze(0)
            pair_o_logits = pair_o_logits + feas_bias
            pair_v_logits = pair_v_logits + feas_bias

        if alpha is None:
            return pair_o_logits + pair_v_logits
        return alpha * pair_o_logits + (1 - alpha) * pair_v_logits


def load_clip_to_cpu(cfg):
    backbone_name = cfg.backbone
    url = clip._MODELS[backbone_name]
    model_path = clip._download(url)
    try:
        model = torch.jit.load(model_path, map_location="cpu").eval()
        state_dict = None
    except RuntimeError:
        state_dict = torch.load(model_path, map_location="cpu")
    return clip.build_model(state_dict or model.state_dict())


def build_model(train_dataset, cfg):
    print(f"Loading CLIP (backbone: {cfg.backbone})")
    clip_model = load_clip_to_cpu(cfg)
    clip_model.float()

    print("Building OPMC custom CLIP")
    model = CustomCLIPOPMC(cfg, train_dataset, clip_model)

    print("Turning off gradients in both the image and the text encoder")
    for name, param in model.named_parameters():
        param.requires_grad_(False)
        if "prompt_learner" in name:
            if cfg.learn_input_method != "zero":
                if cfg.learn_input_method == "coop":
                    if "prompt_vectors" in name:
                        param.requires_grad_(True)
                elif cfg.learn_input_method == "csp":
                    if "obj_embedding" in name or "verb_embedding" in name or "comp_embedding" in name:
                        param.requires_grad_(True)
                elif cfg.learn_input_method == "spm":
                    if "prompt_vectors" in name or "obj_embedding" in name or "verb_embedding" in name or "comp_embedding" in name:
                        param.requires_grad_(True)
                else:
                    raise NotImplementedError
        elif "video_encoder" in name:
            if "temporal_embedding" in name or "ln_post" in name or "Adapter" in name or "clip_proj" in name:
                param.requires_grad_(True)
        elif "c2c" in name:
            param.requires_grad_(True)
    return model
