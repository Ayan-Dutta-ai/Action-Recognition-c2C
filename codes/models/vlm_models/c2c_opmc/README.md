# C2C-OPMC — Pipeline, Losses, Shape Walk-through

VLM variant selected by `method: c2c_opmc` (vanilla) or `method: c2c_opmc_enhanced`.
Both share the same model (`CustomCLIPOPMC`) and differ only in the training-loss
recipe used in `train_models.py`.

- Model code: [model.py](model.py)
- Build entry: [`build_model`](model.py) (freezes CLIP, enables prompt / adapter / C2C heads)
- Vanilla training: `c2c_opmc` in [train_models.py](../../../train_models.py)
- Enhanced training: `c2c_opmc_enhanced` in [train_models.py](../../../train_models.py)
- Configs: [c2c_opmc.yml](../../../config/c2c_vlm/c2c_opmc.yml),
  [c2c_opmc_enhanced.yml](../../../config/c2c_vlm/c2c_opmc_enhanced.yml)

`proto_bank.py` is retained for compatibility but is **not used by the current
model or training recipe** — ClusPro / MCR² never converged on this dataset and
were replaced by text-anchored InfoNCE with a feature queue.

---

## 1. Notation used in the walk-through

Worked example with deliberately small numbers so shapes are easy to track:

| Symbol  | Meaning                           | Value used below |
|---------|-----------------------------------|------------------|
| `B`     | batch size                        | 2                |
| `T`     | frames per clip (`num_frames`)    | 8                |
| `C_in`  | CLIP image token dim (`feat_dim`) | 512              |
| `D`     | embedding dim (`emb_dim`)         | 300              |
| `n_v`   | number of verb classes            | 3                |
| `n_o`   | number of object classes          | 4                |
| `P`     | number of train pairs             | 5                |
| `Q`     | text queue size                   | 4096             |

`n_v * n_o = 12` is the full pair grid; `P = 5` of those are in the seen split.

---

## 2. Forward pipeline

High-level flow for one batch `video` of shape `(B, T, 3, H, W) = (2, 8, 3, 224, 224)`:

```
video (2, 8, 3, 224, 224)
 │
 ├─► VideoEncoder (AIM + CLIP visual proj)
 │      │
 │      ▼
 │   video_features (B, C_in, T) = (2, 512, 8)           # per-frame feats
 │
 ├─► TextEncoder(verb_prompts)   ─► c2c_text_v ─► verb_text_features (n_v, D) = (3, 300)
 └─► TextEncoder(obj_prompts)    ─► c2c_text_o ─► obj_text_features  (n_o, D) = (4, 300)

video_features (2, 512, 8)
 │
 ├─► mean over T   ─► static_feat_pre (2, 512) ─► c2c_OE1 (MLP) ─► static_feat (2, 300)
 └─► c2c_VE1 (Conv1d MLP over T) ─► (2, 300, 8) ─► mean T ─► dynamic_feat (2, 300)

(static_feat, dynamic_feat) ─► concat (2, 600) ─► Cayley basis U (600, 600)
                                                     │
                                        split U into [:, :300] / [:, 300:]
                                                     ▼
                                    o_feat (2, 300)  ,  v_feat (2, 300)

o_feat ⟶ cos-sim(obj_text)  ⟶ obj_logits  (B, n_o)   = (2, 4)
v_feat ⟶ cos-sim(verb_text) ⟶ verb_logits (B, n_v)   = (2, 3)

condition_module(v_feat, o_feat, verb_text, obj_text)
     ⟶  p_v_con_o : (B, n_v, n_o) = (2, 3, 4)     # P(v | o)-style scores
     ⟶  p_o_con_v : (B, n_v, n_o) = (2, 3, 4)     # P(o | v)-style scores

p_pair_cond_v = p_o_con_v * verb_logits.unsqueeze(-1)           # (2, 3, 4)
p_pair_cond_o = p_v_con_o * obj_logits.unsqueeze(1)             # (2, 3, 4)
p_pair_indep  = verb_logits.unsqueeze(-1) * obj_logits.unsqueeze(1)  # (2, 3, 4)

α = sigmoid(c2c_composition_alpha)              # learnable scalar in (0, 1)
p_pair_v = α * p_pair_cond_v + (1 − α) * p_pair_indep           # (2, 3, 4)
p_pair_o = α * p_pair_cond_o + (1 − α) * p_pair_indep           # (2, 3, 4)
```

Shapes returned in **training**:

```
verb_logits         (B, n_v)         = (2, 3)
obj_logits          (B, n_o)         = (2, 4)
p_pair_v            (B, n_v, n_o)    = (2, 3, 4)
p_pair_o            (B, n_v, n_o)    = (2, 3, 4)
video_features      (B, C_in, T)     = (2, 512, 8)
v_feat              (B, D)           = (2, 300)
o_feat              (B, D)           = (2, 300)
p_v_con_o           (B, n_v, n_o)    = (2, 3, 4)
p_o_con_v           (B, n_v, n_o)    = (2, 3, 4)
verb_text_norm      (n_v, D)         = (3, 300)
obj_text_norm       (n_o, D)         = (4, 300)
```

Shapes returned in **inference** (given `pairs = (P_eval, 2)`):

```
pair_logits         (B, P_eval)      = e.g. (2, 12) in open-world
```

The inference branch also supports optional `feasibility_beta`-based CGE
calibration: it adds `β · cos(verb_text, obj_text)[v, o]` to the pair logit.
Default `β = 0` → disabled, identical to the un-calibrated baseline.

---

## 3. Tensor walk-through with dummy matrices

All numbers below are illustrative — the point is the arithmetic, not the
values — but they are internally consistent.

### 3.1 Text branch

Verb prompts produce `verb_text_features (n_v, D)`. Normalize along `D`:

```
verb_text_norm (3, 300):   each row is a unit vector
  row 0 → verb "open"   (e.g. [ 0.04, -0.11,  ..., 0.06])
  row 1 → verb "close"
  row 2 → verb "push"
```

Same for `obj_text_norm (4, 300)` over `{mug, laptop, box, door}`.

### 3.2 Video branch

After `VideoEncoder`:

```
video_features (2, 512, 8)
```

Temporal pool + MLP → `static_feat (2, 300)` (per-clip object content).
Temporal Conv1d + pool → `dynamic_feat (2, 300)` (per-clip motion).

### 3.3 Cayley orthogonal split

`c2c_A_raw (600, 600)` is a free parameter. We skew-symmetrize:

```
A_skew = (A - Aᵀ) / 2
U      = (I - A_skew) (I + A_skew)⁻¹      # Cayley map; U is orthogonal
```

`U (600, 600)` is split into two half-columns:

```
basis_obj  = U[:, :300]      # (600, 300)
basis_verb = U[:, 300:]      # (600, 300)
```

With `feat_joint = [static_feat ; dynamic_feat] (2, 600)`:

```
o_feat = feat_joint @ basis_obj   ⟶ (2, 300)
v_feat = feat_joint @ basis_verb  ⟶ (2, 300)
```

`basis_obj ⟂ basis_verb` because the columns of `U` are orthonormal — this
disentangles the object and verb subspaces by construction.

Concrete shape check:
```
feat_joint @ basis_obj  =  (2, 600) @ (600, 300)  →  (2, 300)  ✓
```

### 3.4 Component logits

```
verb_logits = v_feat_normed @ verb_text_normᵀ         # (2, 300) @ (300, 3) = (2, 3)
obj_logits  = o_feat_normed @ obj_text_normᵀ          # (2, 300) @ (300, 4) = (2, 4)

verb_logits = 0.5 * verb_logits + 0.5    # rescale to [0, 1]
obj_logits  = 0.5 * obj_logits  + 0.5
```

Example:
```
verb_logits (2, 3):
  clip 0 → [0.82, 0.31, 0.47]      # most likely "open"
  clip 1 → [0.19, 0.75, 0.28]      # most likely "close"
obj_logits (2, 4):
  clip 0 → [0.12, 0.08, 0.65, 0.21]  # most likely "box"
  clip 1 → [0.70, 0.05, 0.09, 0.18]  # most likely "mug"
```

### 3.5 Conditional module

For each sample, build a gating score over the other primitive using
a lightweight cross-MLP:

```
f_v_e_o  = c2c_f_v_e_o_com( concat( v_feat (2,1,300).repeat(_, n_o, _),
                                     obj_text (1,4,300).repeat(B, _, _) ) )
              # (2, n_o, 300)  after view
f_v_e_o_norm = normalize(f_v_e_o, dim=-1)

p_v_con_o = f_v_e_o_norm @ verb_text_normᵀ        # (2, n_o, n_v)
p_v_con_o = transpose ⟶ (B, n_v, n_o) = (2, 3, 4)
p_v_con_o = 0.5 * p_v_con_o + 0.5
```

`p_o_con_v` is built symmetrically. Intuition: `p_o_con_v[b, v, o]` is "given
video b and verb v, how well does object o match".

### 3.6 Composition prediction — the `α` blend

Three pair-score tensors, all `(B, n_v, n_o) = (2, 3, 4)`:

```
cond_v_term = p_o_con_v * verb_logits.unsqueeze(-1)    # verb-anchored
cond_o_term = p_v_con_o * obj_logits.unsqueeze(1)      # object-anchored
indep_term  = verb_logits.unsqueeze(-1) * obj_logits.unsqueeze(1)
```

`α = sigmoid(c2c_composition_alpha)` — a single learned scalar initialised
at 0 (sigmoid ≈ 0.5, equal blend):

```
p_pair_v = α * cond_v_term + (1 − α) * indep_term      # (2, 3, 4)
p_pair_o = α * cond_o_term + (1 − α) * indep_term      # (2, 3, 4)
```

At eval time we use `p_pair_v + p_pair_o` for scoring (or optionally a
linear `alpha * p_pair_o + (1-alpha) * p_pair_v` if an eval alpha is passed).

**Why two paths?**
- Conditional (`cond_v_term`, `cond_o_term`) fits seen pairs tightly but
  memorizes the joint distribution → poor on unseen pairs.
- Independent (`indep_term = verb_logits ⊗ obj_logits`) never learns a joint
  distribution → generalizes to unseen pairs.
- `α` lets the optimizer pick the best blend per dataset/epoch.

### 3.7 Text-anchored InfoNCE queue

Per modality (example: verb), the model keeps a FIFO queue:

```
verb_feat_queue.queue  (Q, D) = (4096, 300)    # past video v_feats, L2-normed
verb_feat_queue.labels (Q,)                     # their class ids (-1 = empty slot)
```

For a batch of `v_feat_normed (B, D) = (2, 300)` with labels `batch_verb (B,) = [0, 1]`:

```
text_logits  = v_feat_normed @ verb_text_normᵀ     # (2, 3)    — positive set
queue_logits = v_feat_normed @ queue.t()           # (2, 4096) — negatives

same_class_mask = batch_verb.unsqueeze(1) == queue.labels.unsqueeze(0)   # (2, 4096)
queue_logits[same_class | uninitialized] = −1e4   # mask positives / unused slots

all_logits = cat([text_logits, queue_logits], dim=1) / τ   # (2, 3 + 4096)
loss_verb_nce = CE(all_logits, batch_verb)
```

Intuition: each clip has to pick its own verb-text anchor out of 3 text
candidates plus thousands of past-batch "hard negative" video features, while
same-class queue entries are masked so they never act as negatives.

Then we **enqueue** the current batch into the queue for future batches.

---

## 4. Losses

Define once (used by both recipes):

```
loss_verb = CE(verb_logits * cosine_scale, batch_verb)       # (2, 3)
loss_obj  = CE(obj_logits  * cosine_scale, batch_obj)        # (2, 4)

# Composition CE — only over seen train-pair columns
pred_com_train = (p_pair_v + p_pair_o)[:, train_v_inds, train_o_inds]   # (B, P)
loss_com = CE(pred_com_train * cosine_scale, batch_target)
```

### 4.1 Vanilla (`c2c_opmc`)

Config: [c2c_opmc.yml](../../../config/c2c_vlm/c2c_opmc.yml)

```
L = loss_com
  + λ_components * (loss_verb + loss_obj)             # λ = 0.2
  + λ_text_nce   *  loss_text_contrastive             # λ = 0.1
```

Where `loss_text_contrastive = loss_verb_nce + loss_obj_nce` from
§3.7, computed only in the non-cutmix branch (labels must be clean).

`cutmix_prob = 0.0` in the vanilla config → cutmix branch never triggers.

EMA (`ema_decay = 0.999`) maintains shadow weights for evaluation; TTA
(horizontal flip) is enabled at test time.

### 4.2 Enhanced (`c2c_opmc_enhanced`)

Config: [c2c_opmc_enhanced.yml](../../../config/c2c_vlm/c2c_opmc_enhanced.yml)

Adds four regularizers on top of the vanilla recipe. `cutmix_prob = 0.3`.

```
L = loss_com
  + λ_components * (loss_verb + loss_obj)             # λ = 0.2
  + λ_text_nce   *  loss_text_contrastive             # λ = 0.1
  + λ_hsic       *  loss_hsic                         # λ = 0.1
  + λ_cond       *  loss_con_train                    # λ = 0.1
  # and, inside the cutmix branch only:
  #   loss_com = loss_com_train + λ_com_all * loss_com_all,  λ = 0.1
```

**CutMix branch.** With `lam ~ Beta(β, β)`, a random patch of clip `a` is
replaced by the same spatial region of clip `b = rand_index[a]`:

```
batch_img[:, :, :, bbx1:bbx2, bby1:bby2] = batch_img[rand_index, ...]
```

Targets become soft-mixed. The component CEs are mixed with `lam`:
```
loss_verb = lam * CE(p_v · s, v_a) + (1 − lam) * CE(p_v · s, v_b)
```

**`loss_com_all` (extended unseen-pair CE).** Flatten the full pair grid:
```
pred_com_all = (p_pair_v + p_pair_o).reshape(B, n_v * n_o)     # (2, 12)
target_all_a_c = target_v_a * n_o + target_o_b                  # verb_a × obj_b
target_all_a_d = target_v_b * n_o + target_o_a                  # verb_b × obj_a
loss_com_all = CE(pred_com_all · s, target_all_a_c)
             + CE(pred_com_all · s, target_all_a_d)
```
This trains directly against **synthetic unseen (verb_a, obj_b)** combinations
invented by the cutmix permutation — expanding the composition space the model
is exposed to during training.

**HSIC.** Three terms, using `hsic_normalized_cca` from `utils/hsic.py`:
```
vid_pool = video_features.mean(-1)                              # (B, C_in)
loss_hsic_v  = HSIC(vid_pool, v_feat) − HSIC(v_feat, verb_y_onehot.float())
loss_hsic_o  = HSIC(vid_pool, o_feat) − HSIC(o_feat, obj_y_onehot.float())
loss_hsic_vo = HSIC(v_feat[:, :D/2], o_feat[:, :D/2])
loss_hsic    = loss_hsic_v + loss_hsic_o + loss_hsic_vo
```
In words: `v_feat` should depend on the **verb label**, not on generic video
residual; same for `o_feat` and object; and the first halves of `v_feat` / `o_feat`
should be linearly de-correlated from each other.

**Conditional CE.** Non-cutmix branch only. Empirical tables
`v_o_on_v (n_v, n_o)`, `v_o_on_o (n_v, n_o)` are computed once from the train
split (row-normalized / column-normalized P(o|v), P(v|o)):
```
p_o_con_v_mean = p_o_con_v.mean(0)            # (n_v, n_o) = (3, 4)
p_v_con_o_mean = p_v_con_o.mean(0)            # (n_v, n_o) = (3, 4)
loss_on_v = CE(p_o_con_v_mean,                 v_o_on_v)
loss_on_o = CE(p_v_con_o_mean.permute(1, 0),   v_o_on_o.permute(1, 0))
loss_con_train = loss_on_o + loss_on_v
```
This pins batch-averaged conditional scores to the data's real conditional
distributions.

---

## 5. Vanilla vs Enhanced — side-by-side

| Component                    | Vanilla `c2c_opmc` | Enhanced `c2c_opmc_enhanced` |
|------------------------------|:------------------:|:----------------------------:|
| Component CE (verb, obj)     | ✓                  | ✓                            |
| Composition CE (seen pairs)  | ✓                  | ✓                            |
| Text-anchored InfoNCE + queue| ✓                  | ✓                            |
| Cayley orthogonal projection | ✓                  | ✓                            |
| Learnable α blend            | ✓                  | ✓                            |
| EMA + TTA at eval            | ✓                  | ✓                            |
| CutMix + soft-mixed CE       | ✗                  | ✓ (`cutmix_prob = 0.3`)      |
| `loss_com_all` (unseen grid) | ✗                  | ✓                            |
| HSIC (v/o/vo)                | ✗                  | ✓                            |
| Conditional CE vs P(o\|v)    | ✗                  | ✓                            |

---

## 6. Run

From `ZSCAR_C2C_2026/codes`:

```bash
# Vanilla
python train.py --config config/c2c_vlm/c2c_opmc.yml

# Enhanced
python train.py --config config/c2c_vlm/c2c_opmc_enhanced.yml
```

Checkpoints and `log.txt` land under `save_path` from the yaml. Each run
auto-increments (`save_path/0`, `save_path/1`, …) so prior runs are never
overwritten.
