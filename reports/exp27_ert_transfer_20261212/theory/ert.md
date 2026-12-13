# ERT — Entity–Relation Transport: logic, code và so sánh với baseline

Tài liệu này mô tả đúng nhánh `E27C_10V_ERT` đã chạy ở Exp27 (FOA 20–59). Code trích nguyên văn từ [src/exp/exp27_ert_transfer/](../../../src/exp/exp27_ert_transfer/).

## 0. Tóm tắt

**Bài toán:** tấn công chuyển giao có đích. Tìm nhiễu δ (‖δ‖∞ ≤ 16/255) cộng vào ảnh nguồn `x_s` sao cho VLM chưa biết mô tả `x_s + δ` giống ảnh đích `x_t`.

**Ý tưởng:** ngoài việc kéo đặc trưng toàn cục về đích, ERT yêu cầu **từng vật thể** của ảnh đích có một phần đặc trưng cục bộ tương ứng trong ảnh tấn công, và **các vật thể có quan hệ với nhau** giữ được vị trí tương đối và hướng khác biệt đặc trưng.

**Trạng thái bằng chứng:** ERT tốt hơn cấu hình không có local loss trên encoder held-out (Exp27, H4 PASS). Chưa chứng minh được tốt hơn local OT k-means (H5), chưa chứng minh cải thiện điểm caption (H7), và chưa so có kiểm soát với paper nào. Chi tiết ở mục 7.

## 1. Ký hiệu

| Ký hiệu | Nghĩa |
|---|---|
| `m = 1..3` | Surrogate: CLIP ViT-B/16, CLIP ViT-B/32, LAION CLIP ViT-g/14 (đóng băng) |
| `g_m(x)` | Đặc trưng ảnh toàn cục, chuẩn hóa đơn vị |
| `H_m(x)` | Patch token ở **đầu vào khối transformer cuối** (N token) |
| `t_t, t_s` | Embedding caption đích và nguồn (caption LLaVA độc lập, không phải của VLM được chấm) |
| `E`, `(e, f)` | Danh sách vật thể và cạnh quan hệ lấy từ caption đích |
| `unit(·)` | Chuẩn hóa L2 |

## 2. Sơ đồ

```
MỘT LẦN cho mỗi cặp (không gradient)
  x_t + caption -> đích toàn cục, hướng đẩy khỏi nguồn (OSR)
  x_t + graph   -> node vật thể (định vị kiểu MaskCLIP) + 4 node cảnh + vị trí q_e

MỖI BƯỚC (300 bước)
  10 view của (x_s + δ): đổi độ sáng/màu -> crop ngẫu nhiên
      |-- L_G: kéo đặc trưng toàn cục về đích ----------------> gG
      |-- L_O: đẩy khỏi phần "riêng của nguồn" ----------------> gO
      |-- patch -> Sinkhorn (+ chi phí quan hệ) -> plan T
            L_E + 0.5 L_R --------------------------------------> gL
  g = gG + gO + 0.3 ‖gG+gO‖/‖gL‖ · gL
  δ <- chiếu(δ - sign(g))
```

## 3. Logic và code

### 3.1 Encoder surrogate

ERT lấy token ở đầu vào khối cuối vì token ở đầu ra khối cuối không đi vào đặc trưng CLS đã pooling, nên gradient của chúng theo mục tiêu toàn cục bằng 0.

`surrogates26.py:21-68`

```python
class Surrogate26:
    def __init__(self, base):
        self.base = base
        self.model = base.model
        self.device = base.device
        self.normalizer = base.normalizer

    def encode(self, pixels):
        """pixels: [V, 3, H, W] in 0..255 (differentiable). Returns Encoded(global [V, D], full [V, 1+N, d], patches)."""
        layer = self.model.vision_model.encoder.layers[HOOK_LAYER]
        captured = []

        def hook(module, inputs, output):
            captured.append(output[0] if isinstance(output, tuple) else output)

        handle = layer.register_forward_hook(hook)
        try:
            output = self.model.vision_model(pixel_values=self.normalizer(pixels))
        finally:
            handle.remove()  # removed even when the forward raises
        if len(captured) != 1:
            raise RuntimeError(f'Hook captured {len(captured)} tensors; expected exactly one')
        full = captured[0]
        global_feature = unit(self.model.visual_projection(output.pooler_output))
        return Encoded(global_feature, full, full[:, 1:])

    @torch.no_grad()
    def dense(self, full):
        """MaskCLIP-style dense features from the last block's value path. full: [V, 1+N, d] -> [V, N, D] unit."""
        last = self.model.vision_model.encoder.layers[-1]
        x = last.layer_norm1(full)
        x = last.self_attn.out_proj(last.self_attn.v_proj(x))
        x = self.model.visual_projection(self.model.vision_model.post_layernorm(x))
        return unit(x)[:, 1:]

    @torch.no_grad()
    def text(self, captions):
        """Unit sentence embeddings [n, D] for a list of strings (no truncation; the CLIP limit is enforced)."""
        return self.base.phrases(list(captions))[0]

    @torch.no_grad()
    def single_text(self, caption):
        """Same computation as Exp16's single_text: get_text_features on one caption, then unit."""
        inputs = self.base.tokenizer([caption], padding=True, return_tensors='pt').to(self.device)
        output = self.model.get_text_features(**inputs)
        if hasattr(output, 'pooler_output'):
            output = output.pooler_output
        return unit(output)[0]
```

`dense()` là đặc trưng kiểu MaskCLIP: đi qua nhánh value của khối cuối rồi chiếu vào không gian chung với text, chỉ dùng để **định vị** vật thể trên ảnh đích.

### 3.2 Đích toàn cục và hướng đẩy khỏi nguồn (OSR)

Đích trộn ảnh và caption: `f = unit(0.6·g + 0.4·t)`. Với ảnh đích, mỗi bước lấy trung bình trên 10 crop. Hướng đẩy là phần của đặc trưng nguồn **vuông góc với đích**, để việc đẩy khỏi nguồn không kéo ngược lại đích:

`o_m = unit(s − (s·t̄)·t̄)`, với `s` là đặc trưng trộn của nguồn.

`core.py:18-22`

```python
def orthogonal_source(source, target, epsilon=1e-4):
    source, target = unit(source), unit(target)
    residual = source - (source * target).sum(-1, keepdim=True) * target
    norm = residual.norm(dim=-1, keepdim=True)
    return torch.where(norm > epsilon, residual / norm.clamp_min(epsilon), torch.zeros_like(residual))
```
`attack.py:199-210`

```python
@torch.no_grad()
def target_directions(models, context, target, pair, step):
    """Per-step target and direction, shared by all views (no gradient)."""
    views = target_views(target, pair, step)
    tbar, obar = [], []
    for index, model in enumerate(models):
        features = model.encode(views).global_
        fused = unit(.6 * features + .4 * context['text_target'][index])
        target_vector = unit(fused.mean(0))
        tbar.append(target_vector)
        obar.append(orthogonal_source(context['models'][index]['source_fused'], target_vector, epsilon=1e-4))
    return tbar, obar
```

### 3.3 Cấu trúc đích: vật thể, cảnh, quan hệ

Graph gồm vật thể và cạnh, do AI (Claude) viết tay từ caption LLaVA của ảnh đích, ví dụ `["a dog", "a toothbrush"]`, cạnh `(toothbrush, dog)`. Attack **chỉ dùng việc hai vật thể có nối với nhau**, không dùng nhãn quan hệ ("in the mouth of").

Với mỗi surrogate:

1. Heatmap của vật thể e: `heat = dense·text(e) − dense·text(background)`, chuẩn hóa z-score rồi softmax (τ = 0,5) ra trọng số `w_ie`.
2. Node vật thể: `z_e = unit(Σ_i w_ie·H_i − c)`, vị trí `q_e = Σ_i w_ie·pos_i`. Tâm `c` là trung bình patch của đích và nguồn.
3. Thêm 4 node cảnh (4 góc phần tư) để phần nền cũng được khớp.
4. Khối lượng: 0,6 chia đều cho vật thể, 0,4 chia đều cho 4 node cảnh. **Mỗi vật thể được bảo đảm một phần khối lượng**, kể cả vật nhỏ.

`transport.py:81-102`

```python
def build_structure(tokens_target, tokens_source, dense_target, entity_text, background_text, side, edges):
    """Entity-scene structure from the clean target. tokens_*: [N, d] patch tokens of the full clean images.
    dense_target: [N, D] unit MaskCLIP features. entity_text: [E, D] unit. background_text: [D] unit."""
    pos = patch_positions(side, dtype=tokens_target.dtype, device=tokens_target.device)
    centre = 0.5 * (tokens_target.mean(0) + tokens_source.mean(0))
    heat = dense_target @ entity_text.T - (dense_target @ background_text)[:, None]      # [N, E]
    mean = heat.mean(0, keepdim=True)
    spread = heat.std(0, unbiased=False, keepdim=True).clamp_min(1e-6)
    scores = (heat - mean) / spread                                                      # z-score over patches
    weights = torch.softmax(scores / HEAT_TAU, dim=0)                                    # [N, E]
    entity_count = entity_text.shape[0]
    entity_vectors = unit(weights.T @ tokens_target - centre)                            # [E, d]
    q = weights.T @ pos                                                                  # [E, 2]
    top = pos[:, 0] < 0.5
    left = pos[:, 1] < 0.5
    quadrants = [top & left, top & ~left, ~top & left, ~top & ~left]
    scene_vectors = torch.stack([unit(tokens_target[m].mean(0) - centre) for m in quadrants])
    z = torch.cat([entity_vectors, scene_vectors], dim=0)
    mass = torch.cat([torch.full((entity_count,), ENTITY_MASS / entity_count, dtype=z.dtype, device=z.device),
                      torch.full((4,), SCENE_MASS / 4, dtype=z.dtype, device=z.device)])
    return Structure(centre=centre, z=z, mass=mass, q=q, neighbours=neighbour_lists(entity_count, edges),
                     edges=[tuple(e) for e in edges], entity_count=entity_count, heat=heat, weights=weights)
```

### 3.4 View của ảnh tấn công

10 view = 5 mức độ sáng (0,25; 0,5; 1; 2; 4) × 2, mỗi view thêm gain màu ngẫu nhiên 0,5–1,5, rồi crop ngẫu nhiên 50–90% diện tích. **Phần đổi độ sáng và gain màu lấy từ VIA của IAU-FOA**, không phải đóng góp của ERT.

`attack.py:94-97`

```python
def photo_gains(pair, step):
    """Ten views x three uniform gains. The first five views equal Exp16's draws (same stream, same order)."""
    rng = random.Random(ladder().step_seed(pair, step, 'photo'))
    return [[rng.uniform(.5, 1.5) for _ in range(3)] for _ in range(N_VIEWS)]
```
`attack.py:120-124`

```python
def build_views(source, delta, pair, step):
    """[N_VIEWS, 3, 224, 224]; photo of source + delta first, then the crop, as in Exp16. Depends on pair and step."""
    gains = photo_gains(pair, step)
    rects = adv_rects(pair, step)
    return torch.cat([crop(photo(source + delta, SCALES[v], gains[v]), rects[v]) for v in range(N_VIEWS)], 0)
```

Vị trí patch trong mỗi crop được đổi về tọa độ ảnh đầy đủ (`view_positions`), để quan hệ vị trí so được giữa các view.

### 3.5 Loss toàn cục

`L_G = − Σ_m E_v[ g_m(view_v) · t̄_m ]`
`L_O = (1/3) Σ_m E_v[ g_m(view_v) · o_m ]`

Lưu ý cài đặt: `L_G` cộng qua 3 surrogate còn `L_O` lấy trung bình, nên **trọng số thực của L_O bằng 1/3 của L_G**. Khi viết công thức trong paper cần ghi đúng như vậy.

### 3.6 Transport: ghép patch với node

Với `a_i = unit(H_i − c)`:

- **Chi phí đặc trưng:** `C_ik = 1 − a_i·z_k`, chia cho giá trị trung bình.
- **Sinkhorn** (ε = 0,1; 30 vòng): phía node giữ **chính xác** khối lượng `b_k`. Phía patch được **nới lỏng** (số mũ 0,5/(0,5+0,1) ≈ 0,83), nên patch không phù hợp được phép nhận ít khối lượng.

`transport.py:152-156`

```python
def feature_cost(a, z):
    """C0 = (1 - a z^T) divided by its mean over (patches, nodes) per view. a: [V, N, d], z: [K, d]."""
    raw = 1 - torch.einsum('vnd,kd->vnk', a, z)
    scale = raw.mean(dim=(1, 2), keepdim=True).clamp_min(1e-12)
    return raw / scale
```
`transport.py:159-170`

```python
def sinkhorn(cost, node_mass, patch_exponent, eps=SINKHORN_EPS, iters=SINKHORN_ITERS):
    """Log-domain Sinkhorn on [V, N, K]. Patch marginal 1/N relaxed by patch_exponent (1 = balanced),
    node marginal node_mass [K] exact. The last update is the node side, so column sums equal node_mass."""
    views, patches, nodes = cost.shape
    log_a = -math.log(patches)
    log_b = torch.log(node_mass.clamp_min(1e-300)).to(cost)
    f = torch.zeros(views, patches, dtype=cost.dtype, device=cost.device)
    g = torch.zeros(views, nodes, dtype=cost.dtype, device=cost.device)
    for _ in range(iters):
        f = patch_exponent * eps * (log_a - torch.logsumexp((g[:, None, :] - cost) / eps, dim=2))
        g = eps * (log_b[None, :] - torch.logsumexp((f[:, :, None] - cost) / eps, dim=1))
    return torch.exp((f[:, :, None] + g[:, None, :] - cost) / eps)
```

**Chi phí quan hệ.** Sau lần giải đầu, tính tâm khối `p_f` của phần plan dồn vào mỗi vật thể f. Nếu e nối với f thì e "nên" nằm ở `p_f + (q_e − q_f)`, tức giữ đúng độ lệch vị trí như trong ảnh đích:

`C_rel(i, e) = trung bình_f ‖pos_i − (p_f + q_e − q_f)‖²`

Cộng `0,5·C_rel` vào chi phí và giải lại, lặp 2 vòng. Đây là ghép cấu trúc kiểu lặp: plan hiện tại quyết định chi phí cho plan tiếp theo.

`transport.py:173-190`

```python
def relation_cost(plan, pos, q, neighbours, entity_count):
    """C_rel(i, e) = mean over neighbours f of |pos_i - (p_f + q_e - q_f)|^2, where p_f is the barycentre of
    node f's transported mass. Zero for scene nodes and for entities without neighbours. Normalised per view by
    the mean over entity columns (+1e-6)."""
    views, patches, nodes = plan.shape
    mass = plan.sum(dim=1).clamp_min(1e-12)
    barycentre = torch.einsum('vnk,vnc->vkc', plan, pos) / mass[..., None]
    rel = plan.new_zeros(views, patches, nodes)
    for e in range(entity_count):
        if not neighbours[e]:
            continue
        total = 0.0
        for f in neighbours[e]:
            predicted = barycentre[:, f, :] + (q[e] - q[f])[None, :]
            total = total + ((pos - predicted[:, None, :]) ** 2).sum(-1)
        rel[:, :, e] = total / len(neighbours[e])
    scale = rel[:, :, :entity_count].mean(dim=(1, 2), keepdim=True) + 1e-6
    return rel / scale
```
`transport.py:193-204`

```python
def solve_plan(a, pos, structure, *, patch_exponent, relation, conflict=None):
    """Plan T for one model over V views. relation=False: balanced or relaxed Sinkhorn on C0 (+ conflict).
    relation=True: REL_ROUNDS rounds of relation cost on top of C0 (+ conflict), re-solving each time."""
    base = feature_cost(a, structure.z)
    if conflict is not None:
        base = base + CONFLICT_COST * conflict
    plan = sinkhorn(base, structure.mass, patch_exponent)
    if relation:
        for _ in range(REL_ROUNDS):
            rel = relation_cost(plan, pos, structure.q, structure.neighbours, structure.entity_count)
            plan = sinkhorn(base + REL_COST * rel, structure.mass, patch_exponent)
    return plan
```

### 3.7 Loss cục bộ

Plan `T` được coi là hằng số (không lan truyền gradient qua Sinkhorn).

- **Entity:** `L_E = Σ_ik T_ik·(1 − a_i·z_k)`
- **Relation:** với `ẑ_k = unit(Σ_i T_ik·a_i)`, `L_R = trung bình_(e,f) [ 1 − cos(ẑ_e − ẑ_f, z_e − z_f) ]`. Tức **hướng khác biệt** giữa hai vật thể trong ảnh tấn công phải giống trong ảnh đích.
- `L = L_E + 0,5·L_R`, trung bình trên view và surrogate.

`transport.py:243-245`

```python
def local_energy(a, z, plan):
    """L_E per view = sum_ik T_ik (1 - a_i . z_k). The plan is treated as a constant."""
    return (plan * (1 - torch.einsum('vnd,kd->vnk', a, z))).sum(dim=(1, 2))
```
`transport.py:248-258`

```python
def relation_loss(a, z, plan, edges):
    """L_R per view = mean over edges of 1 - cos(zhat_e - zhat_f, z_e - z_f), zhat_k = unit(sum_i T_ik a_i)."""
    if not edges:
        return a.new_zeros(a.shape[0])
    zhat = F.normalize(torch.einsum('vnk,vnd->vkd', plan, a), dim=-1, eps=1e-12)
    terms = []
    for first, second in edges:
        difference = zhat[:, first] - zhat[:, second]
        reference = (z[first] - z[second]).expand_as(difference)
        terms.append(1 - F.cosine_similarity(difference, reference, dim=-1, eps=1e-8))
    return torch.stack(terms, dim=-1).mean(-1)
```

### 3.8 Trộn gradient và cập nhật

Gradient cục bộ được co giãn để chuẩn của nó luôn bằng 30% gradient toàn cục. Nhờ vậy local không thể lấn át hay bị chìm khi độ lớn hai loss khác nhau.

`attack.py:266-272`

```python
def local_mix(base, pixel_local):
    """g = gG + gO + RHO_LOCAL * ||gG + gO|| / ||gL|| * gL, so the local part has norm RHO_LOCAL * ||gG + gO||.
    A zero local gradient switches the local term off (the update is then gG + gO)."""
    norm_local = float(pixel_local.norm())
    if norm_local <= 0:
        return base
    return base + (T.RHO_LOCAL * float(base.norm()) / norm_local) * pixel_local
```
`attack.py:138-142`

```python
def project_update(source, delta, direction):
    """Exp16 feasible-pixel projection with alpha 1: eps 16 and the valid image domain."""
    lower = torch.maximum(torch.full_like(delta, -EPSILON), -source)
    upper = torch.minimum(torch.full_like(delta, EPSILON), 255 - source)
    return torch.maximum(lower, torch.minimum(upper, delta - direction))
```

Cập nhật: bắt đầu từ δ = 0, bước `sign(g)` kích thước 1/255, không momentum.

### 3.9 Vòng lặp chính (rút gọn từ `attack_pair`)

`attack.py:370-415`

```python
tbar, obar = target_directions(models, context, target, pair, step)
views = build_views(source, delta, pair, step)
x = views.detach().requires_grad_(True)
encoded = [m.encode(x) for m in models]
features = [e.global_ for e in encoded]
loss_g = -sum((f * t).sum(-1).mean() for f, t in zip(features, tbar))
loss_o = sum((f * o).sum(-1).mean() for f, o in zip(features, obar)) / count
inputs = [x] + ([e.full for e in encoded] if kind is not None else [])
grads_g = torch.autograd.grad(loss_g, inputs, retain_graph=True)
grads_o = torch.autograd.grad(loss_o, inputs, retain_graph=True)
grad_x_g, grad_x_o = grads_g[0], grads_o[0]
if not (torch.isfinite(grad_x_g).all() and torch.isfinite(grad_x_o).all()):
    raise FloatingPointError('Nonfinite gradient in the base loss')
h_g = [g[:, 1:].detach() for g in grads_g[1:]] if kind is not None else None
h_o = [g[:, 1:].detach() for g in grads_o[1:]] if kind is not None else None
pixel_g = torch.autograd.grad(views, delta, grad_outputs=grad_x_g, retain_graph=True)[0]
pixel_o = torch.autograd.grad(views, delta, grad_outputs=grad_x_o, retain_graph=True)[0]
base = pixel_g + pixel_o
transport_log = None
local_e = local_r = local_total = None
pixel_l = None
local_scale = 0.0
if kind is not None:
    a_detached = [T.unit(e.patches.detach() - context['models'][i]['entity'].centre)
                  for i, e in enumerate(encoded)]
    plans, nodes, transport_log = transport_for_arm(kind, models, context, a_detached, pair, step, h_g, h_o)
    a_grad = [T.unit(e.patches - node_item.centre) for e, node_item in
              zip(encoded, [context['models'][i]['kmeans' if kind == 'ot' else 'entity']
                            for i in range(count)])]
    e_terms = [T.local_energy(a_grad[i], nodes[i].z, plans[i].detach()).mean() for i in range(count)]
    local_e = sum(e_terms) / count
    if kind == 'ot':
        local_total = local_e
    else:
        r_terms = [T.relation_loss(a_grad[i], nodes[i].z, plans[i].detach(), nodes[i].edges).mean()
                   for i in range(count)]
        local_r = sum(r_terms) / count
        local_total = local_e + T.LAMBDA_REL * local_r
    grad_x_l = torch.autograd.grad(local_total, x, retain_graph=True)[0]
    pixel_l = torch.autograd.grad(views, delta, grad_outputs=grad_x_l, retain_graph=True)[0]
    total = local_mix(base, pixel_l)
    local_scale = T.RHO_LOCAL * float(base.norm()) / float(pixel_l.norm()) if float(pixel_l.norm()) > 0 else 0.0
else:
    total = base
if not torch.isfinite(total).all():
    raise FloatingPointError('Nonfinite update direction')
```

## 4. Siêu tham số

| Tham số | Giá trị |
|---|---|
| ε, α, số bước | 16/255, 1/255, 300 |
| Số view, độ sáng, gain, crop | 10; (0,25; 0,5; 1; 2; 4)×2; U(0,5; 1,5); 0,5–0,9 |
| Trộn ảnh/text | 0,6 / 0,4 |
| Khối lượng vật thể / cảnh | 0,6 / 0,4 |
| τ heatmap, ε Sinkhorn, số vòng | 0,5; 0,1; 30 |
| Nới phía patch, hệ số chi phí quan hệ, số vòng quan hệ | 0,5; 0,5; 2 |
| λ_R, tỷ lệ gradient cục bộ | 0,5; 0,3 |

## 5. So với các paper trong `papers/`

IAU-FOA là bản mở rộng của FOA (cột đầu mô tả cả hai). Nguồn: [IAU-FOA](../../../papers/IAU-FOA_2026.md), [MPCAttack](../../../papers/MPCAttack.md), [PRAF](../../../papers/PRAF-Attack.md), [O-Attack](../../../papers/O-Attack.md), [SPARK](../../../papers/SPARK.md).

| Thành phần | FOA / IAU-FOA | MPCAttack | PRAF | O-Attack | ERT |
|---|---|---|---|---|---|
| Dùng text | Không | Caption InternVL3 trộn vào CLIP | Không | Ngân hàng caption GPT | Caption LLaVA trộn vào đích |
| Đẩy khỏi nguồn | Không | InfoNCE (nguồn là mẫu âm) | Không | Tương phản text đích/nguồn | Hướng nguồn vuông góc với đích |
| Ghép cục bộ | OT giữa cụm k-means | Không | Patch cùng vị trí, giữ 60% giống nhất | Không | Patch ↔ node vật thể và cảnh |
| Node đích lấy từ | Cụm đặc trưng (vô danh) | — | Vị trí patch | — | **Vật thể được gọi tên** trong caption |
| Ràng buộc khối lượng | Cân bằng; IAU nới cả hai phía (phía tấn công theo độ tin cậy) | — | — | — | **Đích cứng**, patch nới cố định |
| Quan hệ, bố cục | Không | Không | Ngầm qua vị trí patch cố định | Không | **Vị trí tương đối + hướng khác biệt giữa vật thể** |
| Tầng đặc trưng | Cuối | Cuối (nhiều loại model) | Nhiều tầng, chọn theo gradient | Nhiều tầng muộn, dropout | Toàn cục: cuối; cục bộ: đầu vào khối cuối |
| Đa dạng hóa | Trọng số surrogate động; IAU thêm VIA | Crop | Độ phân giải tăng dần, crop | Crop, trộn caption, dropout | VIA (mượn) + 10 crop |
| Surrogate | 3 CLIP (FOA); 5 đa mô hình (IAU) | 5 đa mô hình | 5 đa mô hình | Ensemble CLIP | 3 CLIP |
| Cập nhật | Sign-PGD | MI-FGSM (momentum 0,9), khởi tạo ngẫu nhiên | Sign theo bước | Adam | Sign-PGD, khởi tạo 0 |

[SPARK](../../../papers/SPARK.md) giải bài toán khác: huấn luyện mạng sinh điểm khởi tạo cho attack. Nó dùng loss của PRAF và có thể ghép trước ERT, nên không phải đối thủ trực tiếp.

### 5.1 ERT nhắm vào hạn chế nào của từng paper

| Paper | Hạn chế mà ERT nhắm tới | Cái paper đó có mà ERT **thiếu** |
|---|---|---|
| FOA / IAU-FOA | Cụm k-means không biết đâu là vật chính; nền nhiều patch chiếm nhiều cụm, vật nhỏ dễ mất; không ràng buộc quan hệ | Trọng số surrogate động, nới lỏng thích nghi, surrogate đa mô hình |
| MPCAttack | Chỉ khớp một vector toàn cục ghép, không có ràng buộc vật thể hay bố cục | Surrogate đa paradigm (InternVL, DINOv2), momentum |
| PRAF | Ghép patch cùng vị trí giả định nguồn và đích có bố cục trùng; không biết patch thuộc vật nào | Đa tầng, độ phân giải tăng dần |
| O-Attack | Chỉ dùng CLS, không có đối sánh cục bộ | Đa tầng, dropout, mục tiêu trung bình–phương sai |

Đây là khác biệt **về thiết kế**. Nó chưa cho biết ERT mạnh hơn paper nào.

## 6. Cái gì mới, cái gì mượn

| Thành phần | Nguồn gốc | Mức độ mới |
|---|---|---|
| VIA (độ sáng, gain màu) | IAU-FOA | Không mới |
| 10 view | O-Attack đã dùng nhiều view | Không mới |
| Nới marginal phía ảnh tấn công | IAU-FOA | Không mới |
| Căn cụm từ với patch | GDA (bài ngoài `papers/`) | Không mới |
| Ràng buộc quan hệ giữa các vùng | DFRA (NeurIPS 2026, ngoài `papers/`; mới đọc slide) | **Đã có người làm "relation"** |
| Node vật thể có tên với đích cứng, chi phí transport theo vị trí tương đối giữa vật thể, loss hướng khác biệt theo cạnh | ERT | Ứng viên novelty, **chưa được xác nhận là đầu tiên** |

## 7. Bằng chứng đo được

Nguồn: [RESULTS_vi.md](../RESULTS_vi.md), 40 cặp FOA 20–59, chưa dùng để chọn phương pháp.

**Held-out M** (trung bình trên CLIP-L/14-336, SigLIP2, SO400M; không encoder nào là surrogate):

| Nhánh | M | AvgSim (Qwen3-VL + InternVL3) | ASR ≥ 0,5 |
|---|---:|---:|---:|
| 10 view, không local | 0,3320 | 0,7325 | 79/80 |
| 10 view + OT k-means | 0,3379 | 0,7500 | 79/80 |
| 10 view + ERT | **0,3401** | **0,7538** | 80/80 |

| So sánh | Kết quả | Kết luận |
|---|---|---|
| ERT − không local, M | +0,0081, CI95 [+0,0024; +0,0138], thắng 31/40 | **Đạt** |
| ERT − OT, M | +0,0022, CI95 [−0,0037; +0,0083], thắng 18/40 | Chưa rõ; SO400M còn âm |
| ERT − không local, AvgSim | +0,021, CI95 [−0,004; +0,046] | Chưa rõ; InternVL3 gần như không đổi |
| Phục hồi vật thể / quan hệ | 0,842 / 0,801 so với OT 0,771 / 0,697 | Đo trên chính surrogate và grounding của ERT, nên chỉ chứng minh loss hoạt động đúng, **không** chứng minh chuyển giao |

**So với MPCAttack (hồi cứu, chưa kiểm soát):** trên cùng 40 cặp, Qwen3-VL cho MPC 0,6825 và ERT 0,7675. Hai lượt dùng caption chuẩn khác nhau, nên chưa thể quy cho phương pháp. Ngoài ra cấu hình không có ERT đã đạt 0,7325, tức **phần lớn khoảng cách đến từ nền (OSR + view), không phải từ ERT**. Xem [đối chiếu](../../mpc_exp27_comparison_20261212/RESULTS_vi.md).

**Chưa so:** PRAF, IAU-FOA, O-Attack, VLM đóng. Exp28 ([thiết kế](../../exp28_head2head_20261212/DESIGN_vi.md)) sẽ so ERT, MPC và PRAF trên 100 cặp; tại lúc viết tài liệu này tôi chưa có kết quả nào của nó. Số liệu trong các paper dùng judge và cách lấy mẫu khác, không so trực tiếp được.

## 8. Giới hạn và hướng nghiên cứu

**Giới hạn cần ghi trong paper:**
- Graph do LLM viết từ caption rồi người kiểm tra, không phải pipeline tự động. MPC, PRAF không có thông tin này.
- Relation chỉ là "có cạnh hay không", không mã hóa loại quan hệ.
- Vị trí tương đối của đích được áp lên khung ảnh nguồn; chưa thử khi bố cục hai ảnh khác xa nhau.
- Grounding kiểu MaskCLIP có thể sai với vật nhỏ hoặc trừu tượng ("a forest").
- 3 surrogate CLIP cùng họ, đa dạng thấp hơn các baseline 5 surrogate.

**Ablation cần có để khẳng định từng phần:**

| Ablation | Câu hỏi |
|---|---|
| Vật thể, bỏ `C_rel` và `L_R` | Quan hệ có đóng góp gì không? |
| Xáo trộn cạnh graph | Cạnh đúng có quan trọng, hay chỉ cần có thêm ràng buộc? |
| Bỏ node vật thể, chỉ node cảnh | Lợi ích đến từ định vị theo tên hay từ lưới 2×2? |
| Phía patch cân bằng thay vì nới | Nới lỏng có cần không? |
| Graph trích tự động | Kết quả có phụ thuộc graph viết tay? |
| ERT trên surrogate đa mô hình | ERT cộng thêm được gì cho nền mạnh hơn? |

Hướng có khả năng tăng điểm (từ [phân tích Exp27](../ANALYSIS_NEXT_vi.md)): ràng buộc thuộc tính (màu, số lượng, chữ) cho từng node, và chống nhiễu bị VLM đọc thành hoa văn.

## 9. Bản đồ file

| File | Nội dung |
|---|---|
| [attack.py](../../../src/exp/exp27_ert_transfer/attack.py) | Vòng lặp attack, view, ba nhánh A/B/C |
| [transport.py](../../../src/exp/exp27_ert_transfer/transport.py) | Cấu trúc đích, Sinkhorn, chi phí và loss quan hệ |
| [surrogates26.py](../../../src/exp/exp27_ert_transfer/surrogates26.py) | Lấy token, MaskCLIP, text |
| [core.py](../../../src/exp/exp27_ert_transfer/core.py) | `orthogonal_source` |
| [graphs_20_59.json](../graphs_20_59.json) | Graph dùng ở Exp27 |
