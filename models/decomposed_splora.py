import torch
import torch.nn as nn
from typing import Tuple
import math
from copy import deepcopy
import logging

class FrozenA_TrainableB(nn.Module):
    def __init__(self, dim_in: int, dim_out: int, r: int, A_init: torch.Tensor, B_init: torch.Tensor, device=None, dtype=None):
        super().__init__()
        assert A_init.shape == (r, dim_in)
        assert B_init.shape == (dim_out, r)
        self.dim_in = dim_in
        self.dim_out = dim_out
        self.r = r

        factory = dict(device=device if device is not None else A_init.device,
                       dtype=dtype if dtype is not None else A_init.dtype)
        self.A = nn.Linear(dim_in, r, bias=False, **factory)
        self.B = nn.Linear(r, dim_out, bias=False, **factory)

        with torch.no_grad():
            self.A.weight.copy_(A_init.to(self.A.weight.device, dtype=self.A.weight.dtype))
            self.B.weight.copy_(B_init.to(self.B.weight.device, dtype=self.B.weight.dtype))

        for p in self.A.parameters():
            p.requires_grad_(False)
        for p in self.B.parameters():
            p.requires_grad_(True)

    @property
    def A_weight(self): return self.A.weight

    @property
    def B_weight(self): return self.B.weight

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.B(self.A(x))  # (..., dim)



def _split_qkv_weight(qkv: nn.Linear) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    W = qkv.weight
    C = W.shape[1]
    return W[:C, :], W[C:2*C, :], W[2*C:, :]


def _merge_qkv_weight(qkv: nn.Linear, W_q: torch.Tensor, W_k: torch.Tensor, W_v: torch.Tensor):
    C = qkv.weight.shape[1]
    with torch.no_grad():
        qkv.weight[:C, :].copy_(W_q)
        qkv.weight[C:2*C, :].copy_(W_k)
        qkv.weight[2*C:, :].copy_(W_v)


def _random_fixed_A_init(dim: int, r: int, device, dtype) -> torch.Tensor:
    M = torch.randn(dim, r, device=device, dtype=dtype)
    Q, _ = torch.linalg.qr(M, mode="reduced")
    return Q.T.contiguous()  # (r, dim)


def _zero_B_init(dim: int, r: int, device, dtype) -> torch.Tensor:
    return torch.zeros(dim, r, device=device, dtype=dtype)


def _energy_merge(W0: torch.Tensor,
                  B_new: torch.Tensor,
                  A_fixed: torch.Tensor,
                  prev_matrix: torch.Tensor,
                  cur_matrix: torch.Tensor,
                  gamma: float,
                  eps: float,
                  out_type='merge',
                  s_rank=None) -> torch.Tensor:
    """
    Energy-aware LoRA merge.

    前 s_rank 个方向被视为历史稳定方向：
        使用 eta = g_prev / (g_prev + gamma * g_cur + eps) 抑制当前更新，减少遗忘。
    后 rank - s_rank 个方向被视为当前任务可塑方向：
        直接保留当前 B_new 更新，提高新任务学习能力。

    注意：s_rank 由 _init_lora_weight 中的自适应策略决定，并从 after_task 传入，
    保证初始化阶段和 merge 阶段使用同一个 s_rank。
    """

    device = B_new.device
    dtype = B_new.dtype
    r = A_fixed.shape[0]

    if s_rank is None:
        s_rank = r
    s_rank = int(max(0, min(int(s_rank), r)))

    #s_rank=0

    P_prev = prev_matrix.to(device=device, dtype=dtype)
    P_cur = cur_matrix.to(device=device, dtype=dtype)

    out_cols = []
    eta_list = []

    # 前 s_rank 个方向：历史稳定方向，做能量感知 merge
    for i in range(s_rank):
    #for i in range(r):
        if out_type == 'merge':
            a_i = A_fixed[i].unsqueeze(0)

            g_prev = (a_i @ P_prev @ a_i.T).clamp_min(0.0).squeeze()
            g_cur = (a_i @ P_cur @ a_i.T).clamp_min(0.0).squeeze()

            eta = g_prev / (g_prev + float(gamma) * g_cur + eps)
            #print(eta)
            col = (1.0 - eta) * B_new[:, i]
            eta_list.append(eta.detach())
        else:
            col = B_new[:, i]

        out_cols.append(col)

    # 后 rank - s_rank 个方向：当前任务可塑方向，直接保留
    for i in range(s_rank, r):
        col = B_new[:, i]
        out_cols.append(col)

    out_cols = torch.stack(out_cols, dim=1).contiguous()
    return out_cols @ A_fixed  # (dim_out, dim_in)


def drift_regularization(A_fixed: torch.Tensor, B_new: torch.Tensor, ## A:r, D
                         prev_matrix: torch.Tensor, cur_matrix: torch.Tensor, eps: float) -> torch.Tensor:

    device = B_new.device
    dtype = B_new.dtype
    r = A_fixed.shape[0]

    P_prev = prev_matrix.to(device=device, dtype=dtype)
    P_cur = cur_matrix.to(device=device, dtype=dtype)

    G_prev = A_fixed @ P_prev @ A_fixed.T
    G_cur = A_fixed @ P_cur @ A_fixed.T ## r, r

    with torch.cuda.amp.autocast(enabled=False):
        mat = (G_prev.float() + G_cur.float())
        I = torch.eye(mat.size(-1), device=mat.device, dtype=mat.dtype)
        mat = mat + (eps + 1e-5) * I
        inv_mat = torch.linalg.pinv(mat)
        loss = torch.trace(B_new @ (inv_mat @ G_prev.float()) @ B_new.T)

        return loss.to(G_prev.dtype)


class Attention_LoRA(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, qk_scale=None,
                 attn_drop=0.0, proj_drop=0.0, r=64, n_tasks=10, eps=1e-12):
        super().__init__()
        self.num_heads = num_heads
        self.dim = dim
        self.qkv_bias = qkv_bias
        self.rank = r
        # SPLoRA uses one LoRA adapter. Plastic directions are the trailing
        # rank dimensions inside S_lora, not a second P-LoRA module.
        self.p_rank = 0
        self.n_tasks = n_tasks
        self.eps = float(eps)

        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

        self.S_lora = nn.ModuleList([None for _ in range(n_tasks)])

        self.sigmoid = torch.nn.Sigmoid()

        self.n_cur_matrix = 0
        self.cur_matrix = torch.zeros(dim, dim)
        self.n_init_matrix = 0
        self.init_matrix = torch.zeros(dim, dim)
        self.cur_feats = []

        self.cur_output = torch.zeros(dim, dim)

        self.prev_matrix = torch.zeros(dim, dim)
        self.prev_output = torch.zeros(dim, dim)
        self.cur_task = 0

        self.merge_gamma = 5.0
        self.lora_eps = 1e-5

        self.feature_list = []

        # adaptive s_rank settings; overwritten by _init_params(args) when provided
        self.adaptive_srank = 1
        self.min_s_rank = 8
        self.max_s_rank = max(1, self.rank - 1)
        self.srank_energy_threshold = 0.85
        self.srank_overlap_threshold = 0.30
        self.current_s_rank = self.rank
        self.current_p_rank = 0
        self.tau_e=0.8

    def _init_params(self, args):

        self.args = args
        self.lora_eps = args["lora_eps"]
        self.tau_e = float(args.get("tau_e", 0.8))
        self.stable_basis_source = args.get("stable_basis_source", "joint")
        if self.stable_basis_source not in ("joint", "previous"):
            raise ValueError('stable_basis_source must be joint or previous.')
        requested_s_rank = args.get("s_rank")
        self.s_rank = max(1, self.rank // 2) if requested_s_rank is None else int(requested_s_rank)
        if not 0 <= self.s_rank <= self.rank:
            raise ValueError('s_rank must be between 0 and rank.')
        avg_scale = 0.5 if args.get("avg", False) else 1.0
        self.slora_gamma = float(args["slora_gamma"]) * avg_scale
        self.plora_gamma = float(args["plora_gamma"]) * avg_scale
        self.plora_late_ratio = float(args.get("plora_late_ratio", 1.0))
        self.plora_late_start = float(args.get("plora_late_start", 0.7))
        if not 0.0 < self.plora_late_ratio <= 1.0:
            raise ValueError('plora_late_ratio must be in (0, 1].')
        if not 0.0 <= self.plora_late_start < 1.0:
            raise ValueError('plora_late_start must be in [0, 1).')
        self.merge_gamma = args["merge_gamma"]
        self.use_slora: bool = args["use_slora"]
        # Kept as a compatibility field for old configs; SPLoRA has no
        # separate P-LoRA branch.
        self.use_plora = False

        # =========================================================
        # Adaptive s_rank config
        # =========================================================
        # adaptive_srank=False 时，仍然使用原始固定 self.s_rank。
        # adaptive_srank=True 时，每层每个 task 根据 M_prev/M_cur 自动决定 s_rank。

        self.adaptive_srank = int(args.get("adaptive_srank", 1))
        if self.adaptive_srank not in (0, 1):
            raise ValueError('adaptive_srank must be 0 or 1.')
        self.min_s_rank = 8
        self.max_s_rank = self.rank
        self.srank_energy_threshold = float(args.get("srank_energy_threshold", 0.90))
        self.srank_overlap_threshold = float(args.get("srank_overlap_threshold", 0.30))
        self.current_s_rank = self.s_rank
        self.current_p_rank = int(max(0, self.rank - self.current_s_rank))

        return

    def _plora_gamma_for_task(self, task: int) -> float:
        """Reduce plastic updates late in a task sequence when requested."""
        start = math.ceil((self.n_tasks - 1) * self.plora_late_start)
        if task < start or self.plora_late_ratio == 1.0:
            return float(self.plora_gamma)
        progress = (task - start + 1) / max(1, self.n_tasks - start)
        return float(self.plora_gamma) * (1.0 - (1.0 - self.plora_late_ratio) * progress)

    def _acc_cov(self, x: torch.Tensor, which: str):
        xt = x.detach()
        B, N, C = xt.shape ## B, 197, 768
        # self.feature_list.append(xt.cpu())
        X = xt.reshape(B * N, C)
        cov = X.T @ X
        if which == "clean":
            total = self.n_init_matrix * self.init_matrix + cov.cpu()
            self.n_init_matrix += B * N
            self.init_matrix = total / max(self.n_init_matrix, 1)
        elif which == 'cur':
            total = self.n_cur_matrix * self.cur_matrix + cov.cpu()
            self.n_cur_matrix += B * N
            self.cur_matrix = total / max(self.n_cur_matrix, 1)
        return

    def _class_wise_cov(self, targets: torch.Tensor):

        # feature_mat = torch.cat(self.feature_list, dim=0)
        # targets = torch.cat(targets, dim=0).cpu() ## Nt, 197, 768

        # cov_list = []
        # for label in targets.unique():
        #     cls_features = feature_mat[targets == label] ## Nc, 197, 768
        #     Bc, N, C = cls_features.shape
        #     cls_features = cls_features.reshape(Bc * N, C)
        #     cls_cov = (cls_features.T @ cls_features) / Bc
        #     cov_list.append(cls_cov)

        # self.cur_matrix = torch.stack(cov_list).mean(dim=0)
        self.feature_list = []
        return


    def before_task(self, task: int):

        t = int(task)
        self.cur_task = t
        device = next(self.parameters()).device
        dtype = self.qkv.weight.dtype
        rs = self.rank

        # init P_q / P_v
        A_rand_pq = _random_fixed_A_init(self.dim, rs, device, dtype)
        B_zero_pq = _zero_B_init(self.dim*3, rs, device, dtype)
        self.S_lora[t] = FrozenA_TrainableB(self.dim, self.dim*3, rs, A_rand_pq, B_zero_pq, device=device, dtype=dtype)

        # freeze backbone
        for p in self.qkv.parameters(): p.requires_grad_(False)
        for p in self.proj.parameters(): p.requires_grad_(False)

    def set_task_and_stage(self, task: int, layer_idx: int, stage: int = 0):

        self.cur_task = int(task)
        for p in self.qkv.parameters(): p.requires_grad_(False)
        for p in self.proj.parameters(): p.requires_grad_(False)

        ## detach previous loras
        for t in range(task):
            self.S_lora[t].A.weight.requires_grad_(False)
            self.S_lora[t].B.weight.requires_grad_(False)

        ## train A and B for the first task
        if task == 0:
            self.S_lora[task].A.weight.requires_grad_(True)
            self.S_lora[task].B.weight.requires_grad_(True)
        else:
            self.S_lora[task].A.weight.requires_grad_(False)
            self.S_lora[task].B.weight.requires_grad_(False)
            self.S_lora[task].B.weight.requires_grad_(True)

        return

    def _column_scales(self, task: int, device, dtype) -> torch.Tensor:
        s_rank = self.rank if task == 0 else self.current_s_rank
        scales = torch.full((self.rank,), self.plora_gamma, device=device, dtype=dtype)
        scales[:s_rank] = self.slora_gamma
        return scales

    @torch.no_grad()
    def project_trainable_a(self, task: int):
        if task != 0:
            return
        weight = self.S_lora[task].A.weight
        columns = weight.T.float()
        q, _ = torch.linalg.qr(columns, mode="reduced")
        signs = torch.where((q * columns).sum(dim=0) < 0, -1.0, 1.0)
        weight.copy_((q * signs).T.to(weight.dtype) / math.sqrt(3.0))

    def after_task(self, task: int):

        t = int(task)
        device = next(self.parameters()).device
        dtype = self.qkv.weight.dtype

        def merge(W0, A, B, out_type: str = 'merge'):
            # 使用 _init_lora_weight 中已经确定好的 s_rank，保证 init 和 merge 一致
            merge_s_rank = getattr(self, "current_s_rank", getattr(self, "s_rank", self.rank))
            W_merged = _energy_merge(W0, B, A,
                                     self.prev_matrix,
                                     self.cur_matrix,
                                     self.merge_gamma,
                                     self.eps,
                                     out_type=out_type,
                                     s_rank=merge_s_rank)
            return (W0 + W_merged.clone()).contiguous()

        if self.use_slora:
            b_weight = self.S_lora[t].B_weight.detach()
            scales = self._column_scales(t, b_weight.device, b_weight.dtype)
            scaled_b = b_weight * scales.unsqueeze(0)

            if task == 0:
                W = merge(self.qkv.weight,
                          self.S_lora[t].A_weight.detach(),
                          scaled_b, out_type='add')
            elif task >= 1:
                W = merge(self.qkv.weight,
                          self.S_lora[t].A_weight.detach(),
                          scaled_b, out_type='merge')

            self.qkv.weight.data.copy_(W.to(device, dtype))
            self.S_lora[t].B.weight.zero_()
            self.S_lora[t].B.weight.requires_grad_(False)

        return None

    def _contrib_from_units(self, x: torch.Tensor, t_idx: int) -> torch.Tensor:
        unit_S = self.S_lora[t_idx]
        if not self.use_slora:
            return unit_S(x)
        projected = unit_S.A(x)
        scales = self._column_scales(t_idx, projected.device, projected.dtype)
        return unit_S.B(projected * scales)

    def _get_reg_loss(self, task):

        t = int(task)

        loss =\
        drift_regularization(self.S_lora[t].A_weight.detach(),
                             self.S_lora[t].B_weight.detach(),
                             self.prev_matrix,
                             self.cur_matrix,
                             self.eps)

        return loss


    def forward(self, x: torch.Tensor, task: int, register_hook: bool = False,
                get_feat: bool = False, get_cur_feat: bool = False):

        if get_cur_feat:
            self._acc_cov(x, which="cur")

        Bsz, N, C = x.shape
        qkv:torch.Tensor = self.qkv(x) + self._contrib_from_units(x, task)
        qkv:torch.Tensor = qkv.reshape(Bsz, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)

        q, k, v = qkv.unbind(0)
        x = torch.nn.functional.scaled_dot_product_attention(
            q, k, v,
            dropout_p=self.attn_drop.p if self.training else 0.,
        )

        x = x.transpose(1, 2).reshape(Bsz, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)

        return x
    def _init_lora_weight(self, task, layer_idx: int = 0):
        lora_init_scale = 3.0
        M_cur, M_prev = self.cur_matrix, self.prev_matrix
        rank = int(self.rank)
        total_matrix = M_cur + M_prev
        if task == 0:
            s_rank = rank
            U, S, V = torch.svd_lowrank(total_matrix, q=rank + 10)
            self.S_lora[task].A.weight.data.copy_(
                U[:, :s_rank].T.to(
                    device=self.S_lora[task].A.weight.device,
                    dtype=self.S_lora[task].A.weight.dtype
                ) / math.sqrt(lora_init_scale)
            )
            return
        if self.adaptive_srank==1:
            s_rank = self._compute_adaptive_s_rank(
                M_cur=M_cur,
                M_prev=M_prev,
                rank=rank,
                min_s_rank=0,
                max_s_rank=rank,
                energy_threshold=self.tau_e,
                overlap_threshold=0.5,
                eps=max(float(self.eps), 1e-8),
            )
        else:
            s_rank = int(getattr(self, "s_rank", rank // 2))
        p_rank = int(rank - s_rank)
        # Keep initialization and merge/scaling on the same stable/plastic split.
        self.current_s_rank = int(s_rank)
        self.current_p_rank = int(p_rank)
        def _get_L(M, eps: float = 1e-12, max_tries=100):
            M = M.to(dtype=torch.float32)
            I = torch.eye(M.size(0), device=M.device, dtype=M.dtype)
            for _ in range(max_tries):
                try:
                    return eps, torch.linalg.cholesky(M + eps * I)
                except RuntimeError:
                    eps *= 10
            raise RuntimeError("Matrix not SPD even after regularization")

        chol_eps, L = _get_L(M_prev)
        L_inv = torch.linalg.inv(L)
        # =========================================================
        # 2. Stable historical subspace.
        U_prev, _, _ = torch.svd_lowrank(total_matrix.to(torch.float32), q=rank+10)
        U_prev = U_prev[:, :s_rank]
        A1=U_prev
        # =========================================================
        # 3. Plastic current subspace from whitened current covariance.
        # =========================================================
        A_white = L_inv @ M_cur.to(torch.float32) @ L_inv.T
        V_res, _, _ = torch.svd_lowrank(A_white, q=rank+10)
        # V_res lives in whitened coordinates. Map it back before comparing
        # or orthogonalizing against the historical basis in feature space.
        V_cur = torch.linalg.solve_triangular(
            L.T, V_res[:, :p_rank], upper=True
        )
        # =========================================================
        # 4. Remove overlap with stable historical subspace.
        # =========================================================
        P_prev = A1 @ A1.T
        V_cur = V_cur - P_prev @ V_cur
        V_cur, _ = torch.linalg.qr(V_cur)
        A2 = V_cur[:, :p_rank]
        A_init = torch.cat([A1, A2], dim=1)  # [dim, rank]
        self.S_lora[task].A.weight.data.copy_(
            A_init.T.to(
                device=self.S_lora[task].A.weight.device,
                dtype=self.S_lora[task].A.weight.dtype
            ) / math.sqrt(lora_init_scale)
        )


    def _process_feature_mat(self):

        M_cur, M_prev = self.cur_matrix, self.prev_matrix
        self.prev_matrix = self.prev_matrix + deepcopy(M_cur)
        self.cur_matrix.zero_()
        self.n_cur_matrix = 0


    def _compute_adaptive_s_rank(
        self,
        M_cur: torch.Tensor,
        M_prev: torch.Tensor,
        rank: int,
        min_s_rank: int = 0,
        max_s_rank: int = None,
        energy_threshold: float = 0.80,
        overlap_threshold: float = 0.30,
        eps: float = 1e-8,
    ):
        """
        自适应决定 s_rank:
        - 如果当前任务和历史任务重叠大，说明新任务依赖旧知识，多保留历史方向，s_rank 大
        - 如果当前任务和历史任务差异大，说明需要更多新方向，s_rank 小
        """

        if rank == 1:
            return 1
        if max_s_rank is None:
            max_s_rank = rank - 1

        max_s_rank = min(max_s_rank, rank - 1)
        min_s_rank = max(1, min_s_rank)

        device = M_cur.device
        dtype = M_cur.dtype

        M_cur = M_cur.to(device=device, dtype=torch.float32)
        M_prev = M_prev.to(device=device, dtype=torch.float32)

        # 数值稳定
        I = torch.eye(M_cur.size(0), device=device, dtype=torch.float32)
        M_cur = M_cur + eps * I
        M_prev = M_prev + eps * I

        # 1. 历史主子空间
        U_prev, S_prev, _ = torch.svd_lowrank(M_prev+M_cur, q=rank)
        U_prev = U_prev[:, :rank]
        S_prev = S_prev[:rank].clamp_min(eps)

        # 2. 历史能量累计比例
        energy_ratio = torch.cumsum(S_prev, dim=0) / S_prev.sum().clamp_min(eps)

        # 至少保留能解释 energy_threshold 历史能量的方向
        energy_s_rank = int((energy_ratio < energy_threshold).sum().item()) + 1

        # 3. 当前任务在历史方向上的投影能量
        cur_energy_on_prev = torch.diag(U_prev.T @ M_cur @ U_prev).clamp_min(0.0)

        cur_energy_total = torch.trace(M_cur).clamp_min(eps)
        overlap_ratio = cur_energy_on_prev / cur_energy_total

        # 当前任务明显依赖的历史方向数量
        overlap_s_rank = int((overlap_ratio > overlap_threshold / rank).sum().item())

        # 4. 综合决定
        adaptive_s_rank = max(energy_s_rank, overlap_s_rank)
        adaptive_s_rank = max(min_s_rank, min(adaptive_s_rank, max_s_rank))

        return adaptive_s_rank
