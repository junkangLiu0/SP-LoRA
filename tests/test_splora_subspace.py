import math
import unittest
from unittest.mock import patch

import torch

from models.decomposed_splora import Attention_LoRA


class SpLoRASubspaceTest(unittest.TestCase):
    def make_attention(self, dim=32, rank=8, s_rank=4):
        attention = Attention_LoRA(dim, num_heads=4, r=rank, n_tasks=2)
        attention._init_params({
            "lora_eps": 0.1,
            "slora_gamma": 0.5,
            "plora_gamma": 1.0,
            "merge_gamma": 3.0,
            "use_slora": True,
            "use_plora": False,
            "avg": True,
            "adaptive_srank": 0,
            "s_rank": s_rank,
        })
        return attention

    def test_plastic_basis_is_mapped_back_and_full_a_is_orthogonal(self):
        torch.manual_seed(1993)
        attention = self.make_attention()
        attention.before_task(1)
        previous = torch.randn(96, 32)
        current = torch.randn(96, 32)
        attention.prev_matrix = previous.T @ previous / 96
        attention.cur_matrix = current.T @ current / 96
        svd_vectors = []
        original_svd = torch.svd_lowrank

        def record_svd(matrix, *args, **kwargs):
            result = original_svd(matrix, *args, **kwargs)
            svd_vectors.append(result[0].clone())
            return result

        with patch.object(torch, "svd_lowrank", side_effect=record_svd):
            attention._init_lora_weight(1)

        a = attention.S_lora[1].A.weight.detach() * math.sqrt(3)
        torch.testing.assert_close(a @ a.T, torch.eye(8), atol=2e-5, rtol=0)

        chol = torch.linalg.cholesky(attention.prev_matrix.double())
        mapped = torch.linalg.solve_triangular(
            chol.T, svd_vectors[-1][:, :4].double(), upper=True
        ).float()
        expected, _ = torch.linalg.qr(torch.cat([a[:4].T, mapped], dim=1))
        actual_plastic = a[4:].T
        torch.testing.assert_close(
            actual_plastic @ actual_plastic.T,
            expected[:, 4:] @ expected[:, 4:].T,
            atol=2e-5,
            rtol=0,
        )

    def test_task_zero_projection_restores_scaled_orthogonality(self):
        attention = self.make_attention()
        attention.before_task(0)
        with torch.no_grad():
            attention.S_lora[0].A.weight.add_(0.1)
        attention.project_trainable_a(0)
        a = attention.S_lora[0].A.weight.detach()
        torch.testing.assert_close(3 * a @ a.T, torch.eye(8), atol=2e-5, rtol=0)

    def test_forward_and_merge_use_separate_effective_gammas(self):
        torch.manual_seed(7)
        attention = self.make_attention(dim=8, rank=4, s_rank=2)
        attention.before_task(1)
        attention.current_s_rank = 2
        unit = attention.S_lora[1]
        with torch.no_grad():
            unit.A.weight.copy_(torch.eye(4, 8) / math.sqrt(3))
            unit.B.weight.copy_(torch.randn_like(unit.B.weight))
        a = unit.A.weight.detach().clone()
        b = unit.B.weight.detach().clone()
        scales = torch.tensor([0.25, 0.25, 0.5, 0.5])
        update = (b * scales.unsqueeze(0)) @ a
        x = torch.randn(2, 3, 8)
        torch.testing.assert_close(attention._contrib_from_units(x, 1),
                                   torch.nn.functional.linear(x, update))

        attention.prev_matrix.zero_()
        attention.cur_matrix = torch.eye(8)
        old_weight = attention.qkv.weight.detach().clone()
        with torch.no_grad():
            attention.after_task(1)
        torch.testing.assert_close(attention.qkv.weight, old_weight + update)


if __name__ == "__main__":
    unittest.main()
