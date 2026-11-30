import torch
import torch.nn.functional as F
from tensor_compiler.flash_attn import flash_attention2


def test_flash_attention2_recomputed_backward_matches_pytorch_autograd_and_saves_memory():
    torch.manual_seed(174)
    b, h, t, d = 2, 4, 192, 32

    for is_causal in (True, False):
        q_ref = torch.randn(b, h, t, d, requires_grad=True)
        k_ref = torch.randn(b, h, t, d, requires_grad=True)
        v_ref = torch.randn(b, h, t, d, requires_grad=True)
        grad_o = torch.randn(b, h, t, d)

        # Standard materialized attention explicitly stores (B, H, T, T) probabilities for backward
        scale = d**-0.5
        scores = torch.matmul(q_ref, k_ref.transpose(-2, -1)) * scale
        if is_causal:
            mask = torch.triu(torch.full((t, t), float("-inf")), diagonal=1)
            scores = scores + mask
        probs = F.softmax(scores, dim=-1)
        out_ref = torch.matmul(probs, v_ref)
        out_ref.backward(grad_o)

        q_fa = q_ref.detach().clone().requires_grad_(True)
        k_fa = k_ref.detach().clone().requires_grad_(True)
        v_fa = v_ref.detach().clone().requires_grad_(True)

        # Track bytes saved in autograd ctx for FlashAttention-2
        saved_elems = {"count": 0}

        def pack_hook(tensor: torch.Tensor):
            saved_elems["count"] += tensor.numel()
            return tensor

        with torch.autograd.graph.saved_tensors_hooks(pack_hook, lambda x: x):
            out_fa = flash_attention2(q_fa, k_fa, v_fa, causal=is_causal, block_r=32, block_c=32)

        # Saved tensors are ONLY q, k, v, o (4 * B*H*T*D) + lse (B*H*T) — strictly linear in T!
        expected_saved = 4 * (b * h * t * d) + (b * h * t)
        assert saved_elems["count"] == expected_saved

        out_fa.backward(grad_o)

        assert torch.allclose(out_fa, out_ref, atol=1e-5)
        assert q_fa.grad is not None and q_ref.grad is not None
        assert k_fa.grad is not None and k_ref.grad is not None
        assert v_fa.grad is not None and v_ref.grad is not None
        assert torch.allclose(q_fa.grad, q_ref.grad, atol=1e-4)
        assert torch.allclose(k_fa.grad, k_ref.grad, atol=1e-4)
        assert torch.allclose(v_fa.grad, v_ref.grad, atol=1e-4)
