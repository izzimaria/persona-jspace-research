import torch, copy
from transformers import AutoModelForCausalLM, AutoConfig, AutoTokenizer
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-0.8B")
# perturbed 0.8B
m = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3.5-0.8B", dtype=torch.float32)
print(type(m).__name__)
torch.manual_seed(0)
with torch.no_grad():
    for n, p in m.named_parameters():
        if p.ndim >= 2:
            p.add_(torch.randn_like(p) * p.std() * 0.02)
m.save_pretrained("q08-perturbed"); tok.save_pretrained("q08-perturbed")
del m
# tiny random model of the same architecture
cfg = AutoConfig.from_pretrained("Qwen/Qwen3.5-0.8B")
t = cfg.get_text_config()
t.hidden_size = 64; t.intermediate_size = 128; t.num_hidden_layers = 4
t.layer_types = t.layer_types[:4]
t.num_attention_heads = 2; t.num_key_value_heads = 1; t.head_dim = 32
for k in ("linear_num_key_heads", "linear_num_value_heads"):
    if hasattr(t, k): setattr(t, k, 2)
for k in ("linear_key_head_dim", "linear_value_head_dim"):
    if hasattr(t, k): setattr(t, k, 16)
torch.manual_seed(1)
tiny = AutoModelForCausalLM.from_config(cfg)
print(type(tiny).__name__, sum(p.numel() for p in tiny.parameters()))
tiny.save_pretrained("tiny-a"); tok.save_pretrained("tiny-a")
with torch.no_grad():
    for p in tiny.parameters():
        if p.ndim >= 2: p.add_(torch.randn_like(p) * p.std() * 0.05)
tiny.save_pretrained("tiny-b"); tok.save_pretrained("tiny-b")
