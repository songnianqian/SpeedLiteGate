# MIT License
#
# Copyright (c) 2025 Songnian Qian
# Multi-MLP Model: Multiple MLP blocks with Gating on All Layers

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import GPT2Config
import math
from transformers import GPT2LMHeadModel, GPT2Config

import functools
import time
from typing import Any, Dict

class ForwardTracer:
    """Global tracer for all forward calls"""
    
    def __init__(self, enabled: bool = True, max_depth: int = 15):
        self.enabled = enabled
        self.max_depth = max_depth
        self.call_stack = []
        self.call_count = 0
        self.timing_info = {}
        self.error_count = 0
        
    def reset(self):
        """Reset tracer state"""
        self.call_stack = []
        self.call_count = 0
        self.timing_info = {}
        self.error_count = 0
        
    def get_indent(self) -> str:
        """Get indentation for current call depth"""
        return "  " * min(len(self.call_stack), self.max_depth)
    
    def log_call(self, class_name: str, method_name: str, input_info: Dict[str, Any], **kwargs):
        """Log a forward call entry"""
        if not self.enabled:
            return None
            
        self.call_count += 1
        call_id = f"{class_name}.{method_name}#{self.call_count}"
        
        indent = self.get_indent()
        print(f"{indent}[ENTER] {call_id}")
        
        # Log input shapes/info
        if input_info:
            print(f"{indent}  Inputs: {input_info}")
        
        # Log routing parameters
        routing_params = {k: v for k, v in kwargs.items() 
                         if k in ['soft_routing', 'tau', 'top_k', 'compute_only_selected', 
                                 'use_cache', 'output_attentions']}
        if routing_params:
            print(f"{indent}  Params: {routing_params}")
        
        call_info = {
            'id': call_id,
            'class': class_name,
            'method': method_name,
            'start_time': time.time(),
            'depth': len(self.call_stack)
        }
        self.call_stack.append(call_info)
        
        return call_id
    
    def log_exit(self, call_id: str, output_info: Dict[str, Any], success: bool = True, error: str = None):
        """Log a forward call exit"""
        if not self.enabled or not self.call_stack:
            return
            
        call_info = self.call_stack.pop()
        duration = time.time() - call_info['start_time']
        
        indent = self.get_indent()
        status = "SUCCESS" if success else "ERROR"
        print(f"{indent}[EXIT]  {call_id} - {status} ({duration:.4f}s)")
        
        if output_info:
            print(f"{indent}  Outputs: {output_info}")
        
        if error:
            print(f"{indent}  Error: {error}")
            self.error_count += 1
            
        self.timing_info[call_id] = duration

# Global tracer instance
tracer = ForwardTracer()

def trace_forward(class_name: str = None):
    """Decorator to trace forward() calls safely and lightly."""
    import functools, math, torch

    def _tensor_sig(t: torch.Tensor) -> str:
        return f"shape={list(t.shape)}, dtype={t.dtype}, device={t.device}"

    def _finite_flag(t: torch.Tensor) -> str | None:
        # Cheap NaN/Inf check: full check if small, sample if large
        try:
            t = t.detach()
            num = t.numel()
            if num == 0:
                return None
            if num <= 262_144:
                ok = torch.isfinite(t).all().item()
            else:
                flat = t.reshape(-1)[:262_144]
                ok = torch.isfinite(flat).all().item()
            return None if ok else "Contains NaN/Inf!"
        except Exception:
            return None

    def decorator(forward_method):
        @functools.wraps(forward_method)
        def wrapper(self, *args, **kwargs):
            actual_class = class_name or self.__class__.__name__

            # -------- inputs summary --------
            input_info = {}

            # Positional arg0 (common: hidden_states)
            if args:
                a0 = args[0]
                if torch.is_tensor(a0):
                    input_info["arg0"] = _tensor_sig(a0)
                    warn = _finite_flag(a0)
                    if warn: input_info["arg0_warning"] = warn

            # Common kw tensor args
            for key in ("input_ids", "hidden_states", "attention_mask", "labels", "position_ids"):
                t = kwargs.get(key, None)
                if torch.is_tensor(t):
                    input_info[key] = _tensor_sig(t)
                    warn = _finite_flag(t)
                    if warn: input_info[f"{key}_warning"] = warn

            # Routing/debug flags (cast to plain types)
            routing_keys = (
                "soft_routing", "tau", "top_k", "compute_only_selected",
                "use_cache", "output_attentions", "output_hidden_states"
            )
            routing_kwargs = {}
            for k in routing_keys:
                if k in kwargs:
                    v = kwargs[k]
                    if isinstance(v, (bool, int, float, str)) or v is None:
                        routing_kwargs[k] = v
                    else:
                        routing_kwargs[k] = str(type(v).__name__)

            call_id = tracer.log_call(actual_class, "forward", input_info, **routing_kwargs)

            try:
                result = forward_method(self, *args, **kwargs)

                # -------- outputs summary --------
                output_info = {}

                if torch.is_tensor(result):
                    output_info["result"] = _tensor_sig(result)
                    warn = _finite_flag(result)
                    if warn: output_info["result_warning"] = warn

                elif isinstance(result, (tuple, list)):
                    for i, item in enumerate(result):
                        if torch.is_tensor(item):
                            output_info[f"output_{i}"] = _tensor_sig(item)
                            warn = _finite_flag(item)
                            if warn: output_info[f"output_{i}_warning"] = warn
                        elif item is None:
                            output_info[f"output_{i}"] = "None"
                        else:
                            output_info[f"output_{i}"] = f"type={type(item).__name__}"

                elif hasattr(result, "logits"):  # HF output objects
                    lg = getattr(result, "logits", None)
                    if torch.is_tensor(lg):
                        output_info["logits"] = _tensor_sig(lg)
                        warn = _finite_flag(lg)
                        if warn: output_info["logits_warning"] = warn

                    ls = getattr(result, "loss", None)
                    if ls is not None:
                        try:
                            val = float(ls.detach().item() if torch.is_tensor(ls) else ls)
                            output_info["loss"] = f"{val:.6f}"
                            if not math.isfinite(val):
                                output_info["loss_warning"] = "Loss is NaN/Inf!"
                        except Exception:
                            output_info["loss"] = "unavailable"

                    pkv = getattr(result, "past_key_values", None)
                    if pkv is not None:
                        try:
                            output_info["past_key_values"] = f"length={len(pkv)}"
                        except Exception:
                            output_info["past_key_values"] = "present"

                    atts = getattr(result, "attentions", None)
                    if atts is not None:
                        try:
                            output_info["attentions"] = f"length={len(atts)}"
                        except Exception:
                            output_info["attentions"] = "present"

                tracer.log_exit(call_id, output_info, success=True)
                return result

            except Exception as e:
                tracer.log_exit(call_id, {}, success=False, error=f"{type(e).__name__}: {e}")
                print("[TRACEBACK]")
                import traceback; traceback.print_exc()
                raise

        return wrapper
    return decorator

# Control functions
def enable_tracing(max_depth: int = 15):
    """Enable forward call tracing"""
    tracer.enabled = True
    tracer.max_depth = max_depth
    print(f"[TRACE] Forward call tracing ENABLED (max_depth={max_depth})")

def disable_tracing():
    """Disable forward call tracing"""
    tracer.enabled = False
    print("[TRACE] Forward call tracing DISABLED")

def reset_tracing():
    """Reset tracing state"""
    tracer.reset()
    print("[TRACE] Tracing state reset")

def get_timing_summary():
    """Get summary of timing information"""
    if not tracer.timing_info:
        print("[TRACE] No timing data available")
        return
    
    print(f"\n[TRACE] Timing Summary ({len(tracer.timing_info)} calls, {tracer.error_count} errors):")
    print("-" * 80)
    
    # Sort by duration (slowest first)
    sorted_calls = sorted(tracer.timing_info.items(), key=lambda x: x[1], reverse=True)
    
    for call_id, duration in sorted_calls[:20]:  # Show top 20 slowest
        print(f"{call_id:<50} {duration:.4f}s")
    
    if len(sorted_calls) > 20:
        print(f"... and {len(sorted_calls) - 20} more calls")
    
    print("-" * 80)
    
    # Summary stats
    durations = list(tracer.timing_info.values())
    total_time = sum(durations)
    avg_time = total_time / len(durations)
    
    print(f"Total time: {total_time:.4f}s")
    print(f"Average per call: {avg_time:.4f}s")
    print(f"Slowest call: {max(durations):.4f}s")
    print(f"Fastest call: {min(durations):.4f}s")

def check_model_health(model):
    """Quick health check for model parameters"""
    print("\n[TRACE] Model Health Check:")
    print("-" * 40)
    
    total_params = 0
    nan_params = 0
    inf_params = 0
    
    for name, param in model.named_parameters():
        total_params += param.numel()
        
        if not torch.isfinite(param).all():
            param_nans = torch.isnan(param).sum().item()
            param_infs = torch.isinf(param).sum().item()
            
            if param_nans > 0:
                print(f"  {name}: {param_nans} NaN values")
                nan_params += param_nans
                
            if param_infs > 0:
                print(f"  {name}: {param_infs} Inf values")
                inf_params += param_infs
    
    if nan_params == 0 and inf_params == 0:
        print("  All parameters are finite ✓")
    else:
        print(f"  WARNING: {nan_params} NaN, {inf_params} Inf parameters found!")
    
    print(f"  Total parameters: {total_params:,}")

# Export the functions so they can be imported
__all__ = ['trace_forward', 'enable_tracing', 'disable_tracing', 'reset_tracing', 
           'get_timing_summary', 'check_model_health', 'tracer']

expert_kinds = ["mlp2e", "mlpe", "perc2", "perc2"]

class DoubleMLP(nn.Module):
    """
    E -> 2E -> E with GELU; GPT-2 style init.
    """
    def __init__(self, hidden_size: int, dropout_p: float = 0.1):
        super().__init__()
        self.c_fc   = nn.Linear(hidden_size, 2 * hidden_size)
        self.act    = nn.GELU()
        self.c_proj = nn.Linear(2 * hidden_size, hidden_size)
        self.dropout = nn.Dropout(dropout_p)

        nn.init.normal_(self.c_fc.weight,   mean=0.0, std=0.02)
        nn.init.normal_(self.c_proj.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.c_fc.bias)
        nn.init.zeros_(self.c_proj.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.c_fc(x)      # [B,S,2E]
        x = self.act(x)
        x = self.c_proj(x)    # [B,S,E]
        x = self.dropout(x)
        return x

class ExpertC_Rank2(nn.Module):
    """
    y = biasvec + Σ_{i=1..2} α_i * v_i * GELU( <w_i, x> + b_i )
    Shapes:
      x: [B,T,E] -> s: [B,T,2] -> y: [B,T,E]
    Params: w[2,E], b[2], v[2,E], alpha[2], biasvec[E]
    """
    def __init__(self, hidden_size: int):
        super().__init__()
        E = hidden_size
        self.w = nn.Parameter(torch.empty(2, E))
        self.b = nn.Parameter(torch.zeros(2))
        self.v = nn.Parameter(torch.empty(2, E))
        self.alpha = nn.Parameter(torch.ones(2))
        self.biasvec = nn.Parameter(torch.zeros(E))
        nn.init.normal_(self.w, mean=0.0, std=0.02)
        nn.init.normal_(self.v, mean=0.0, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # s_i = <w_i, x> + b_i -> [B,T,2]
        s = x @ self.w.t() + self.b
        g = F.gelu(s)  # [B,T,2]
        # (alpha_i * g_i) * v_i, sum over i
        y = (self.alpha.view(1,1,2) * g).unsqueeze(-1) * self.v.unsqueeze(0).unsqueeze(0)  # [B,T,2,E]
        y = y.sum(dim=2) + self.biasvec  # [B,T,E]
        return y

class SingleMLP(nn.Module):
    """
    Single MLP block matching GPT-2 architecture but with E->E dimensions
    (instead of the standard E->4E->E)
    """
    def __init__(self, hidden_size: int):
        super().__init__()
        # Standard GPT-2 uses 4*hidden_size, but we use hidden_size for compactness
        self.c_fc = nn.Linear(hidden_size, hidden_size)
        self.c_proj = nn.Linear(hidden_size, hidden_size)
        self.act = nn.GELU()  # GPT-2 uses GELU (actually "gelu_new" but GELU is close)
        self.dropout = nn.Dropout(0.1)
        
        # Initialize weights similar to GPT-2
        nn.init.normal_(self.c_fc.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.c_proj.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.c_fc.bias)
        nn.init.zeros_(self.c_proj.bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [B, S, E]
        returns: [B, S, E]
        """
        x = self.c_fc(x)      # [B, S, E]
        x = self.act(x)       # [B, S, E]
        x = self.c_proj(x)    # [B, S, E]
        x = self.dropout(x)   # [B, S, E]
        return x

class GatingMLP(nn.Module):
    """Gate for selecting among multiple MLP blocks."""
    def __init__(self, hidden_size: int, num_mlps: int, gate_hidden: int = 256):
        super().__init__()
        self.num_mlps = num_mlps
        self.force_uniform = False  # can be toggled externally
        self.net = nn.Sequential(
            nn.Linear(hidden_size, gate_hidden),
            nn.GELU(),
            nn.Linear(gate_hidden, num_mlps)
        )

    def forward(self, x, *, force_uniform: bool | None = None):  # x: [B,S,E]
        """
        Returns logits over MLPs: [B,S,M].
        If force_uniform=True (or self.force_uniform), return all-zero logits
        => softmax is uniform across M, which is what we want for Phase A.
        """
        if force_uniform is None:
            force_uniform = self.force_uniform

        if force_uniform:
            B, S, _ = x.shape
            # zeros -> uniform after softmax; robust to any temperature scaling
            return x.new_zeros(B, S, self.num_mlps)

        return self.net(x)

class MultiMLPLayer(nn.Module):
    def __init__(self, layer_idx: int, hidden_size: int,
                 num_mlps: int = 4, gate_hidden: int = 256,
                 expert_kinds: list[str] | None = None,
                 dropout_p: float = 0.1,
                 exclusive_kinds: list[str] | None = None):   # <— NEW param
        super().__init__()
        self.layer_idx = layer_idx
        self.hidden_size = hidden_size

        # --- experts ---
        kinds = expert_kinds if (expert_kinds and len(expert_kinds) > 0) else ["mlpe"] * num_mlps
        self.expert_kinds = [k.lower() for k in kinds]       # <— STORE
        self.num_mlps = len(self.expert_kinds)
        self.expert_bias = nn.Parameter(torch.zeros(self.num_mlps))

        experts = []
        for k in self.expert_kinds:
            if k in ("mlp2e", "double", "wide2e"):
                experts.append(DoubleMLP(hidden_size, dropout_p))
            elif k in ("mlpe", "single", "e2e"):
                experts.append(SingleMLP(hidden_size))
            elif k in ("perc2", "rank2", "geluperc2"):
                experts.append(ExpertC_Rank2(hidden_size))
            else:
                raise ValueError(f"Unknown expert kind '{k}'")
        self.mlps = nn.ModuleList(experts)

        # optional exclusive subset like ["mlp2e","mlpe"] => force top-1 within this subset
        if exclusive_kinds:
            kset = set([s.lower() for s in exclusive_kinds])
            idxs = [i for i,k in enumerate(self.expert_kinds) if k in kset]
            self.register_buffer("_nonmix_idx", torch.tensor(idxs, dtype=torch.long) if len(idxs) > 0 else None)
        else:
            self.register_buffer("_nonmix_idx", None)

        self.post_mix_alpha = nn.Parameter(torch.tensor(0.5))
        self.gate = GatingMLP(hidden_size, self.num_mlps, gate_hidden)

        self.register_buffer("gate_entropy", torch.zeros(1))
        self.register_buffer("usage_counts", torch.zeros(self.num_mlps, dtype=torch.float32))
        self.register_buffer("selection_counts", torch.zeros(self.num_mlps, dtype=torch.float32))
        self._last_gate_std = None
        self._last_gate_entropy = None

    def get_mlp_stats(self):
        """Get statistics for monitoring"""
        total_usage = self.usage_counts.sum().item()
        total_selections = self.selection_counts.sum().item()
        
        if total_usage > 0:
            usage_percentages = (self.usage_counts / total_usage * 100).tolist()
        else:
            usage_percentages = [0.0] * self.num_mlps
            
        if total_selections > 0:
            selection_percentages = (self.selection_counts / total_selections * 100).tolist()
        else:
            selection_percentages = [0.0] * self.num_mlps
        
        return {
            'layer_idx': self.layer_idx,
            'usage_counts': self.usage_counts.tolist(),
            'usage_percentages': usage_percentages,
            'selection_counts': self.selection_counts.tolist(),
            'selection_percentages': selection_percentages,
            'total_usage': total_usage,
            'total_selections': total_selections,
            'num_mlps': self.num_mlps,
        }
        
    def forward(self, x, *, soft_routing=True, tau=1.0, top_k=1,
                compute_only_selected=True, routing_cfg: dict | None = None):

        # ---- resolve config ----
        if routing_cfg:
            soft_routing = bool(routing_cfg.get("soft_routing", soft_routing))
            tau = float(routing_cfg.get("tau", tau))
            top_k = int(routing_cfg.get("top_k", top_k))
            compute_only_selected = bool(routing_cfg.get("compute_only_selected", compute_only_selected))
            force_uniform = bool(routing_cfg.get("force_uniform_gate", False))
        else:
            force_uniform = False

        B, S, E = x.shape
        M = self.num_mlps

        # ---- exclusive subset: collapse to top-1 within the subset, preserve its mass ----
        gate_logits = self.gate(x, force_uniform=force_uniform)      # [B,S,M]
        gate_logits = gate_logits + self.expert_bias.view(1,1,M)     # apply bias
        probs = F.softmax(gate_logits / max(tau, 1e-6), dim=-1)      # [B,S,M]

        # ---- non-mix logic ----
        nonmix = getattr(self, "_nonmix_idx", None)
        if nonmix is not None and nonmix.numel() > 0:
            B, S, M = probs.shape
            device = probs.device
            all_idx = torch.arange(M, device=device)

            mask_nm = torch.zeros(M, dtype=torch.bool, device=device)
            mask_nm[nonmix] = True
            mix_idx = all_idx[~mask_nm]
            nm_idx  = nonmix

            max_nm  = gate_logits.index_select(-1, nm_idx).max(dim=-1, keepdim=True).values if nm_idx.numel() > 0 else None
            max_mix = gate_logits.index_select(-1, mix_idx).max(dim=-1, keepdim=True).values if mix_idx.numel() > 0 else None

            if nm_idx.numel() > 0 and (max_mix is None):
                choose_nm = torch.ones(B, S, 1, dtype=torch.bool, device=device)
            elif nm_idx.numel() == 0:
                choose_nm = torch.zeros(B, S, 1, dtype=torch.bool, device=device)
            else:
                choose_nm = (max_nm >= max_mix)  # [B,S,1]

            # Case A: non-mix dominates → route to single non-mix winner
            if nm_idx.numel() > 0:
                nm_logits = gate_logits.index_select(-1, nm_idx)           # [B,S,|NM|]
                nm_winner_abs = nm_idx[nm_logits.argmax(dim=-1)]           # [B,S]
                probs_nm_full = torch.zeros_like(probs).scatter(
                    -1, nm_winner_abs.unsqueeze(-1), 1.0
                )
            else:
                probs_nm_full = torch.zeros_like(probs)

            # Case B: mix dominates → drop non-mix; renormalize only over mix set
            if mix_idx.numel() > 0:
                probs_mix = probs.index_select(-1, mix_idx)                 # [B,S,|MIX|]
                mass_mix  = probs_mix.sum(dim=-1, keepdim=True)             # [B,S,1]
                probs_mix = probs_mix / (mass_mix + 1e-9)
                probs_mix_full = torch.zeros_like(probs).scatter(
                    -1, mix_idx.view(1,1,-1).expand(B,S,-1), probs_mix
                )
            else:
                probs_mix_full = torch.zeros_like(probs)

            choose_nm_f = choose_nm.float()
            probs = probs_nm_full * choose_nm_f + probs_mix_full * (1.0 - choose_nm_f)

        # stats (soft probs are the canonical stats everywhere)
        with torch.no_grad():
            self._last_gate_std = probs.float().std(dim=-1).mean().item()
            p = probs.clamp_min(1e-8)
            self._last_gate_entropy = (-(p * p.log()).sum(dim=-1)).mean().item()

        if soft_routing:
            # (optional) sparse-soft via top-k masking on probs
            if top_k < M:
                topv, topi = torch.topk(probs, k=top_k, dim=-1)
                mask = torch.zeros_like(probs).scatter_(-1, topi, 1.0)
                weights = probs * mask
                weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-9)
            else:
                weights = probs

            outputs = [mlp(x) for mlp in self.mlps]                 # M × [B,S,E]
            all_out = torch.stack(outputs, dim=-1)                  # [B,S,E,M]
            mixed = (all_out * weights.unsqueeze(-2)).sum(dim=-1)   # [B,S,E]
            mixed = self.post_mix_alpha * mixed

            if self.training:
                with torch.no_grad():
                    self.usage_counts.add_(probs.sum(dim=(0,1)).to(self.usage_counts.dtype))
                    sel = F.one_hot(probs.argmax(dim=-1), num_classes=M).sum(dim=(0,1))
                    self.selection_counts.add_(sel.to(self.selection_counts.dtype))
                    ent = (-(probs.clamp_min(1e-9).log() * probs).sum(dim=-1)).mean()
                    self.gate_entropy.add_(ent.to(self.gate_entropy.device))

            return mixed, probs
        else:
            # hard/sparse path: pick top_k, compute only selected if requested
            topv, topi = torch.topk(probs, k=min(top_k, M), dim=-1)
            if compute_only_selected:
                outs = []
                for m_idx, mlp in enumerate(self.mlps):
                    mask = (topi == m_idx).any(dim=-1, keepdim=False).float().unsqueeze(-1)  # [B,S,1]
                    if mask.any():
                        outs.append( mlp(x) * mask )
                    else:
                        outs.append( torch.zeros_like(x) )
                mixed = torch.stack(outs, dim=-1).sum(dim=-1)
            else:
                outputs = [mlp(x) for mlp in self.mlps]
                all_out = torch.stack(outputs, dim=-1)
                hard_w = torch.zeros_like(probs).scatter(-1, topi, 1.0)
                hard_w = hard_w / (hard_w.sum(dim=-1, keepdim=True) + 1e-9)
                mixed = (all_out * hard_w.unsqueeze(-2)).sum(dim=-1)

            mixed = self.post_mix_alpha * mixed
            return mixed, probs

# Simple attention mechanism (GPT-2 compatible)
class GPT2Attention(nn.Module):
    """GPT-2 compatible multi-head attention"""
    def __init__(self, config):
        super().__init__()
        self.num_heads = config.n_head
        self.head_dim = config.n_embd // config.n_head
        self.scale = self.head_dim ** -0.5
        
        # Combined QKV projection like GPT-2
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=True)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=True)
        self.attn_dropout = nn.Dropout(getattr(config, 'attn_pdrop', 0.1))
        self.resid_dropout = nn.Dropout(getattr(config, 'resid_pdrop', 0.1))
        
        # Register causal mask as BOOLEAN
        self.register_buffer(
            "bias",
            torch.tril(torch.ones(config.n_positions, config.n_positions, dtype=torch.bool)).view(
                1, 1, config.n_positions, config.n_positions
            ),
            persistent=False
        )
        
    def _attn(self, q, k, v, attention_mask=None):
        # Compute attention scores
        attn_weights = torch.matmul(q, k.transpose(-1, -2)) * self.scale
        
        # Apply causal mask - now properly boolean
        seq_len = q.size(-2)
        causal_mask = self.bias[:, :, :seq_len, :seq_len]
        attn_weights = attn_weights.masked_fill(~causal_mask, -1e4)
        
        # Apply attention mask if provided
        if attention_mask is not None:
            # attention_mask: [B, S] -> [B, 1, 1, S]
            mask = attention_mask[:, None, None, :]
            attn_weights = attn_weights.masked_fill(mask == 0, -1e4)
        
        # Softmax and dropout
        attn_weights = F.softmax(attn_weights, dim=-1)
        attn_weights = self.attn_dropout(attn_weights)
        
        # Apply to values
        attn_output = torch.matmul(attn_weights, v)
        return attn_output, attn_weights
        
    def forward(self, hidden_states, attention_mask=None, **kwargs):
        B, S, E = hidden_states.shape
        
        # Compute Q, K, V
        qkv = self.c_attn(hidden_states)
        q, k, v = qkv.split(E, dim=-1)
        
        # Reshape for multi-head
        q = q.view(B, S, self.num_heads, self.head_dim).transpose(1, 2)  # [B, H, S, D]
        k = k.view(B, S, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, S, self.num_heads, self.head_dim).transpose(1, 2)
        
        # Attention
        attn_output, attn_weights = self._attn(q, k, v, attention_mask)
        
        # Reshape back
        attn_output = attn_output.transpose(1, 2).contiguous().view(B, S, E)
        
        # Output projection
        attn_output = self.c_proj(attn_output)
        attn_output = self.resid_dropout(attn_output)
        
        return (attn_output,)

class CustomGPT2Block(nn.Module):
    """GPT-2 block with Multi-MLP layer replacing standard MLP"""
    def __init__(self, config, layer_idx: int, num_mlps: int = 4,
                 expert_kinds: list[str] | None = None):   # <--- NEW
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.n_embd, eps=getattr(config, 'layer_norm_epsilon', 1e-5))
        self.attn = GPT2Attention(config)
        self.ln_2 = nn.LayerNorm(config.n_embd, eps=getattr(config, 'layer_norm_epsilon', 1e-5))
        self.mlp_dropout = nn.Dropout(getattr(config, 'resid_pdrop', 0.1))

        self.mlp = MultiMLPLayer(
            layer_idx=layer_idx,
            hidden_size=config.n_embd,
            num_mlps=num_mlps,
            gate_hidden=getattr(config, "gate_hidden", 256),
            expert_kinds=expert_kinds,                          # <--- pass through
            dropout_p=getattr(config, "resid_pdrop", 0.1),
        )

    def forward(
        self,
        hidden_states,
        layer_past=None,
        attention_mask=None,
        head_mask=None,
        use_cache: bool = False,
        output_attentions: bool = False,
        # routing knobs (defaults kept for BC)
        soft_routing: bool = True,
        tau: float = 1.0,
        top_k: int = 1,
        compute_only_selected: bool = True,
        # NEW: per-call routing config dict
        routing_cfg: dict | None = None,
    ):
        residual = hidden_states
        hidden_states = self.ln_1(hidden_states)

        attn_outputs = self.attn(hidden_states, attention_mask=attention_mask)
        attn_out = attn_outputs[0]
        hidden_states = attn_out + residual

        residual = hidden_states
        hidden_states = self.ln_2(hidden_states)

        # ---- merge config: routing_cfg overrides the kwargs above ----
        if routing_cfg is not None:
            soft_routing = bool(routing_cfg.get("soft_routing", soft_routing))
            tau = float(routing_cfg.get("tau", tau))
            top_k = int(routing_cfg.get("top_k", top_k))
            compute_only_selected = bool(routing_cfg.get("compute_only_selected", compute_only_selected))
            force_uniform_gate = bool(routing_cfg.get("force_uniform_gate", False))
        else:
            force_uniform_gate = False

        # Build a single config dict to pass to the MLP (per-call, no state leak)
        mlp_cfg = {
            "soft_routing": soft_routing,
            "tau": tau,
            "top_k": top_k,
            "compute_only_selected": compute_only_selected,
            "force_uniform_gate": force_uniform_gate,  # Phase A: set True from the trainer
        }

        # Call the MLP with routing_cfg (your MultiMLPLayer.forward now accepts this)
        mlp_out, gate_weights = self.mlp(
            hidden_states,
            routing_cfg=mlp_cfg,
        )

        mlp_out = self.mlp_dropout(mlp_out)
        hidden_states = mlp_out + residual

        outputs = (hidden_states,)
        if use_cache:
            outputs += (None,)
        if output_attentions:
            outputs += (None,)
        return outputs

class MultiMLPGPT2Model(nn.Module):
    def __init__(self, config, use_pretrained=False, pretrained_model=None,
                 num_mlps=2, expert_kinds: list[str] | None = None):   # <--- NEW
        super().__init__()
        self.config = config
        self.num_mlps = num_mlps
        self.expert_kinds = expert_kinds

        print(f"Creating Multi-MLP GPT2 model")

        self.wte = nn.Embedding(config.vocab_size, config.n_embd)
        self.wpe = nn.Embedding(config.n_positions, config.n_embd)
        self.ln_f = nn.LayerNorm(config.n_embd, eps=getattr(config, 'layer_norm_epsilon', 1e-5))
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        self.h = nn.ModuleList([
            CustomGPT2Block(config, layer_idx=i,
                            num_mlps=num_mlps,
                            expert_kinds=expert_kinds)          # <--- pass through
            for i in range(config.n_layer)
        ])
       
        # Initialize weights BEFORE tying
        self.apply(self._init_weights)
        if use_pretrained and pretrained_model:
            self._load_pretrained_backbone(pretrained_model)
    
        # Tie LM head weights to token embeddings (after initialization)
        self.lm_head.weight = self.wte.weight
        print("Tied LM head weights to token embeddings")
        
        print(f"Initialized {config.n_layer} layers with {num_mlps} perceptrons each")


    @staticmethod
    def _init_perc2_from_hf(expert: ExpertC_Rank2, hf_mlp):
        W1 = hf_mlp.c_fc.weight.data    # [H,E]
        b1 = hf_mlp.c_fc.bias.data      # [H]
        W2 = hf_mlp.c_proj.weight.data  # [E,H]
        b2 = hf_mlp.c_proj.bias.data    # [E]
        init_rank2_from_hf(expert, W1, b1, W2, b2)

    def _load_pretrained_backbone(self, name: str):
        """
        Load GPT-2 backbone (embeddings, layer norms, attention) from HF weights
        and copy them into this model. Skips our Multi-MLP blocks.
        """
        print(f"Loading GPT-2 backbone from '{name}' (skipping Multi-MLP weights)")
        hf = GPT2LMHeadModel.from_pretrained(name)  # <-- HF model, not our class
        sd = hf.state_dict()
        own = self.state_dict()

        def copy_if_exists(dst_key: str, src_key: str):
            if src_key in sd and dst_key in own:
                if own[dst_key].shape == sd[src_key].shape:
                    with torch.no_grad():
                        own[dst_key].copy_(sd[src_key])

        # --- embeddings & final layer norm ---
        copy_if_exists("wte.weight", "transformer.wte.weight")
        copy_if_exists("wpe.weight", "transformer.wpe.weight")
        copy_if_exists("ln_f.weight", "transformer.ln_f.weight")
        copy_if_exists("ln_f.bias",   "transformer.ln_f.bias")

        # --- per-layer attention + LNs (skip our MLPs entirely) ---
        n = min(self.config.n_layer, hf.transformer.config.n_layer)
        for i in range(n):
            # layer norms
            copy_if_exists(f"h.{i}.ln_1.weight", f"transformer.h.{i}.ln_1.weight")
            copy_if_exists(f"h.{i}.ln_1.bias",   f"transformer.h.{i}.ln_1.bias")
            copy_if_exists(f"h.{i}.ln_2.weight", f"transformer.h.{i}.ln_2.weight")
            copy_if_exists(f"h.{i}.ln_2.bias",   f"transformer.h.{i}.ln_2.bias")

            # attention (QKV + out proj)
            copy_if_exists(f"h.{i}.attn.c_attn.weight", f"transformer.h.{i}.attn.c_attn.weight")
            copy_if_exists(f"h.{i}.attn.c_attn.bias",   f"transformer.h.{i}.attn.c_attn.bias")
            copy_if_exists(f"h.{i}.attn.c_proj.weight", f"transformer.h.{i}.attn.c_proj.weight")
            copy_if_exists(f"h.{i}.attn.c_proj.bias",   f"transformer.h.{i}.attn.c_proj.bias")

    def iter_backbone_modules(self):
        for i, blk in enumerate(self.h):
            yield f"h.{i}.ln_1", blk.ln_1
            yield f"h.{i}.attn", blk.attn
            yield f"h.{i}.ln_2", blk.ln_2

    def iter_gate_modules(self):
        for i, blk in enumerate(self.h):
            yield f"h.{i}.mlp.gate", blk.mlp.gate

    def iter_mlp_modules(self):
        for i, blk in enumerate(self.h):
            for j, m in enumerate(blk.mlp.mlps):
                yield f"h.{i}.mlp.mlps.{j}", m

    def set_requires_grad(self, *, backbone=None, gates=None, mlps=None, lm_head=None, embeddings=None):
        def _set(mods, flag):
            if flag is None: return
            for _, m in mods:
                for p in m.parameters(): p.requires_grad = bool(flag)

        if embeddings is not None:
            for p in list(self.wte.parameters()) + list(self.wpe.parameters()):
                p.requires_grad = bool(embeddings)
        if lm_head is not None:
            for p in self.lm_head.parameters():
                p.requires_grad = bool(lm_head)

        _set(self.iter_backbone_modules(), backbone)
        _set(self.iter_gate_modules(), gates)
        _set(self.iter_mlp_modules(), mlps)

    def parameter_groups(self, lr_backbone=0.0, lr_gates=0.0, lr_mlps=0.0, lr_lm=0.0, weight_decay=0.01):
        groups = []
        def _add(mods, lr):
            params = []
            for _, m in mods:
                params += list(m.parameters())
            if params:
                groups.append({"params": [p for p in params if p.requires_grad], "lr": lr, "weight_decay": weight_decay})
        # embeddings & lm
        emb_params = list(self.wte.parameters()) + list(self.wpe.parameters())
        if any(p.requires_grad for p in emb_params):
            groups.append({"params": [p for p in emb_params if p.requires_grad], "lr": lr_backbone, "weight_decay": weight_decay})
        if any(p.requires_grad for p in self.lm_head.parameters()):
            groups.append({"params": [p for p in self.lm_head.parameters() if p.requires_grad], "lr": lr_lm, "weight_decay": weight_decay})
        # rest
        _add(self.iter_backbone_modules(), lr_backbone)
        _add(self.iter_gate_modules(), lr_gates)
        _add(self.iter_mlp_modules(), lr_mlps)
        return [g for g in groups if len(g["params"]) > 0]

    def _prepare_attention_mask(self, attention_mask, input_ids, dtype):
        if attention_mask is None:
            return None
        # Simple binary mask for our simplified attention
        return attention_mask.to(input_ids.device)

    def _init_weights(self, module):
        """Initialize weights for all components"""
        if isinstance(module, (nn.Linear, nn.Embedding)):
            module.weight.data.normal_(mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)

    def get_layer_stats(self):
        """Get statistics for all layers"""
        stats = {}
        for i, layer in enumerate(self.h):
            stats[f'layer_{i}'] = layer.mlp.get_mlp_stats()
        return stats

    def set_routing_mode(self, layer_configs):
        """
        Set routing mode for each layer
        layer_configs: dict mapping layer_idx to config dict with keys:
            - soft_routing: bool
            - tau: float
            - top_k: int
            - compute_only_selected: bool
        """
        self.layer_configs = layer_configs

    # @trace_forward("MultiMLPGPT2Model")
    def forward(
        self,
        input_ids,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        use_cache=None,
        output_attentions=False,
        output_hidden_states=False,
        return_dict=None,
        labels=None,
        global_routing_config=None,
    ):
        # ---- defaults / config ----
        if return_dict is None:
            return_dict = getattr(self.config, "use_return_dict", True)
        if use_cache is None:
            use_cache = getattr(self.config, "use_cache", True)

        # Never cache during supervised/KD training
        if labels is not None:
            use_cache = False

        # Friendly default routing; Phase A can pass {"force_uniform_gate": True}
        if global_routing_config is None:
            global_routing_config = {
                "soft_routing": True,
                "tau": 1.2,
                "top_k": 1,
                "compute_only_selected": False,
                "force_uniform_gate": False,
            }

        # ---- shapes & ids ----
        bsz, seq_len = input_ids.shape
        if attention_mask is None:
            attention_mask = torch.ones(bsz, seq_len, dtype=torch.long, device=input_ids.device)
        if position_ids is None:
            position_ids = torch.arange(seq_len, dtype=torch.long, device=input_ids.device).unsqueeze(0).expand(bsz, -1)

        # ---- embeddings ----
        inputs_embeds   = self.wte(input_ids)        # [B,S,E]
        position_embeds = self.wpe(position_ids)     # [B,S,E]
        hidden_states   = inputs_embeds + position_embeds

        # ---- extended attention mask ----
        extended_mask = self._prepare_attention_mask(attention_mask, input_ids, hidden_states.dtype)

        # ---- collectors ----
        presents = () if use_cache else None
        all_hidden_states = () if output_hidden_states else None
        all_attentions    = () if output_attentions else None

        # ---- transformer blocks ----
        for i, block in enumerate(self.h):
            if output_hidden_states:
                all_hidden_states = all_hidden_states + (hidden_states,)

            # Merge per-layer override onto the global config
            layer_cfg = dict(global_routing_config)
            per_layer_overrides = getattr(self, "layer_configs", {}).get(i, None)
            if per_layer_overrides:
                layer_cfg.update(per_layer_overrides)

            outputs = block(
                hidden_states,
                layer_past=(past_key_values[i] if past_key_values is not None else None),
                attention_mask=extended_mask,
                use_cache=use_cache,
                output_attentions=output_attentions,
                routing_cfg=layer_cfg,  # <-- single dict passed down
            )

            # expected: (hidden_states, present?, attn_weights?)
            hidden_states = outputs[0]

            if use_cache:
                presents = presents + ((outputs[1] if len(outputs) > 1 else None),)

            if output_attentions:
                attn_idx = 2 if use_cache else 1
                all_attentions = all_attentions + ((outputs[attn_idx] if len(outputs) > attn_idx else None),)

        # ---- final norm & LM head ----
        hidden_states = self.ln_f(hidden_states)
        if output_hidden_states:
            all_hidden_states = all_hidden_states + (hidden_states,)

        logits = self.lm_head(hidden_states)  # [B,S,V]

        # ---- loss (shifted) ----
        loss = None
        if labels is not None:
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss_fct = nn.CrossEntropyLoss(ignore_index=-100)
            loss = loss_fct(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))

        # If we "cached" only Nones, return None for past_key_values
        if use_cache and presents is not None:
            past_out = presents if any(p is not None for p in presents) else None
        else:
            past_out = None

        # ---- outputs ----
        if not return_dict:
            out = (logits,)
            if past_out is not None:
                out = out + (past_out,)
            if output_hidden_states:
                out = out + (all_hidden_states,)
            if output_attentions:
                out = out + (all_attentions,)
            if loss is not None:
                out = (loss,) + out
            return out

        from transformers.modeling_outputs import CausalLMOutputWithPast
        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=past_out,
            hidden_states=all_hidden_states,
            attentions=all_attentions,
        )

    @staticmethod
    def create_multi_lp_model(config_name="gpt2", num_mlps=2, expert_kinds: list[str] | None = None):
        """Factory function to create Multi-MLP model"""
        config = GPT2Config.from_pretrained(config_name)
        config.num_mlps = num_mlps

        model = MultiMLPGPT2Model(
            config=config,
            use_pretrained=False,
            pretrained_model=config_name,
            num_mlps=num_mlps,
            expert_kinds=expert_kinds,    # <--- pass through
        )
        return model, config

class MultiMLPTrainer:
    """Simplified trainer class for Multi-MLP models"""
    
    def __init__(self, model, tokenizer, device):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.global_step = 0
        
    def train_step(self, batch, optimizer):
        """Simple training step - just forward/backward, no phase logic"""
        self.model.train()
        device = self.device

        # Move batch to device
        input_ids = batch["input_ids"].to(device)
        labels = batch.get("labels", input_ids).to(device)
        attention_mask = batch.get("attention_mask")
        attention_mask = attention_mask.to(device) if attention_mask is not None else None

        # Forward pass
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
            return_dict=True,
            use_cache=False,
            output_attentions=False,
        )
        
        loss = outputs.loss
        return {"total_loss": float(loss.detach().item())}

    def get_all_layer_stats(self):
        """Get routing statistics for all layers"""
        return self.model.get_layer_stats()

# Example usage functions
def get_example_commands():
    """Return example command line usage"""
    return [
        "# Soft routing (default)",
        "python multi_lp_training.py --soft_routing=true --tau=1.0 --top_k=2 --compute_only_selected=false",
        "",
        "# Hard routing", 
        "python multi_lp_training.py --soft_routing=false --tau=0.3 --top_k=1 --compute_only_selected=true",
        "",
        "# Different learning rates",
        "python multi_lp_training.py --lr=5e-5 --gate_lr=1e-4 --head_lr=1e-4",
        "",
        "# Resume training",
        "python multi_lp_training.py --resume=path/to/checkpoint.pt --soft_routing=false",
    ]

def print_example_usage():
    """Print example command line usage"""
    print("\n=== Example Usage ===")
    for line in get_example_commands():
        print(line)
    print()

@torch.no_grad()
def init_rank2_from_hf(expert: ExpertC_Rank2, W1, b1, W2, b2):
    """
    Project the HF MLP (W2,GELU,W1,biases) onto 2 rank-1 components via SVD of M=W2@W1.
    """
    E = W2.shape[0]
    M = W2 @ W1                              # [E,E]
    U, S, Vh = torch.linalg.svd(M, full_matrices=False)

    # Top-2 components (u_i, s_i, v_i)
    for i in range(2):
        u_i = U[:, i]                        # [E]
        s_i = S[i].item()
        v_i = Vh[i, :]                       # [E]
        expert.w[i].copy_(v_i)               # input projection
        expert.v[i].copy_(u_i)               # output shaping
        # scale to roughly match gain; 2.0 offsets GELU’s ~0.5 around 0
        expert.alpha[i].fill_( 2.0 * s_i / (v_i.norm() + 1e-8) )

    u_bias = W2 @ b1                         # [E]
    expert.b.copy_( torch.tensor([u_bias.mean().item(), u_bias.mean().item()]) )
    expert.biasvec.copy_( b2 + 0.5 * u_bias / E )

@torch.no_grad()
def init_expertC_from_hf_rank2(expert: ExpertC_Rank2, W1, b1, W2, b2):
    M = W2 @ W1
    U, S, Vh = torch.linalg.svd(M, full_matrices=False)
    for i in range(2):
        u = U[:, i]
        v = Vh[i, :]
        s = S[i].item()
        expert.w[i].copy_(v)
        expert.v[i].copy_(u)
        expert.alpha[i].fill_( 2.0 * s / (v.norm() + 1e-8) )
    u_bias = W2 @ b1
    expert.b.copy_( torch.tensor([u_bias.mean().item(), u_bias.mean().item()]) )
    expert.biasvec.copy_( b2 + 0.5 * u_bias / u_bias.shape[0] )

@torch.no_grad()
def init_perc_from_mlp_svd(perc_module, W1, b1, W2, b2):
    E = W2.shape[0]
    M = W2 @ W1               # [E, E]

    # Top-1 SVD of M
    # torch.linalg.svd: M = U @ diag(S) @ Vh
    U, S, Vh = torch.linalg.svd(M, full_matrices=False)
    u = U[:, 0]               # [E]
    s1 = S[0].item()          # scalar
    v = Vh[0, :]              # [E]

    # Choose w along v; choose alpha to reflect overall gain
    w = v.clone()
    alpha = 2.0 * s1 / (w.norm(p=2).item() + 1e-8)  # "2.0" offsets the GELU ~0.5 linear factor

    # Bias handling
    u_bias = (W2 @ b1)        # [E]
    b_scalar = u_bias.mean().item()
    biasvec = b2 + 0.5 * u_bias / E

    perc_module.w.copy_(w)
    perc_module.b.fill_(b_scalar)
    perc_module.scale.fill_(alpha)
    perc_module.biasvec.copy_(biasvec)

@torch.no_grad()
def init_perc_from_mlp_linearize(perc_module,  # your GELUPerceptron(E)
                                 W1, b1, W2, b2):
    """
    W1: [H, E], b1: [H]
    W2: [E, H], b2: [E]
    Initializes perc_module.{w,b,scale,biasvec}.
    """
    E = W2.shape[0]         # hidden size
    H = W1.shape[0]         # inner width (2E or 4E)

    # 1) Contract the effective linear term: M = W2 @ W1 -> [E, E]
    M = W2 @ W1             # [E, E]
    w = M.mean(dim=0)       # [E]  (row-average collapse)

    # 2) Contract the bias-through-MLP term: u = W2 @ b1 -> [E]
    u = W2 @ b1             # [E]
    b_scalar = u.mean().item()  # scalar

    # 3) alpha & biasvec
    # Start with alpha ≈ 1.0 (GELU linear region ~ 0.5 is already considered implicitly)
    alpha = 1.0

    # You can absorb part of u into biasvec for a closer match:
    biasvec = b2 + 0.5 * u / E

    # 4) Optional normalization to keep magnitudes tame:
    # Scale w so that alpha * 0.5 * ||w|| has similar average magnitude to rows of M
    target = M.abs().mean().item()
    denom  = (w.abs().mean().item() + 1e-8)
    scale_fix = target / denom
    w = w * scale_fix
    # Adjust alpha inversely to keep product similar
    alpha = alpha / max(scale_fix, 1e-8)

    # 5) Load into perceptron
    perc_module.w.copy_(w)
    perc_module.b.fill_(b_scalar)
    perc_module.scale.fill_(alpha)
    perc_module.biasvec.copy_(biasvec)

if __name__ == "__main__":
    print_example_usage()