
import warnings
import torch
import torch.nn.functional as F
import torch.nn as nn
import math
from typing import List, Optional, Tuple, Union, Any, Dict
from transformers.cache_utils import Cache, DynamicCache
from flash_attn import flash_attn_func

layer_importance_scores = {}
layer_budget_allocated = False


class DynamicCacheSplitHeadFlatten(Cache):
    def __init__(self) -> None:
        super().__init__()
        self.key_cache: List[List[torch.Tensor]] = []
        self.value_cache: List[List[torch.Tensor]] = []
        self._seen_tokens = 0

    def __len__(self):
        return len(self.key_cache)

    def __iter__(self):
        for layer_idx in range(len(self)):
            yield (tuple(self.key_cache[layer_idx]), tuple(self.value_cache[layer_idx]))

    def __getitem__(self, layer_idx: int) -> Tuple[Tuple[torch.Tensor], Tuple[torch.Tensor]]:
        if layer_idx < len(self):
            return (tuple(self.key_cache[layer_idx]), tuple(self.value_cache[layer_idx]))
        else:
            raise KeyError(f"Cache only has {len(self)} layers, attempted to access layer with index {layer_idx}")

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        if len(self.key_cache) <= layer_idx:
            self.key_cache.append(key_states)
            self.value_cache.append(value_states)
        else:
            assert self.key_cache[layer_idx].dim() == 2
            bs, head, seqlen, dim = key_states.shape
            assert bs == 1 and seqlen == 1
            
            head_lens = cache_kwargs["head_lens"]
            cu_klen = cache_kwargs["cu_klen"]

            from tiny_api_cuda import update_flatten_view
            new_key_cache = update_flatten_view(
                self.key_cache[layer_idx].view(-1, dim), 
                key_states.view(-1, dim), 
                head_lens, 
                cu_klen
            )
            new_value_cache = update_flatten_view(
                self.value_cache[layer_idx].view(-1, dim), 
                value_states.view(-1, dim), 
                head_lens, 
                cu_klen
            )
            
            self.key_cache[layer_idx] = new_key_cache
            self.value_cache[layer_idx] = new_value_cache

        return self.key_cache[layer_idx], self.value_cache[layer_idx]

    def get_seq_length(self, layer_idx: Optional[int] = 0) -> int:
        if len(self.key_cache) <= layer_idx:
            return 0
        return 1

    def get_max_length(self) -> Optional[int]:
        return None

    def to_legacy_cache(self) -> Tuple[Tuple[torch.Tensor], Tuple[torch.Tensor]]:
        legacy_cache = ()
        for layer_idx in range(len(self)):
            legacy_cache += ((self.key_cache[layer_idx], self.value_cache[layer_idx]),)
        return legacy_cache

    @classmethod
    def from_legacy_cache(cls, past_key_values: Optional[Tuple[Tuple[torch.FloatTensor]]] = None) -> "DynamicCacheSplitHeadFlatten":
        cache = cls()
        if past_key_values is not None:
            for layer_idx in range(len(past_key_values)):
                key_states, value_states = past_key_values[layer_idx]
                cache.update(key_states, value_states, layer_idx)
        return cache


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)


class ResKVCluster:
    def __init__(
        self, 
        window_size: int = 32,
        kernel_size: int = 7,
        pooling: str = 'maxpool',
        base_capacity: int = None,
        chunk_size: int = 1,
        layer_idx: int = None,
        num_hidden_layers: int = None,
        pyram_mode: bool = False,
        pyram_beta: int = 20,
        gqa_support: bool = False,
        num_key_value_groups: int = 1,
        gqa_func: str = None,
        global_sort: bool = True,
    ):
        self.window_size = window_size
        self.kernel_size = kernel_size
        self.pooling = pooling
        self.base_capacity = base_capacity
        self.chunk_size = chunk_size
        
        self.layer_idx = layer_idx
        self.num_hidden_layers = num_hidden_layers
        
        self.pyram_mode = pyram_mode
        self.pyram_beta = pyram_beta
        self.layer_importance = 0.0
        self.adjusted_capacity = base_capacity
        
        self.gqa_support = gqa_support
        self.num_key_value_groups = num_key_value_groups
        self.gqa_func = gqa_func
        
        self.global_sort = global_sort
        
        self.head_lens = None
        self.max_seqlen_k = 0
        self.klen_sum = 0
        self.cu_klen = 0
        self.cu_offset = None
        self.cu_headlens = None
        self.cu_qlen = None
        self.qlen_sum = 0
        self.layer_qlens = None
        
        if self.gqa_support:
            assert gqa_func is not None, "gqa_func should not be None"
            assert gqa_func in ['max', 'mean'], "gqa_func should be in ['max', 'mean']"
            if self.num_key_value_groups == 1:
                warnings.warn("gqa_support is enabled, but num_key_value_groups is 1")

    def compute_attention_weights(self, key_states: torch.Tensor, query_states: torch.Tensor) -> torch.Tensor:
        bsz, num_heads, q_len, head_dim = query_states.shape
        
        attn_weights = torch.matmul(
            query_states[..., -self.window_size:, :], 
            key_states.transpose(2, 3)
        ) / math.sqrt(head_dim)
        
        mask = torch.full(
            (self.window_size, self.window_size), 
            torch.finfo(attn_weights.dtype).min,
            device=attn_weights.device
        )
        mask_cond = torch.arange(mask.size(-1), device=attn_weights.device)
        mask.masked_fill_(mask_cond < (mask_cond + 1).view(mask.size(-1), 1), 0)
        attention_mask = mask[None, None, :, :]
        
        attn_weights[:, :, -self.window_size:, -self.window_size:] += attention_mask
        
        attn_weights = F.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)
        
        attn_weights = F.max_pool1d(
            attn_weights.squeeze(0), 
            kernel_size=self.kernel_size,
            padding=self.kernel_size // 2,
            stride=1
        ).unsqueeze(0)
    
        return attn_weights

    def compute_layer_importance(self, chunk_scores: torch.Tensor) -> float:
        mean_score = chunk_scores.mean().item()
        importance = mean_score 
        
        return importance

    def _allocate_layer_budgets(self) -> int:
        global layer_importance_scores
        
        layer_indices = sorted(layer_importance_scores.keys())
        importances = torch.tensor([layer_importance_scores[idx] for idx in layer_indices])
        
        total_importance = importances.sum().item()
        
        if total_importance == 0:
            return self.base_capacity
        
        total_budget = self.num_hidden_layers * self.base_capacity
        
        importance_weights = torch.softmax(importances / self.pyram_beta, dim=0)
        
        layer_budgets = (importance_weights * total_budget).long()
        
        budget_diff = total_budget - layer_budgets.sum().item()
        if budget_diff != 0:
            max_importance_idx = importances.argmax().item()
            layer_budgets[max_importance_idx] += budget_diff
        
        current_layer_budget = layer_budgets[self.layer_idx].item()
        
        print(f"Layer {self.layer_idx}: importance={self.layer_importance:.4f}, "
              f"budget={current_layer_budget} (base={self.base_capacity})", flush=True)
        
        return current_layer_budget

    def compute_deviation_scores(
        self, 
        attn_weights: torch.Tensor, 
        value_states: torch.Tensor
    ) -> torch.Tensor:
        bsz, num_heads, seq_len, head_dim = value_states.shape
        
        pad_len = (self.chunk_size - (seq_len % self.chunk_size)) % self.chunk_size
        if pad_len > 0:
            value_states_padded = F.pad(value_states, (0, 0, 0, pad_len))
            attn_weights_padded = F.pad(attn_weights, (0, pad_len))
        else:
            value_states_padded = value_states
            attn_weights_padded = attn_weights
        
        padded_len = seq_len + pad_len
        num_chunks = padded_len // self.chunk_size
        
        value_chunks = value_states_padded.view(bsz, num_heads, num_chunks, self.chunk_size, head_dim)
        
        chunk_value_mean = value_chunks.mean(dim=3)
        
        chunk_scores = torch.zeros((num_heads, num_chunks), device=value_states.device, dtype=value_states.dtype)
        
        for i in range(self.window_size):
            weight_i = attn_weights_padded[:, :, i, :]
            
            O_i = torch.sum(
                weight_i.unsqueeze(-1) * value_states_padded, 
                dim=2
            )
            
            weight_chunks = weight_i.view(bsz, num_heads, num_chunks, self.chunk_size)
            A_ik = weight_chunks.sum(dim=3)
            
            deviation = chunk_value_mean - O_i.unsqueeze(2)
            deviation_norm = torch.norm(deviation, p=2, dim=-1)
            
            current_step_score = (A_ik * deviation_norm).squeeze(0)
            chunk_scores = torch.max(chunk_scores, current_step_score)
        return chunk_scores, num_chunks, pad_len

    def _init_metadata(self, num_heads: int, k_lens: List[int], klen_sum: int, max_seqlen_k: int, device: torch.device):
        self.head_lens = torch.tensor(k_lens, dtype=torch.int32, device=device)
        self.klen_sum = klen_sum
        self.max_seqlen_k = max_seqlen_k
        self.cu_headlens = torch.cumsum(self.head_lens, dim=0, dtype=torch.int32)
        
        self.cu_klen = self.cu_headlens - self.head_lens
        self.cu_klen = torch.cat(
            [self.cu_klen, torch.tensor([self.klen_sum], dtype=torch.int32, device=device)], 
            dim=0
        )
        
        if self.gqa_support:
            effective_heads = num_heads // self.num_key_value_groups
            self.layer_qlens = torch.ones(effective_heads, dtype=torch.int32, device=device)
            self.qlen_sum = effective_heads
            self.cu_offset = torch.arange(0, effective_heads + 1, dtype=torch.int32, device=device)
            self.cu_head_offset = torch.arange(1, effective_heads + 1, dtype=torch.int32, device=device)
        else:
            self.layer_qlens = torch.ones(num_heads, dtype=torch.int32, device=device)
            self.qlen_sum = num_heads
            self.cu_offset = torch.arange(0, num_heads + 1, dtype=torch.int32, device=device)
            self.cu_head_offset = torch.arange(1, num_heads + 1, dtype=torch.int32, device=device)
        
        self.cu_qlen = torch.cumsum(self.layer_qlens, dim=0, dtype=torch.int32) - self.layer_qlens
        self.cu_qlen = torch.cat(
            [self.cu_qlen, torch.tensor([self.qlen_sum], dtype=torch.int32, device=device)], 
            dim=0
        )

    def update_kv(
        self, 
        origin_key_states: torch.Tensor, 
        query_states: torch.Tensor, 
        origin_value_states: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        key_states = repeat_kv(origin_key_states, self.num_key_value_groups)
        value_states = repeat_kv(origin_value_states, self.num_key_value_groups)
        
        _device = key_states.device
        bsz, num_heads, q_len, head_dim = query_states.shape
        
        if self.adjusted_capacity >= q_len:
            self._init_metadata(num_heads, [q_len] * num_heads, q_len * num_heads, q_len, _device)
            return key_states.reshape(-1, head_dim), value_states.reshape(-1, head_dim)
        
        attn_weights = self.compute_attention_weights(key_states, query_states)
        
        chunk_scores, num_chunks, pad_len = self.compute_deviation_scores(attn_weights, value_states)
        
        if self.pyram_mode:
            self.layer_importance = self.compute_layer_importance(chunk_scores)
            
            global layer_importance_scores
            layer_importance_scores[self.layer_idx] = self.layer_importance
            
            global layer_budget_allocated
            if len(layer_importance_scores) == self.num_hidden_layers and not layer_budget_allocated:
                self.adjusted_capacity = self._allocate_layer_budgets()
                layer_budget_allocated = True
            elif layer_budget_allocated:
                self.adjusted_capacity = getattr(self, 'adjusted_capacity', self.base_capacity)
        else:
            self.adjusted_capacity = self.base_capacity
        
        total_budget = self.adjusted_capacity
        
        preserve_mask = torch.zeros((num_heads, num_chunks), dtype=torch.bool, device=_device)
        preserve_mask[:, 0] = True
        
        window_chunks = self.window_size // self.chunk_size
        if window_chunks > 0:
            preserve_mask[:, -window_chunks:] = True
        
        num_preserved = preserve_mask.sum().item()
        
        num_chunks_to_keep = num_heads * total_budget // self.chunk_size
        num_to_select = num_chunks_to_keep - num_preserved
        
        if num_to_select > 0:
            chunk_scores_masked = chunk_scores.clone()
            chunk_scores_masked[preserve_mask] = float('-inf')
            
            if self.global_sort:
                flat_scores = chunk_scores_masked.view(-1)
                topk_indices = torch.topk(flat_scores, k=num_to_select, dim=-1).indices
                
                head_indices = topk_indices // num_chunks
                chunk_indices = topk_indices % num_chunks
                preserve_mask[head_indices, chunk_indices] = True
         
        heads_key_states = []
        heads_value_states = []
        k_lens = []
        klen_sum = 0
        max_seqlen_k = 0
        
        origin_heads_key_states = torch.split(key_states, 1, dim=1)
        origin_heads_value_states = torch.split(value_states, 1, dim=1)
        
        for head_idx in range(num_heads):
            chunk_indices = torch.where(preserve_mask[head_idx])[0]
            
            offset = torch.arange(self.chunk_size, device=_device).view(1, -1)
            token_indices = chunk_indices.view(-1, 1) * self.chunk_size + offset
            token_indices = token_indices[token_indices < q_len]
            token_indices = token_indices.flatten()
            
            l = token_indices.shape[0]
            k_lens.append(l)
            max_seqlen_k = max(max_seqlen_k, l)
            klen_sum += l
            
            gather_indices = token_indices.view(1, 1, -1, 1).expand(-1, -1, -1, head_dim)
            selected_k = origin_heads_key_states[head_idx].gather(dim=2, index=gather_indices)
            selected_v = origin_heads_value_states[head_idx].gather(dim=2, index=gather_indices)
            
            heads_key_states.append(selected_k.view(-1, head_dim))
            heads_value_states.append(selected_v.view(-1, head_dim))
        
        self._init_metadata(num_heads, k_lens, klen_sum, max_seqlen_k, _device)
        
        heads_key_states = torch.cat(heads_key_states, dim=0)
        heads_value_states = torch.cat(heads_value_states, dim=0)
        
        return heads_key_states, heads_value_states


def init_reskv(self):
    assert hasattr(self.config, 'window_size'), "window_size not set"
    assert hasattr(self.config, 'kernel_size'), "kernel_size not set"
    assert hasattr(self.config, "pooling"), "pooling not set"
    assert hasattr(self.config, "base_capacity"), "base_capacity not set"
    assert hasattr(self.config, "chunk_size"), "chunk_size not set"
    
    if not hasattr(self, "kv_cluster"):
        self.kv_cluster = ResKVCluster(
            window_size=self.config.window_size,
            base_capacity=self.config.base_capacity,
            kernel_size=self.config.kernel_size,
            pooling=self.config.pooling,
            chunk_size=self.config.chunk_size,
            layer_idx=self.layer_idx,
            num_hidden_layers=self.config.num_hidden_layers,
            pyram_mode=self.config.pyram_mode,
            pyram_beta=self.config.pyram_beta,
            gqa_support=self.config.gqa_support,
            num_key_value_groups=self.config.num_attention_heads // self.config.num_key_value_heads,
            gqa_func=self.config.gqa_func,
            global_sort=getattr(self.config, 'global_sort', True),
        )
        
        if self.config.gqa_support:
            if self.config.model_type != "mistral":
                warnings.warn("GQA currently supports only for mistral-7B-v0.2 model")
        
        print(
            f"ResKV config: window_size={self.kv_cluster.window_size}, "
            f"base_capacity={self.kv_cluster.base_capacity}, "
            f"chunk_size={self.kv_cluster.chunk_size}, "
            f"global_sort={self.kv_cluster.global_sort}, "
            f"pyram_mode={self.kv_cluster.pyram_mode}",
            flush=True
        )
