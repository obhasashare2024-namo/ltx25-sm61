"""GGUF Q4_K / Q6_K / F16 loader + Pascal sm_61 __dp4a GEMM & FlashAttention ops for LTX-2.5."""
import ctypes
import os
import time
import gguf
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import comfy.ldm.modules.attention as comfy_attn
import comfy.model_detection
import comfy.model_patcher
import comfy.ops

_LIB = ctypes.CDLL("/mnt/1thdd/.posix_pool/ltx25_service/libltx_sm61.so")
_LIB.launch_dequant_q4_k_f32.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_void_p]
_LIB.launch_dequant_q6_k_f32.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_void_p]
_LIB.launch_quantize_q8_1_f32.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
_LIB.launch_gemm_q4_k_dp4a_f32.argtypes = [ctypes.c_void_p]*5 + [ctypes.c_int]*3 + [ctypes.c_void_p]
_LIB.launch_gemm_q6_k_dp4a_f32.argtypes = [ctypes.c_void_p]*5 + [ctypes.c_int]*3 + [ctypes.c_void_p]
_LIB.launch_flash_attn_dp4a_d128.argtypes = [ctypes.c_void_p]*6 + [ctypes.c_int]*5 + [ctypes.c_float, ctypes.c_void_p]

QT_F32 = 0
QT_F16 = 1
QT_Q4_K = 12
QT_Q6_K = 14


class GGUFWorkspace:
    def __init__(self, device="cuda"):
        self.device = torch.device(device)
        # Max weight for F16 / fallback dequant: adaln_single.linear is [36864, 4096] = 151M floats, blocks max [16384, 4096] = 67.1M
        self.w_f32 = torch.empty((67_200_000,), dtype=torch.float32, device=self.device)
        self.q_u8 = torch.empty((200_000_000,), dtype=torch.uint8, device=self.device)
        self.copy_stream = torch.cuda.Stream(device=self.device)
        self.blk_bufs = []
        self.slot_ready = [torch.cuda.Event(), torch.cuda.Event()]
        self.slot_done = [torch.cuda.Event(), torch.cuda.Event()]
        for ev in self.slot_done:
            ev.record(torch.cuda.current_stream(self.device))
        self.prefetched_slot = {}
        # Dynamic activation buffers for dp4a GEMM & FlashAttention (grown on demand)
        self.xq_i32 = torch.empty((0,), dtype=torch.int32, device=self.device)
        self.xds_f32 = torch.empty((0,), dtype=torch.float32, device=self.device)
        self.fa_i8 = torch.empty((0,), dtype=torch.int8, device=self.device)
        self.fa_f32 = torch.empty((0,), dtype=torch.float32, device=self.device)
        self.use_dp4a = True
        self.stats = {"h2d_s": 0.0, "dequant_s": 0.0, "gemm_s": 0.0, "attn_s": 0.0, "linear_calls": 0, "dp4a_calls": 0, "fa_calls": 0}
        self.profile = False

    def ensure_q8_1(self, need_i32: int, need_f32: int):
        if self.xq_i32.numel() < need_i32:
            self.xq_i32 = torch.empty((int(need_i32 * 1.25),), dtype=torch.int32, device=self.device)
        if self.xds_f32.numel() < need_f32:
            self.xds_f32 = torch.empty((int(need_f32 * 1.25),), dtype=torch.float32, device=self.device)
        return self.xq_i32, self.xds_f32

    def ensure_fa(self, need_i8: int, need_f32: int):
        if self.fa_i8.numel() < need_i8:
            self.fa_i8 = torch.empty((int(need_i8 * 1.2),), dtype=torch.int8, device=self.device)
        if self.fa_f32.numel() < need_f32:
            self.fa_f32 = torch.empty((int(need_f32 * 1.2),), dtype=torch.float32, device=self.device)
        return self.fa_i8, self.fa_f32

    def reset_stats(self):
        for k in self.stats:
            self.stats[k] = 0 if k.endswith("_calls") else 0.0


WORKSPACE = None


def get_workspace():
    global WORKSPACE
    if WORKSPACE is None:
        WORKSPACE = GGUFWorkspace("cuda")
    return WORKSPACE


def install_flash_attn_dp4a_hook(min_tokens: int = 128):
    orig_attn = getattr(comfy_attn, "_orig_optimized_attention", comfy_attn.optimized_attention)
    comfy_attn._orig_optimized_attention = orig_attn

    def wrapped(q, k, v, heads, mask=None, attn_precision=None, skip_reshape=False, skip_output_reshape=False, **kwargs):
        ws = get_workspace()
        t0 = time.perf_counter() if ws.profile else 0.0
        # Fast Pascal dp4a path for d_head==128 unmasked BSHD tensors
        if (
            mask is None
            and not skip_reshape
            and not skip_output_reshape
            and q.is_cuda and k.is_cuda and v.is_cuda
            and q.ndim == 3
            and q.shape[-1] == heads * 128
            and k.shape[-1] == v.shape[-1]
            and k.shape[-1] % 128 == 0
            and q.shape[1] >= min_tokens
            and k.shape[1] >= min_tokens
        ):
            B, Sq, _ = q.shape
            Sk = k.shape[1]
            Hkv = k.shape[-1] // 128
            if heads % Hkv == 0:
                qf = q.float().contiguous()
                kf = k.float().contiguous()
                vf = v.float().contiguous()
                out = torch.empty_like(qf)
                Sq_pad = ((Sq + 63) // 64) * 64
                Sk_pad = ((Sk + 63) // 64) * 64
                num_bc = (Sk + 63) // 64
                need_i8 = B * heads * Sq_pad * 128 + B * Hkv * Sk_pad * 128 + B * Hkv * num_bc * 128 * 64
                need_f32 = B * Hkv * 128 + B * heads * Sq + B * Hkv * Sk + B * Hkv * num_bc * 128
                wi8, wf = ws.ensure_fa(need_i8, need_f32)
                scale = float(kwargs.get("scale", 128.0 ** -0.5))
                stream = torch.cuda.current_stream(q.device).cuda_stream
                _LIB.launch_flash_attn_dp4a_d128(
                    qf.data_ptr(), kf.data_ptr(), vf.data_ptr(), out.data_ptr(),
                    wi8.data_ptr(), wf.data_ptr(),
                    B, Sq, Sk, heads, Hkv, scale, stream
                )
                if ws.profile:
                    torch.cuda.synchronize(q.device)
                    ws.stats["attn_s"] += time.perf_counter() - t0
                    ws.stats["fa_calls"] += 1
                return out

        res = orig_attn(q, k, v, heads, mask=mask, attn_precision=attn_precision, skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape, **kwargs)
        if ws.profile and q.is_cuda:
            torch.cuda.synchronize(q.device)
            ws.stats["attn_s"] += time.perf_counter() - t0
        return res

    comfy_attn.optimized_attention = wrapped
    return orig_attn


class GGUFLinear(nn.Module):
    def __init__(self, in_features, out_features, bias=True, device=None, dtype=None):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = None
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features, dtype=torch.float32), requires_grad=False)
        else:
            self.register_parameter("bias", None)
        self.qtype = None
        self.qdata = None
        self._cpu_u8 = None
        self._prefetch_q = None

    def set_gguf_weight(self, data_np: np.ndarray, qtype: int, pin_cpu: bool = True):
        self.qtype = int(qtype)
        if self.qtype in (QT_Q4_K, QT_Q6_K):
            t = torch.from_numpy(np.array(data_np, copy=True)).view(torch.uint8).reshape(-1)
        elif self.qtype == QT_F16:
            t = torch.from_numpy(np.array(data_np, dtype=np.float16, copy=True)).reshape(self.out_features, self.in_features)
        elif self.qtype == QT_F32:
            t = torch.from_numpy(np.array(data_np, dtype=np.float32, copy=True)).reshape(self.out_features, self.in_features)
        else:
            raise ValueError(f"Unsupported GGUF qtype {self.qtype}")
        if pin_cpu and t.device.type == "cpu":
            t = t.pin_memory()
        self.qdata = t
        self._cpu_u8 = t.view(torch.uint8).reshape(-1) if t.device.type == "cpu" else None

    def move_to_gpu(self):
        if self.qdata is not None and self.qdata.device.type != "cuda":
            self.qdata = self.qdata.to("cuda", non_blocking=False)
            self._cpu_u8 = None
        if self.bias is not None and self.bias.device.type != "cuda":
            self.bias = nn.Parameter(self.bias.data.to("cuda"), requires_grad=False)

    def move_to_cpu(self, pin: bool = True):
        if self.qdata is not None and self.qdata.device.type != "cpu":
            t = self.qdata.cpu()
            self.qdata = t.pin_memory() if pin else t
            self._cpu_u8 = self.qdata.view(torch.uint8).reshape(-1)
        if self.bias is not None and self.bias.device.type != "cpu":
            self.bias = nn.Parameter(self.bias.data.cpu(), requires_grad=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ws = get_workspace()
        dev = x.device
        if dev.type != "cuda":
            raise RuntimeError(f"GGUFLinear expects CUDA input, got {dev}")

        n_elems = self.out_features * self.in_features
        stream = torch.cuda.current_stream(dev).cuda_stream

        t0 = time.perf_counter() if ws.profile else 0.0
        qd = self._prefetch_q if self._prefetch_q is not None else self.qdata
        if qd.device != dev:
            if self.qtype in (QT_Q4_K, QT_Q6_K):
                nbytes = qd.numel()
                stage = ws.q_u8[:nbytes]
                stage.copy_(qd, non_blocking=True)
                q_gpu = stage
            else:
                q_gpu = qd.to(dev, non_blocking=True)
        else:
            q_gpu = qd

        b = self.bias
        if b is not None and b.device != dev:
            b = b.to(dev, non_blocking=True)
        t1 = time.perf_counter() if ws.profile else 0.0

        x_shape = x.shape
        x_2d = x.reshape(-1, self.in_features).float().contiguous()
        M = x_2d.shape[0]
        K = self.in_features
        N = self.out_features

        if ws.use_dp4a and self.qtype in (QT_Q4_K, QT_Q6_K) and (K % 256 == 0) and M >= 16:
            xq, xds = ws.ensure_q8_1(M * (K // 4), M * (K // 32) * 2)
            _LIB.launch_quantize_q8_1_f32(x_2d.data_ptr(), xq.data_ptr(), xds.data_ptr(), M * (K // 32), stream)
            y = torch.empty((M, N), dtype=torch.float32, device=dev)
            b_ptr = b.data_ptr() if b is not None else 0
            if self.qtype == QT_Q4_K:
                _LIB.launch_gemm_q4_k_dp4a_f32(xq.data_ptr(), xds.data_ptr(), q_gpu.data_ptr(), b_ptr, y.data_ptr(), M, N, K, stream)
            else:
                _LIB.launch_gemm_q6_k_dp4a_f32(xq.data_ptr(), xds.data_ptr(), q_gpu.data_ptr(), b_ptr, y.data_ptr(), M, N, K, stream)
            out = y.reshape(*x_shape[:-1], N)
            if ws.profile:
                torch.cuda.synchronize(dev)
                t2 = time.perf_counter()
                ws.stats["h2d_s"] += t1 - t0
                ws.stats["gemm_s"] += t2 - t1
                ws.stats["linear_calls"] += 1
                ws.stats["dp4a_calls"] += 1
            return out

        if n_elems > ws.w_f32.numel() and self.qtype in (QT_F16, QT_Q4_K, QT_Q6_K):
            rows_chunk = max(1, ws.w_f32.numel() // K)
            out_2d = torch.empty((M, N), dtype=torch.float32, device=dev)
            row_bytes = (K // 256) * (144 if self.qtype == QT_Q4_K else 210)
            for r0 in range(0, N, rows_chunk):
                r1 = min(N, r0 + rows_chunk)
                nr = r1 - r0
                w_c = ws.w_f32[: nr * K].view(nr, K)
                if self.qtype == QT_F16:
                    w_c.copy_(q_gpu[r0:r1])
                elif self.qtype == QT_Q4_K:
                    _LIB.launch_dequant_q4_k_f32(q_gpu[r0 * row_bytes : r1 * row_bytes].data_ptr(), w_c.data_ptr(), (nr * K) // 256, stream)
                else:
                    _LIB.launch_dequant_q6_k_f32(q_gpu[r0 * row_bytes : r1 * row_bytes].data_ptr(), w_c.data_ptr(), (nr * K) // 256, stream)
                b_c = b[r0:r1] if b is not None else None
                out_2d[:, r0:r1] = F.linear(x_2d, w_c, b_c)
            t2 = time.perf_counter() if ws.profile else 0.0
            out = out_2d.reshape(*x_shape[:-1], N)
        else:
            buf = ws.w_f32[:n_elems].view(N, K) if n_elems <= ws.w_f32.numel() else None
            if self.qtype == QT_Q4_K:
                w = buf
                _LIB.launch_dequant_q4_k_f32(q_gpu.data_ptr(), w.data_ptr(), n_elems // 256, stream)
            elif self.qtype == QT_Q6_K:
                w = buf
                _LIB.launch_dequant_q6_k_f32(q_gpu.data_ptr(), w.data_ptr(), n_elems // 256, stream)
            elif self.qtype == QT_F16:
                w = buf
                w.copy_(q_gpu)
            elif self.qtype == QT_F32:
                w = q_gpu
            else:
                raise RuntimeError(f"Unsupported qtype {self.qtype}")

            t2 = time.perf_counter() if ws.profile else 0.0
            out = F.linear(x_2d, w, b).reshape(*x_shape[:-1], N)
        if ws.profile:
            torch.cuda.synchronize(dev)
            t3 = time.perf_counter()
            ws.stats["h2d_s"] += t1 - t0
            ws.stats["dequant_s"] += t2 - t1
            ws.stats["gemm_s"] += t3 - t2
            ws.stats["linear_calls"] += 1
        return out


class GGUFLtxOps(comfy.ops.disable_weight_init):
    Linear = GGUFLinear


class GGUFModelPatcher(comfy.model_patcher.ModelPatcher):
    def patch_model(self, device_to=None, lowvram_model_memory=0, load_weights=True, force_patch_weights=False):
        return self.model

    def load(self, device_to=None, lowvram_model_memory=0, force_patch_weights=False, full_load=False):
        return

    def unpatch_model(self, device_to=None, unpatch_weights=True):
        return

    def model_size(self):
        return 0

    def is_dynamic(self):
        return False


def _move_non_linear_params(module: nn.Module, device: torch.device):
    for p in module.parameters(recurse=False):
        p.data = p.data.to(device=device, dtype=torch.float32)
    for b in module.buffers(recurse=False):
        b.data = b.data.to(device=device)
    for child in module.children():
        if isinstance(child, GGUFLinear):
            if child.bias is not None:
                child.bias.data = child.bias.data.to(device=device, dtype=torch.float32)
        else:
            _move_non_linear_params(child, device)


def move_submodule(module: nn.Module, target: str, resident_linear: bool = True):
    dev = torch.device(target)
    _move_non_linear_params(module, dev)
    for m in module.modules():
        if isinstance(m, GGUFLinear):
            if target == "cuda" and resident_linear:
                m.move_to_gpu()
            elif target == "cpu":
                m.move_to_cpu(pin=True)


def setup_block_prefetch(blocks):
    ws = get_workspace()
    ws.prefetched_slot.clear()
    cold_indices = []
    max_bytes = 0
    for blk in blocks:
        for h in getattr(blk, "_prefetch_hooks", ()):
            h.remove()
        blk._prefetch_hooks = []
    for idx, blk in enumerate(blocks):
        items = []
        off = 0
        for m in blk.modules():
            if isinstance(m, GGUFLinear) and m.qdata is not None and m.qdata.device.type == "cpu":
                if m._cpu_u8 is None:
                    m._cpu_u8 = m.qdata.view(torch.uint8).reshape(-1)
                nb = m._cpu_u8.numel()
                items.append((m, off, nb, m.qdata.dtype, tuple(m.qdata.shape)))
                off = ((off + nb + 255) // 256) * 256
        blk._cold_items = items
        blk._cold_total_bytes = off
        if items:
            cold_indices.append(idx)
            if off > max_bytes:
                max_bytes = off
    if max_bytes > 0:
        # Shrink unused single-layer q_u8 to 16 MiB and allocate 2 block ring buffers
        ws.q_u8 = torch.empty((16_000_000,), dtype=torch.uint8, device=ws.device)
        if len(ws.blk_bufs) != 2 or ws.blk_bufs[0].numel() < max_bytes:
            ws.blk_bufs = [
                torch.empty((max_bytes,), dtype=torch.uint8, device=ws.device),
                torch.empty((max_bytes,), dtype=torch.uint8, device=ws.device),
            ]
        for ev in ws.slot_done:
            ev.record(torch.cuda.current_stream(ws.device))
    return cold_indices


def _launch_prefetch(blocks, idx: int, slot: int):
    ws = get_workspace()
    blk = blocks[idx]
    items = getattr(blk, "_cold_items", None)
    if not items:
        return
    cs = ws.copy_stream
    cs.wait_event(ws.slot_done[slot])
    buf = ws.blk_bufs[slot]
    with torch.cuda.stream(cs):
        for m, off, nb, _, _ in items:
            buf[off : off + nb].copy_(m._cpu_u8, non_blocking=True)
    ws.slot_ready[slot].record(cs)
    ws.prefetched_slot[idx] = slot


def install_block_prefetch_hooks(blocks):
    cold_indices = setup_block_prefetch(blocks)
    if not cold_indices:
        return
    cold_set = set(cold_indices)
    first_cold = cold_indices[0]
    next_cold = {cold_indices[i]: cold_indices[i + 1] for i in range(len(cold_indices) - 1)}

    for idx, blk in enumerate(blocks):
        if idx == first_cold - 1:
            def _kick_first(mod, inp, _blocks=blocks, _fc=first_cold):
                if _fc not in get_workspace().prefetched_slot:
                    _launch_prefetch(_blocks, _fc, 0)
            blk._prefetch_hooks.append(blk.register_forward_pre_hook(_kick_first))
        if idx in cold_set:
            def _pre(mod, inp, _idx=idx, _blocks=blocks):
                ws = get_workspace()
                slot = ws.prefetched_slot.pop(_idx, None)
                if slot is None:
                    slot = _idx % 2
                    _launch_prefetch(_blocks, _idx, slot)
                    ws.prefetched_slot.pop(_idx, None)
                comp_s = torch.cuda.current_stream(ws.device)
                comp_s.wait_event(ws.slot_ready[slot])
                buf = ws.blk_bufs[slot]
                for m, off, nb, dt, shp in mod._cold_items:
                    m._prefetch_q = buf[off : off + nb].view(dt).reshape(shp)
                mod._active_slot = slot
                nxt = next_cold.get(_idx)
                if nxt is not None and nxt not in ws.prefetched_slot:
                    _launch_prefetch(_blocks, nxt, 1 - slot)

            def _post(mod, inp, out):
                ws = get_workspace()
                slot = getattr(mod, "_active_slot", None)
                for m, *_ in mod._cold_items:
                    m._prefetch_q = None
                if slot is not None:
                    ws.slot_done[slot].record(torch.cuda.current_stream(ws.device))
                    mod._active_slot = None

            blk._prefetch_hooks.append(blk.register_forward_pre_hook(_pre))
            blk._prefetch_hooks.append(blk.register_forward_hook(_post))


def load_ltx25_gguf(gguf_path: str, resident_blocks: int = 14, cache_read_progress: bool = False):
    t0 = time.time()
    if cache_read_progress:
        fsize = os.path.getsize(gguf_path)
        t_rd = time.time()
        with open(gguf_path, "rb") as f:
            while f.read(32 * 1024 * 1024):
                pass
        print(f"[GGUF] Pre-read {fsize/1024**3:.2f} GiB in {time.time()-t_rd:.2f}s", flush=True)

    r = gguf.GGUFReader(gguf_path, "r")
    cfg_str = r.fields["config"].contents()
    meta = {"config": cfg_str}

    dummy_sd = {}
    tensor_map = {}
    for t in r.tensors:
        shape = tuple(int(x) for x in reversed(t.shape))
        dummy_sd[t.name] = torch.empty(shape, dtype=torch.float32, device="meta")
        tensor_map[t.name] = t

    mc = comfy.model_detection.model_config_from_unet(dummy_sd, "", metadata=meta)
    mc.custom_operations = GGUFLtxOps
    mc.set_inference_dtype(torch.float32, torch.float32, device=torch.device("cuda"))
    base_model = mc.get_model(dummy_sd, "", device="cpu")
    dm = base_model.diffusion_model

    mod_dict = dict(dm.named_modules())
    param_dict = dict(dm.named_parameters())

    assigned = 0
    for name, t in tensor_map.items():
        if name.endswith(".weight"):
            mod_name = name[: -len(".weight")]
            mod = mod_dict.get(mod_name)
            if isinstance(mod, GGUFLinear):
                mod.set_gguf_weight(t.data, int(t.tensor_type), pin_cpu=True)
                assigned += 1
                continue
        if name in param_dict:
            p = param_dict[name]
            arr = np.array(t.data, dtype=np.float32, copy=True).reshape(tuple(p.shape))
            p.data = torch.from_numpy(arr)
            assigned += 1
        else:
            raise KeyError(f"Unmatched GGUF tensor: {name}")

    for name, child in dm.named_children():
        if name == "transformer_blocks":
            for idx, blk in enumerate(child):
                _move_non_linear_params(blk, torch.device("cuda"))
                if idx < resident_blocks:
                    move_submodule(blk, "cuda", resident_linear=True)
        else:
            move_submodule(child, "cuda", resident_linear=True)

    for p in dm.parameters(recurse=False):
        p.data = p.data.to(device="cuda", dtype=torch.float32)


    install_block_prefetch_hooks(dm.transformer_blocks)
    patcher = GGUFModelPatcher(base_model, load_device=torch.device("cuda"), offload_device=torch.device("cpu"))
    vram_mb = torch.cuda.memory_allocated() / 1024**2
    print(f"[GGUF] Loaded {assigned} tensors (resident_blocks={resident_blocks}/48) in {time.time()-t0:.2f}s, GPU allocated={vram_mb:.1f} MiB", flush=True)
    return patcher
