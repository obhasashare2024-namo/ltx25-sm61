#!/usr/bin/env python3
"""Standalone pure-CPU LTX-2.5 Gemma4-12B Text/VLM & optional VAE HTTP service (Port 9001)."""
import argparse
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

os.environ["CUDA_VISIBLE_DEVICES"] = ""

def parse_cli():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=9001)
    ap.add_argument("--threads", type=int, default=22)
    ap.add_argument("--gemma", default="/mnt/4tbs/models/text_encoders/gemma4_12b_ltx25_uncensored-int8.safetensors")
    ap.add_argument("--vae", default="/mnt/4tbs/models/vae/ltx25_uncensored_video_vae.safetensors")
    ap.add_argument("--audio-vae", default="/mnt/4tbs/models/vae/ltx25_uncensored_audio_vae.safetensors")
    return ap.parse_args()

ARGS = parse_cli()
# Force ComfyUI cli_args into --cpu mode before importing comfy.*
sys.argv = [sys.argv[0], "--cpu"]

import numpy as np
import safetensors.torch
import torch
from PIL import Image

import comfy.cli_args
comfy.cli_args.args.cpu = True
import comfy.sd
import comfy.utils
import node_helpers


def seq_load_safetensors(path: str):
    """Read file sequentially + parse metadata + convert int8_tensorwise quants."""
    import struct
    t0 = time.time()
    with open(path, "rb") as f:
        raw = f.read()
    t1 = time.time()
    hdr_len = struct.unpack("<Q", raw[:8])[0]
    meta = json.loads(raw[8:8 + hdr_len].decode("utf-8")).get("__metadata__", {})
    sd = safetensors.torch.load(raw)
    del raw
    if "_quantization_metadata" in meta:
        qm = json.loads(meta["_quantization_metadata"])
        for k, v in qm.get("layers", {}).items():
            w = sd.get(f"{k}.weight")
            if w is not None and w.dtype == torch.int8 and v.get("format") == "float8_e4m3fn":
                v["format"] = "int8_tensorwise"
        meta["_quantization_metadata"] = json.dumps(qm)
    sd, meta = comfy.utils.convert_old_quants(sd, "", metadata=meta)
    t2 = time.time()
    return sd, (t1 - t0), (t2 - t1)


def read_rss_gb():
    try:
        with open("/proc/self/status", "r") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return round(int(line.split()[1]) / 1024 / 1024, 2)
    except Exception:
        pass
    return -1.0



def patch_int8pack_linear(root_module):
    """Replace QuantizedTensor INT8 Linear weights (incl. comfy.ops.Linear) with _weight_int8pack_mm."""
    import torch.nn as nn
    replaced = 0
    for mod in root_module.modules():
        is_linear = isinstance(mod, nn.Linear) or (
            type(mod).__name__ == "Linear" and hasattr(mod, "in_features") and hasattr(mod, "out_features")
        )
        if not (is_linear and hasattr(mod, "weight") and mod.weight is not None):
            continue
        if getattr(mod, "pre_quant_scale", None) is not None:
            continue
        if len(getattr(mod, "weight_function", ())) > 0 or len(getattr(mod, "bias_function", ())) > 0:
            continue
        w = mod.weight
        if hasattr(w, "_qdata") and hasattr(w, "_params") and w._qdata.dtype == torch.int8:
            if getattr(w._params, "convrot", False):
                continue
            qdata = w._qdata.contiguous()
            sc = w._params.scale
            out_f = qdata.shape[0]
            if sc.numel() == 1:
                s_vec = torch.full((out_f,), float(sc.item()), dtype=torch.bfloat16)
            else:
                s_vec = sc.reshape(out_f).to(torch.bfloat16).contiguous()
            bias = mod.bias.data.to(torch.bfloat16).contiguous() if getattr(mod, "bias", None) is not None else None
            mod.register_parameter("weight", None)
            s_f32 = sc.reshape(out_f).to(torch.float32).contiguous() if sc.numel() > 1 else torch.full((out_f,), float(sc.item()), dtype=torch.float32)
            bias_f32 = bias.to(torch.float32).contiguous() if bias is not None else None
            mod.register_buffer("_i8_qdata", qdata)
            mod.register_buffer("_i8_scale", s_vec)
            mod.register_buffer("_i8_bias", bias)
            mod.register_buffer("_f32_scale", s_f32.unsqueeze(1))
            mod.register_buffer("_f32_bias", bias_f32)
            def _fast_fwd(x, _m=mod):
                orig_shape = x.shape
                orig_dtype = x.dtype
                in_f = orig_shape[-1]
                x2 = x.reshape(-1, in_f)
                if x2.shape[0] <= 256:
                    x_bf = x2.to(torch.bfloat16).contiguous()
                    y = torch.ops.aten._weight_int8pack_mm(x_bf, _m._i8_qdata, _m._i8_scale)
                    if _m._i8_bias is not None:
                        y = y + _m._i8_bias
                else:
                    w_f32 = _m._i8_qdata.to(torch.float32)
                    w_f32.mul_(_m._f32_scale)
                    y = torch.nn.functional.linear(x2.to(torch.float32), w_f32, _m._f32_bias)
                return y.to(orig_dtype).reshape(*orig_shape[:-1], _m._i8_qdata.shape[0])
            mod.forward = _fast_fwd
            replaced += 1
    return replaced



def patch_gemma4_trim_pad(root_module):
    """Trim left <pad> tokens before Gemma4Transformer.forward while preserving exact [1024-L..1023] position_ids."""
    import torch.nn.functional as F
    g12b = getattr(root_module, "gemma3_12b", None)
    tf = getattr(g12b, "transformer", None)
    tfm = getattr(tf, "model", None)
    if tfm is None or getattr(tfm, "_trim_pad_patched", False):
        return False
    orig_fwd = tfm.forward

    def trimmed_fwd(x, attention_mask=None, embeds=None, num_tokens=None, intermediate_output=None,
                    final_layer_norm_intermediate=True, dtype=None, position_ids=None, embeds_info=None,
                    past_key_values=None, input_ids=None):
        if (x is None and embeds is not None and past_key_values is None and position_ids is None
            and attention_mask is not None and attention_mask.ndim == 2
            and attention_mask.shape[0] == 1 and not embeds_info):
            valid_len = int(attention_mask[0].sum().item())
            total_len = embeds.shape[1]
            pl = total_len - valid_len
            if pl > 0 and valid_len > 0 and torch.all(attention_mask[0, pl:] == 1):
                embeds = embeds[:, pl:]
                if input_ids is not None and input_ids.shape[1] == total_len:
                    input_ids = input_ids[:, pl:]
                position_ids = torch.arange(pl, total_len, device=embeds.device, dtype=torch.long).unsqueeze(0)
                attention_mask = None
        return orig_fwd(x, attention_mask=attention_mask, embeds=embeds, num_tokens=num_tokens,
                        intermediate_output=intermediate_output,
                        final_layer_norm_intermediate=final_layer_norm_intermediate,
                        dtype=dtype, position_ids=position_ids, embeds_info=embeds_info,
                        past_key_values=past_key_values, input_ids=input_ids)

    tfm.forward = trimmed_fwd
    tfm._trim_pad_patched = True
    return True


class PureCpuEngine:
    def __init__(self, threads: int, gemma_path: str, vae_path: str, audio_vae_path: str):
        torch.set_num_threads(threads)
        self.threads = threads
        self.lock = threading.Lock()
        self.ready = False
        self.clip = None
        self.v_vae = None
        self.a_vae = None
        self.vae_path = vae_path
        self.audio_vae_path = audio_vae_path

        t0 = time.time()
        sd, r_s, p_s = seq_load_safetensors(gemma_path)
        t1 = time.time()
        self.clip = comfy.sd.load_text_encoder_state_dicts(
            [sd],
            clip_type=comfy.sd.CLIPType.LTXV,
            model_options={
                "load_device": torch.device("cpu"),
                "offload_device": torch.device("cpu"),
            },
        )
        del sd
        n_int8pack = patch_int8pack_linear(self.clip.cond_stage_model)
        trim_ok = patch_gemma4_trim_pad(self.clip.cond_stage_model)
        t2 = time.time()
        self.load_info = {
            "read_s": round(r_s, 2),
            "parse_s": round(p_s, 2),
            "clip_init_s": round(t2 - t1, 2),
            "total_load_s": round(t2 - t0, 2),
            "cuda_available": torch.cuda.is_available(),
            "threads": threads,
            "int8pack_layers": n_int8pack,
            "trim_pad_patched": trim_ok,
        }
        self.ready = True

    def _ensure_vaes(self):
        if self.v_vae is None and os.path.exists(self.vae_path):
            v_sd, v_meta = comfy.utils.load_torch_file(self.vae_path, return_metadata=True)
            self.v_vae = comfy.sd.VAE(sd=v_sd, device=torch.device("cpu"), metadata=v_meta)
        if self.a_vae is None and os.path.exists(self.audio_vae_path):
            a_sd, a_meta = comfy.utils.load_torch_file(self.audio_vae_path, return_metadata=True)
            self.a_vae = comfy.sd.VAE(sd=a_sd, device=torch.device("cpu"), metadata=a_meta)

    def encode_text(self, prompt: str, negative: str = "", frame_rate: float = 24.0, image_path: str = None, out_path: str = None, skip_negative: bool = False):
        with self.lock, torch.inference_mode():
            t0 = time.time()
            images = None
            if image_path:
                img = Image.open(image_path).convert("RGB")
                arr = np.asarray(img, dtype=np.float32) / 255.0
                images = [torch.from_numpy(arr)]
            toks_pos = self.clip.tokenize(prompt, images=images) if images is not None else self.clip.tokenize(prompt)
            cond_pos = self.clip.encode_from_tokens_scheduled(toks_pos)
            t1 = time.time()
            if skip_negative:
                pos_t, pos_d = cond_pos[0]
                neg_d = dict(pos_d)
                cond_neg = [[torch.zeros((1, 1, pos_t.shape[-1]), dtype=pos_t.dtype), neg_d]]
            else:
                toks_neg = self.clip.tokenize(negative)
                cond_neg = self.clip.encode_from_tokens_scheduled(toks_neg)
            t2 = time.time()

            cond_pos = node_helpers.conditioning_set_values(cond_pos, {"frame_rate": float(frame_rate)})
            cond_neg = node_helpers.conditioning_set_values(cond_neg, {"frame_rate": float(frame_rate)})

            if out_path:
                payload = {"positive": cond_pos, "negative": cond_neg, "frame_rate": float(frame_rate)}
                tmp = f"{out_path}.tmp.{os.getpid()}"
                torch.save(payload, tmp)
                os.replace(tmp, out_path)

            pos_t = cond_pos[0][0]
            neg_t = cond_neg[0][0]
            return {
                "ok": True,
                "pos_s": round(t1 - t0, 2),
                "neg_s": round(t2 - t1, 2),
                "total_s": round(t2 - t0, 2),
                "pos_shape": list(pos_t.shape),
                "neg_shape": list(neg_t.shape),
                "pos_rms": round(float(pos_t.float().pow(2).mean().sqrt().item()), 4),
                "out_path": out_path,
            }

    def encode_first_frame(self, image_path: str, width: int, height: int, out_path: str):
        with self.lock, torch.inference_mode():
            t0 = time.time()
            self._ensure_vaes()
            img = Image.open(image_path).convert("RGB").resize((width, height), Image.Resampling.LANCZOS)
            arr = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0).unsqueeze(0)
            lat = self.v_vae.encode(arr)
            tmp = f"{out_path}.tmp.{os.getpid()}"
            torch.save({"first_frame_latent": lat}, tmp)
            os.replace(tmp, out_path)
            return {
                "ok": True,
                "elapsed_s": round(time.time() - t0, 2),
                "latent_shape": list(lat.shape),
                "out_path": out_path,
            }


def make_handler(engine_holder):
    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, code: int, obj: dict):
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, fmt, *args):
            sys.stdout.write(f"[{time.strftime('%H:%M:%S')}] {self.address_string()} {fmt % args}\n")
            sys.stdout.flush()

        def do_GET(self):
            if self.path == "/health":
                eng = engine_holder.get("engine")
                self._send_json(200 if (eng and eng.ready) else 503, {
                    "ok": bool(eng and eng.ready),
                    "pid": os.getpid(),
                    "rss_gb": read_rss_gb(),
                    "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
                    "load_info": eng.load_info if eng else None,
                    "err": engine_holder.get("err"),
                })
            else:
                self._send_json(404, {"ok": False, "error": "not found"})

        def do_POST(self):
            eng = engine_holder.get("engine")
            if not (eng and eng.ready):
                self._send_json(503, {"ok": False, "error": "model still loading"})
                return
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8")) if length > 0 else {}
            try:
                if self.path == "/encode":
                    res = eng.encode_text(
                        prompt=body["prompt"],
                        negative=body.get("negative", ""),
                        frame_rate=float(body.get("frame_rate", 24.0)),
                        image_path=body.get("image_path"),
                        out_path=body.get("out_path"),
                        skip_negative=bool(body.get("skip_negative", False)),
                    )
                    self._send_json(200, res)
                elif self.path == "/encode_first_frame":
                    res = eng.encode_first_frame(
                        image_path=body["image_path"],
                        width=int(body["width"]),
                        height=int(body["height"]),
                        out_path=body["out_path"],
                    )
                    self._send_json(200, res)
                else:
                    self._send_json(404, {"ok": False, "error": "not found"})
            except Exception as e:
                import traceback
                self._send_json(500, {"ok": False, "error": str(e), "trace": traceback.format_exc()})

    return Handler


def main():
    holder = {"engine": None, "err": None}

    def loader():
        try:
            holder["engine"] = PureCpuEngine(ARGS.threads, ARGS.gemma, ARGS.vae, ARGS.audio_vae)
            print(f"[READY] Port {ARGS.port} pure-CPU Gemma4 ready: {holder['engine'].load_info}, rss={read_rss_gb()} GB", flush=True)
        except Exception as e:
            import traceback
            holder["err"] = f"{e}\n{traceback.format_exc()}"
            print(f"[ERROR] Failed loading Gemma4: {holder['err']}", flush=True)

    threading.Thread(target=loader, daemon=True).start()
    srv = ThreadingHTTPServer((ARGS.host, ARGS.port), make_handler(holder))
    print(f"[LISTEN] Pure-CPU LTX-2.5 Gemma4/VAE server listening on {ARGS.host}:{ARGS.port} (threads={ARGS.threads})", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
