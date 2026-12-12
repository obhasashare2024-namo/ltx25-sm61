# ltx25-sm61

Zero-ComfyUI-core-modification end-to-end **LTX-2.5 (22B Q4_K_M GGUF)** Image-to-Video + Audio inference stack for **NVIDIA Pascal `sm_61` (GTX 1070 8GB)** paired with a **pure-CPU Gemma4-12B (`s6-rc` port `9001`)** service on Artix Linux (`Xeon E5-2696 v4`, 94 GiB RAM).

## Architecture

- **`ltx_sm61.cu`**: Custom `sm_61` CUDA kernels (`nvcc -O3 -shared -Xcompiler -fPIC -arch=sm_61`):
  - Zero-expansion transposed bank-free double-buffered `dp4a.u32.s32` GEMM for `Q4_K x Q8_1` (`gemm_q4_k_dp4a_bn128`, **0 bytes stack/spill**, `7.82 TOPS` @ `M=3360, N=K=4096`).
  - Bitwise 32-bit `u6_to_s8x4` unpacked zero-spill `dp4a.s32.s32` GEMM for `Q6_K x Q8_1` (`gemm_q6_k_dp4a_bn128`, **0 bytes stack/spill**, `6.24 TOPS` @ `M=3360, N=K=4096` vs prior `3.55 TOPS`, **1.76x speedup**).
  - `dp4a` `D=128` FlashAttention (`flash_attn_dp4a_d128`, `0` spill, fused k-mean centering).
- **`gguf_ltx25.py`**: GGUF loader + async `copy_stream` double-buffered block prefetch + chunked F16/QK linear execution (`cos >= 0.999985` per-shape FP32 parity across all LTX-2.5 tensor shapes, `video_cos=0.998960` / `audio_cos=0.999788` 1-step FP32 vs DP4A parity, `0.000000e+00` bitwise determinism).
- **`cpu_9001_server.py` + `start_cpu_9001.sh`**: Pure-CPU (`CUDA_VISIBLE_DEVICES=""`) HTTP server (`0.0.0.0:9001`, managed by `s6-rc` service `ltx25-cpu-9001`) hosting Gemma4-12B INT8 (`_weight_int8pack_mm` for `M<=256`, AVX2 FP32 for `M>256`) + left-pad sequence trimming (`patch_gemma4_trim_pad`) and VideoVAE first-frame encoder (`/encode_first_frame`), reducing conditioning encode latency from `141.63s` -> **`2.98s`** (`47.5x` speedup, `cos=0.999957`).
- **`run_ltx25_e2e.py`**: 3s (`768x448`, `73f`, `8-step`, `cfg=1.0`, `resident_blocks=12`) I2V + T2V E2E pipeline with VideoVAE tiled decoding (`14x14x4`, `overlap=4`, `cudnn.benchmark=True`, `71.96s–79.37s` vs `98.48s`) and 48kHz stereo AudioVAE muxing.

## Build & Run

```bash
nvcc -ccbin g++-11 -O3 -shared -Xcompiler -fPIC -arch=sm_61 ltx_sm61.cu -o libltx_sm61.so
./start_cpu_9001.sh   # pure-CPU Gemma4-12B + first-frame VAE server on :9001
python3 -u run_ltx25_e2e.py \
  --width 768 --height 448 --frames 73 --steps 8 --cfg 1.0 \
  --seed 42 --resident-blocks 12 --dp4a --fa-dp4a \
  --image inputs/img_000856_02.jpg --out-prefix out/ltx25_run
```

## Verified Benchmarks (`GTX 1070 8GB` + `E5-2696 v4`)

- **Pure-CPU Gemma4-12B (`/encode`)**: `141.63s` -> `43.50s` -> **`2.98s`** (`47.5x` total speedup, `13.51 GB` RSS, `0` VRAM).
- **LTX-2.5 DiT (`768x448`, `73f`, 8 steps)**:
  - PyTorch FP32 baseline (`1-step` extrapolation): `32.69 s/step`.
  - Round-1 `dp4a`: `25.28 s/step` (`202.25s`, `peak=6249.7 MiB`).
  - Round-2 zero-spill `Q4_K` + `Q6_K`: **`18.62 s/step` (`148.93s`, `peak=5517.3 MiB`)**, `1.36x` faster than Round-1 (`1.76x` faster than FP32).
- **VideoVAE tiled decode (`768x448`, `73f`)**: `98.48s` (`12x12x4`) -> **`71.96s–79.37s`** (`14x14x4`, `overlap=4`, `cudnn.benchmark=True`).
- **3-Loop I2V E2E Verification (`seeds 42, 43, 44`, `768x448`, `72f` H.264 + AAC 48kHz)**:
  - Loop 1 (`seed=42`): `595K` MP4, `565K` WAV (`3.01s`, `rms=0.01921`, `peak=0.14410`).
  - Loop 2 (`seed=43`): `647K` MP4, `565K` WAV (`3.01s`, `rms=0.02139`, `peak=0.17648`).
  - Loop 3 (`seed=44`): `524K` MP4, `565K` WAV (`3.01s`, `rms=0.02184`, `peak=0.15820`).

---

## Contributors & Acknowledgments

- **[obhasashare2024-namo](https://github.com/obhasashare2024-namo)** — Project Lead & Maintainer
- **Google Gemini & Anthropic Claude** — AI Engineering Collaborators (`Co-authored-by: Gemini`, `Co-authored-by: Claude`)
