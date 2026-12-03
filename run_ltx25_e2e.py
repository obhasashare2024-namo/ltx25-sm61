#!/usr/bin/env python3
"""End-to-end LTX-2.5 inference & benchmark on GTX 1070 (sm_61) + pure-CPU 9001."""
import argparse
import gc
import json
import os
import subprocess
import time
import urllib.request
import wave

import numpy as np
import torch
import comfy.model_management
import comfy.nested_tensor
import comfy.sample
import comfy.sd
import comfy.utils
from comfy_extras.nodes_lt import EmptyLTXVLatentVideo, LTXVConcatAVLatent, LTXVSeparateAVLatent, get_noise_mask
from comfy_extras.nodes_lt_audio import LTXVEmptyLatentAudio

from gguf_ltx25 import get_workspace, install_flash_attn_dp4a_hook, load_ltx25_gguf, move_submodule


def post_json(port: int, path: str, payload: dict):
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=600) as resp:
        return json.loads(resp.read().decode("utf-8"))


def get_cond(cond_path: str, prompt: str, negative: str, frame_rate: float, skip_negative: bool = False, image_path: str = None, port: int = 9001):
    if cond_path and os.path.exists(cond_path):
        print(f"[COND] Using cached pure-CPU conditioning: {cond_path}", flush=True)
        return torch.load(cond_path, map_location="cpu", weights_only=False)
    res = post_json(port, "/encode", {
        "prompt": prompt,
        "negative": negative,
        "frame_rate": frame_rate,
        "skip_negative": skip_negative,
        "image_path": image_path,
        "out_path": cond_path,
    })
    print(f"[COND] Port {port} encoded: {res}", flush=True)
    return torch.load(cond_path, map_location="cpu", weights_only=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--width", type=int, default=512)
    ap.add_argument("--height", type=int, default=320)
    ap.add_argument("--frames", type=int, default=25)
    ap.add_argument("--fps", type=float, default=24.0)
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--cfg", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--resident-blocks", type=int, default=14)
    ap.add_argument("--dp4a", action="store_true")
    ap.add_argument("--fa-dp4a", action="store_true")
    ap.add_argument("--profile-step0", action="store_true")
    ap.add_argument("--compare-latents", default=None)
    ap.add_argument("--cond-path", default="/dev/shm/ltx_cond_fox.pt")
    ap.add_argument("--out-prefix", default="/mnt/1thdd/.posix_pool/ltx25_service/out/ltx25_run")
    ap.add_argument("--prompt", default="a red fox trots through fresh snow toward the camera, its breath fogging, the camera tracks slowly backward, golden hour light, soft wind and crunching snow, unscored")
    ap.add_argument("--image", default=None, help="Optional first-frame image for I2V conditioning (encoded via pure-CPU 9001)")
    ap.add_argument("--image-strength", type=float, default=1.0)
    ap.add_argument("--vlm-image", action="store_true", help="Also pass --image to Gemma4 VLM vision tokens")
    ap.add_argument("--tile-x", type=int, default=14)
    ap.add_argument("--tile-y", type=int, default=14)
    ap.add_argument("--tile-t", type=int, default=4)
    ap.add_argument("--overlap", type=int, default=4)
    ap.add_argument("--overlap-t", type=int, default=1)
    ap.add_argument("--skip-vae", action="store_true")
    args = ap.parse_args()

    t_all = time.time()
    torch.cuda.reset_peak_memory_stats()

    ws = get_workspace()
    ws.use_dp4a = bool(args.dp4a)
    if args.fa_dp4a:
        install_flash_attn_dp4a_hook(min_tokens=128)
    print(f"[MODE] dp4a_gemm={ws.use_dp4a}, fa_dp4a={args.fa_dp4a}, resident_blocks={args.resident_blocks}", flush=True)

    vlm_img = args.image if (args.image and args.vlm_image) else None
    cond = get_cond(args.cond_path, args.prompt, "", args.fps, skip_negative=(args.cfg == 1.0), image_path=vlm_img)
    pos_cond, neg_cond = cond["positive"], cond["negative"]

    a_sd, a_meta = comfy.utils.load_torch_file("/mnt/4tbs/models/vae/ltx25_uncensored_audio_vae.safetensors", return_metadata=True)
    a_vae = comfy.sd.VAE(sd=a_sd, device=torch.device("cpu"), metadata=a_meta)
    del a_sd

    vid_lat = EmptyLTXVLatentVideo.execute(args.width, args.height, args.frames, 1)[0]
    if args.image:
        ff_path = f"{args.out_prefix}_ff_latent.pt"
        ff_res = post_json(9001, "/encode_first_frame", {
            "image_path": args.image,
            "width": args.width,
            "height": args.height,
            "out_path": ff_path,
        })
        print(f"[I2V] Port 9001 first-frame VAE encoded: {ff_res}", flush=True)
        ff_lat = torch.load(ff_path, map_location="cpu", weights_only=False)["first_frame_latent"]
        samples_v = vid_lat["samples"].clone()
        samples_v[:, :, :ff_lat.shape[2]] = ff_lat
        nmask = get_noise_mask(vid_lat)
        nmask[:, :, :ff_lat.shape[2]] = 1.0 - float(args.image_strength)
        vid_lat = {"samples": samples_v, "noise_mask": nmask}
    aud_lat = LTXVEmptyLatentAudio.execute(args.frames, args.fps, 1, a_vae)[0]
    av_lat = LTXVConcatAVLatent.execute(vid_lat, aud_lat)[0]
    samples_in = av_lat["samples"]
    noise_mask = av_lat.get("noise_mask", None)
    print(f"[LATENT] video={tuple(samples_in.unbind()[0].shape)} audio={tuple(samples_in.unbind()[1].shape)}", flush=True)

    model_patcher = load_ltx25_gguf(
        "/mnt/4tbs/models/diffusion_models/ltx25_uncensored_v1.1-Q4_K_M.gguf",
        resident_blocks=0,
    )

    t_conn = time.time()
    with torch.inference_mode():
        dm = model_patcher.model.diffusion_model
        for c_list in (pos_cond, neg_cond):
            t_in = c_list[0][0].to(device="cuda", dtype=torch.float32)
            t_proc = dm.preprocess_text_embeds(t_in, unprocessed=True)
            c_list[0][0] = t_proc.cpu()
            c_list[0][1]["unprocessed_ltxav_embeds"] = False
        move_submodule(dm.video_embeddings_connector, "cpu", resident_linear=False)
        move_submodule(dm.audio_embeddings_connector, "cpu", resident_linear=False)
        torch.cuda.empty_cache()
    from gguf_ltx25 import install_block_prefetch_hooks
    for idx in range(min(args.resident_blocks, len(dm.transformer_blocks))):
        move_submodule(dm.transformer_blocks[idx], "cuda", resident_linear=True)
    install_block_prefetch_hooks(dm.transformer_blocks)
    print(f"[CONN] preprocess_text_embeds in {time.time()-t_conn:.2f}s, vram={torch.cuda.memory_allocated()/1024**2:.1f} MiB", flush=True)

    step_times = []
    t_prev = [time.time()]

    def cb(step, x0, x, total_steps):
        torch.cuda.synchronize()
        now = time.time()
        dt = now - t_prev[0]
        t_prev[0] = now
        step_times.append(dt)
        extra = ""
        if ws.profile:
            extra = (
                f" | h2d={ws.stats['h2d_s']:.2f}s deq={ws.stats['dequant_s']:.2f}s "
                f"gemm={ws.stats['gemm_s']:.2f}s attn={ws.stats['attn_s']:.2f}s "
                f"calls={ws.stats['linear_calls']}(dp4a={ws.stats['dp4a_calls']},fa={ws.stats['fa_calls']})"
            )
            ws.profile = False
            ws.reset_stats()
        print(f"[STEP {step+1}/{total_steps}] {dt:.2f}s (vram_peak={torch.cuda.max_memory_allocated()/1024**2:.1f} MiB){extra}", flush=True)

    noise = comfy.sample.prepare_noise(samples_in, args.seed, None)
    if args.profile_step0:
        ws.profile = True
        ws.reset_stats()

    t_dit = time.time()
    with torch.inference_mode():
        out_av = comfy.sample.sample(
            model_patcher,
            noise,
            args.steps,
            args.cfg,
            "euler",
            "simple",
            pos_cond,
            neg_cond,
            samples_in,
            denoise=1.0,
            callback=cb,
            disable_pbar=True,
            noise_mask=noise_mask,
            seed=args.seed,
        )
    torch.cuda.synchronize()
    dit_s = time.time() - t_dit
    print(f"[DIT DONE] {dit_s:.2f}s ({dit_s/args.steps:.2f} s/step), peak_vram={torch.cuda.max_memory_allocated()/1024**2:.1f} MiB", flush=True)

    # Free ALL DiT + workspace GPU memory before VideoVAE
    dm = model_patcher.model.diffusion_model
    move_submodule(dm, "cpu", resident_linear=False)
    del model_patcher, dm
    ws.w_f32 = torch.empty((0,), dtype=torch.float32, device="cuda")
    ws.q_u8 = torch.empty((0,), dtype=torch.uint8, device="cuda")
    ws.blk_bufs = []
    ws.prefetched_slot.clear()
    ws.xq_i32 = torch.empty((0,), dtype=torch.int32, device="cuda")
    ws.xds_f32 = torch.empty((0,), dtype=torch.float32, device="cuda")
    ws.fa_i8 = torch.empty((0,), dtype=torch.int8, device="cuda")
    ws.fa_f32 = torch.empty((0,), dtype=torch.float32, device="cuda")
    gc.collect()
    torch.cuda.empty_cache()

    sep_v, sep_a = LTXVSeparateAVLatent.execute({"samples": out_av})
    z_v = sep_v["samples"]
    z_a_cpu = sep_a["samples"].cpu()
    torch.save({"video_latent": z_v.cpu(), "audio_latent": z_a_cpu}, f"{args.out_prefix}_latents.pt")

    if args.compare_latents and os.path.exists(args.compare_latents):
        ref = torch.load(args.compare_latents, map_location="cpu", weights_only=False)
        cv = torch.nn.functional.cosine_similarity(ref["video_latent"].flatten(), z_v.cpu().flatten(), dim=0).item()
        ca = torch.nn.functional.cosine_similarity(ref["audio_latent"].flatten(), z_a_cpu.flatten(), dim=0).item()
        print(f"[PARITY vs baseline] video_cos={cv:.6f}, audio_cos={ca:.6f}", flush=True)

    del out_av, samples_in, noise, noise_mask, sep_v, sep_a
    gc.collect()
    torch.cuda.empty_cache()

    if args.skip_vae:
        print(f"[SKIP_VAE] total_wall={time.time()-t_all:.2f}s", flush=True)
        return

    t_vae = time.time()
    with torch.inference_mode():
        v_sd, v_meta = comfy.utils.load_torch_file("/mnt/4tbs/models/vae/ltx25_uncensored_video_vae.safetensors", return_metadata=True)
        v_vae = comfy.sd.VAE(sd=v_sd, metadata=v_meta)
        del v_sd
        prev_bench = torch.backends.cudnn.benchmark
        torch.backends.cudnn.benchmark = True
        try:
            frames_t = v_vae.decode_tiled(z_v, tile_x=args.tile_x, tile_y=args.tile_y, overlap=args.overlap, tile_t=args.tile_t, overlap_t=args.overlap_t)
        finally:
            torch.backends.cudnn.benchmark = prev_bench
        del v_vae
        gc.collect()
        torch.cuda.empty_cache()

        a_wav = a_vae.decode(z_a_cpu).movedim(-1, 1).cpu()
        sr = int(a_vae.first_stage_model.output_sample_rate)
    vae_s = time.time() - t_vae
    print(f"[VAE DONE] {vae_s:.2f}s, frames={tuple(frames_t.shape)}, audio={tuple(a_wav.shape)} @ {sr}Hz", flush=True)

    vid_u8 = (frames_t[0].clamp(0, 1).cpu().numpy() * 255.0).round().astype(np.uint8)
    wav_np = a_wav[0].numpy()
    wav_rms = float(np.sqrt(np.mean(wav_np ** 2)))
    wav_peak = float(np.max(np.abs(wav_np)))
    print(f"[AUDIO] rms={wav_rms:.5f}, peak={wav_peak:.5f}, duration={wav_np.shape[1]/sr:.2f}s", flush=True)

    wav_path = f"{args.out_prefix}.wav"
    pcm = (np.clip(wav_np.T, -1.0, 1.0) * 32767.0).astype(np.int16)
    with wave.open(wav_path, "wb") as wf:
        wf.setnchannels(pcm.shape[1])
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())

    mp4_path = f"{args.out_prefix}.mp4"
    F_cnt, H, W, _ = vid_u8.shape
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(args.fps), "-i", "-",
        "-i", wav_path,
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "16",
        "-c:a", "aac", "-b:a", "192k", "-shortest",
        mp4_path,
    ]
    subprocess.run(cmd, input=vid_u8.tobytes(), check=True)

    from PIL import Image
    idxs = sorted(set([0, F_cnt // 4, F_cnt // 2, (3 * F_cnt) // 4, F_cnt - 1]))
    for k, fi in enumerate(idxs):
        Image.fromarray(vid_u8[fi]).save(f"{args.out_prefix}_f{k:02d}.png")
    print(f"[OUT] {mp4_path} ({os.path.getsize(mp4_path)/1024:.1f} KiB), total_wall={time.time()-t_all:.2f}s", flush=True)


if __name__ == "__main__":
    main()
