# Testing Checklist (`feat/shared-compile-and-fp8`)

This checklist covers verification for this branch and the remaining unverified hardware/quality benchmarks.

## 1. Automated Unit Tests (Required Before Merging)

Run on any machine with PyTorch installed (CPU or GPU — covers **41 tests**, including the new shared-compile, progress bar, `--passes-per-stem` validation, `--fp8` guard, and `dereverb` / `fp16` / `bf16` tests):

```bash
python3 -m unittest discover -s tests -v
```

Specifically verify:
- `test_shared_compile_compiles_once_for_identical_separators` passes (confirms `torch.compile` runs once and each stem uses its own weights)
- `test_fp8_rejects_cpu_and_pre_ada_cuda` passes
- `test_progress_callback_reports_completion` and `test_notes_cpu_fallback_only_when_device_is_omitted` pass
- `test_cli_rejects_unknown_or_residual_passes_per_stem` passes
- `test_compile_model_skips_when_disabled_or_low_vram` passes

## 2. Live CUDA Verification

### Shared `torch.compile` (`functional_call`) — Default on CUDA
- Run `stem-fission song.wav --model v1-Large --quality medium` (default `compile_model=True`) and confirm:
  - [ ] Only **1** full compile warmup happens for `vocals`, `drums`, and `bass` (`~27s` stem 1 + `~2s` stems 2 & 3 instead of `~3×30s`)
  - [ ] Output stems are finite and match `--no-compile` (expected `SNR >= 60 dB`)
  - [ ] Peak VRAM stays around `~4.1 GiB` (`fp16` `v1-Large`) / `~5.1 GiB` (`fp16` `dereverb-v1-Large`)
- Test single-stem & single-separator paths:
  - [ ] `stem-fission song.wav --model v1-Large --stems vocals`
  - [ ] `stem-fission song.wav --model v1-Small --quality medium`
  - [ ] `stem-fission vocals.wav --model dereverb-v1-Large --quality medium`
- Test `--low-vram` path (also verifies `try/finally` device restoration and staged progress bar):
  - [ ] `stem-fission song.wav --model v1-Large --quality medium --low-vram`
- Test CLI progress bar & flags:
  - [ ] Default shows progress bar with elapsed/ETA on stderr (TTY `\r` updates, non-TTY 25% steps)
  - [ ] `-q` / `--quiet` silences progress bar
  - [ ] `--passes-per-stem guitar=2` and `--passes-per-stem other=2` exit early with a clear error before downloading weights

## 3. Non-T4 GPU Benchmarks (Pending)

### Ada / Hopper / Blackwell (`L4`, `RTX 4090`, `H100`, `sm_89+`, `bf16`)
- [ ] **`--fp8` (`torchao` dynamic `FP8 W8A8`):**
  - Run `stem-fission song.wav --model v1-Large --quality medium --fp8`
  - Confirm `gate` (`512 -> 8`) is cleanly skipped, no `cublasLt` error, finite output, and record speedup, peak VRAM, and SNR vs default `bf16`
  - Confirm `--fp8` works with `torch.compile(mode="default")` (per-separator fallback when `fp8=True`)
- [ ] **`SDPA` backend comparison:** `CUDNN_ATTENTION` vs `FLASH_ATTENTION` on `Time [256, 8, 801, 64]` and `Band [801, 8, 256, 64]`
- [ ] **`mode="max-autotune-no-cudagraphs"` vs `mode="default"`** (skipped on T4 due to low SM count; check whether high-SM GPUs benefit)
- [ ] **`v1-Large` `B=2` chunk batching** on high-SM / large-VRAM GPUs (`A100` / `H100`)

### Ampere (`RTX 3060`, `RTX 3090`, `A100`, `sm_80–86`, `bf16`)
- [ ] Measure default `bf16` peak VRAM & RTF for `v1-Large` `medium` / `high` / `highest`
- [ ] Optional: check whether compiled `INT8 W8A8` (`torch._int_mm` / `torchao`) works on `sm_80+` `cublasLt` (unsupported on T4 `sm_75` / `cu130`)

## 4. TPU (`v5e-1`, `bfloat16`, `torch_xla`) (Pending Capacity)

- [ ] `_default_device()` returns `xla:0` / `tpu`, `_default_dtype()` returns `torch.bfloat16`
- [ ] Full `unittest` suite passes on TPU VM
- [ ] Smoke test + real `v1-Small` and `v1-Large` `bf16` runs produce finite outputs (record warmup compile + steady-state RTF + HBM usage)
- [ ] Compare `torch.compile(..., backend="openxla")` vs eager XLA
- [ ] Test MXU 128-alignment (`801 -> 896`, `1025 -> 1088`)
- [ ] Measure STFT-domain 3-pass (`#21`) and exact linear STFT/ISTFT halving (cutting CPU↔TPU roundtrips/bytes)

## 5. Real-Song Quality Checks (Pending)

Compare on a full real song (with vocals, drums, bass, and other instruments):
- [ ] `highest` (`3p, ov=4`) vs `highest-322` (`vocals=3, drums=2, bass=2, ov=4`) vs `highest-2p` (`2p, ov=4`)
- [ ] `high` (`3p, ov=2`) vs `high-2p` (`2p, ov=2`)
- [ ] `--adaptive-exit-db -25` pass count, speedup, and perceptual quality
- [ ] Streamed `save_wav` output matches exact 32-bit float WAV length, sample rate, and waveform
