# Repository Guidelines for Agents

## Mandatory Python / Conda Environment Rule

**ALL code execution in this repository MUST run inside the `rabbitqcache` conda environment** (`/home/zijie/anaconda3/envs/rabbitqcache`).

This applies without exception to:
- Running Python scripts, unit tests, kernel benchmarks, and accuracy/efficiency benchmarks (`benchmark/`, `RabitQCache-Efficiency/test/`, etc.)
- Installing, upgrading, or inspecting Python packages (`pip`, `uv pip`)
- Compiling or rebuilding C++/CUDA/Triton extensions (including `RabitQCache-Efficiency/vllm` and root `rabitqcache`)

Never execute repository code with system Python, conda `base`, or any other conda environment.

### How to Activate / Invoke

```bash
source /home/zijie/anaconda3/etc/profile.d/conda.sh
conda activate rabbitqcache
```

Activating `rabbitqcache` automatically configures CUDA 12.8 via `$CONDA_PREFIX/etc/conda/activate.d/cuda_12_8.sh`:
- `CUDA_HOME=/usr/local/cuda-12.8`
- `PATH=/usr/local/cuda-12.8/bin:$PATH`
- `LD_LIBRARY_PATH=/usr/local/cuda-12.8/lib64:...`

If invoking non-interactively without activating, always run through `source /home/zijie/anaconda3/etc/profile.d/conda.sh && conda activate rabbitqcache && <command>` so the CUDA 12.8 hook is loaded (note: the system default `PATH` has `cuda-12.1` ahead of `cuda-12.8`).

## Repository Layout & Build Notes

- **Accuracy evaluation framework**: `rabitqcache/` (editable install) + `benchmark/` (LongBench, RULER, GSM8K, AIME25, passkey)
- **vLLM V1 efficiency integration**: `RabitQCache-Efficiency/vllm/` (editable install, includes custom CUDA kernels in `csrc/rabitq_int4_binary.cu`) + `RabitQCache-Efficiency/test/`
- **Rebuilding vLLM C++/CUDA extensions** on this machine (6× RTX 3090, `sm_86`):
  ```bash
  source /home/zijie/anaconda3/etc/profile.d/conda.sh && conda activate rabbitqcache
  cd RabitQCache-Efficiency/vllm
  TORCH_CUDA_ARCH_LIST="8.6" MAX_JOBS=192 NVCC_THREADS=4 \
    CMAKE_POLICY_VERSION_MINIMUM=3.5 SETUPTOOLS_SCM_PRETEND_VERSION="0.10.2.dev0" \
    pip install -e . --no-build-isolation --no-deps
  ```
  (Note: `vllm/setup.py` computes Ninja concurrency as `MAX_JOBS // NVCC_THREADS`, so `MAX_JOBS=192 NVCC_THREADS=4` runs `ninja -j 48`.)
