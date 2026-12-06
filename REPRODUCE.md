# Build and reproduce

Measured on December 6, 2026, with a single Radeon RX 7900 XTX (gfx1100, 24 GB), Ryzen 7 9800X3D and about 46 GiB of usable system RAM. The host ran Arch Linux 7.3.6-arch1-2 and ROCm 10.2.0. Source preparation and compilation below target a Linux ROCm development host.

## Engine and weights

Check out Strata at the fixed revision and apply the included MIT-licensed patch. All three kernel-file changes were present in the measured build and shared by both benchmark arms. [Pinned Strata source](https://github.com/Niko1221/Strata/tree/beca9950f5594aa03be0f2b2cffaeb5da4fe2eeb) · [AMD HIP build instructions](https://github.com/Niko1221/Strata/blob/beca9950f5594aa03be0f2b2cffaeb5da4fe2eeb/docs/AMD_HIP.md)

```sh
# Run from the directory containing this release. Use absolute paths.
repo="$PWD"
git clone https://github.com/Niko1221/Strata.git strata-src
cd strata-src
git checkout beca9950f5594aa03be0f2b2cffaeb5da4fe2eeb
git apply "$repo/strata-gfx1100.patch"

cmake -S engine -B build-hip -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=/opt/rocm \
  -DCMAKE_HIP_COMPILER=/opt/rocm/lib/llvm/bin/clang++ \
  -DCMAKE_HIP_ARCHITECTURES=gfx1100 -DSTRATA_GEOMETRY=q4_lite \
  -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF -DSTRATA_ENABLE_SYCL=OFF
cmake --build build-hip --target strata
cmake -S terminal/tools/vision -B build-vision -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DSTRATA_PORTABLE=OFF
cmake --build build-vision --target strata-vision
mkdir -p "$repo/bin"
cp build-hip/strata build-vision/bin/strata-vision "$repo/bin/"

python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r terminal/requirements.txt huggingface_hub
```

Download the exact input revisions and prepare the runtime assets. The primary GGUF alone is about 36 GB. The trunk view, vision file, draft and intermediate build files use additional storage. [Target GGUF](https://huggingface.co/OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF/tree/81a0b3d826fcfb27cdc3a04ee91df94218a451d7) · [DFlash2 checkpoint](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/tree/cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7)

```sh
models="$repo/models"
packed="$repo/packed"
hf download OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF \
  Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf mmproj-Qwen4-35B-A3B-Uncensored-BF16.gguf \
  --revision 81a0b3d826fcfb27cdc3a04ee91df94218a451d7 --local-dir "$models"
hf download RadixArk/Qwen4-35B-A3B-Dflash2 model.safetensors config.json \
  --revision cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7 --local-dir "$models/draft"

mkdir -p "$packed"
python terminal/tools/qwen4_split_gguf.py \
  --gguf "$models/Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf" --out "$packed/trunk.gguf"
python terminal/tools/iq_pack.py --gguf "$packed/trunk.gguf" --out "$packed/pack" --compat-bf16
python terminal/tools/dflash2_pack.py "$models/draft/model.safetensors" \
  "$models/draft/config.json" "$packed/qwen4-dflash2-q8.pack"
python "$repo/prepare-profile.py" "$packed/uniform-40x256.bin"
```

`SHA256SUMS.txt` records the original asset and binary hashes. Build paths, toolchains or repacks can change derived-file hashes. The measured binary was Strata engine 0.1.73. The patch was checked against the pinned source, and the profile generator reproduces the archived hash. A new full build and end-to-end GPU replay of this public package remain unverified.

## Record a paired run

Start a fresh server for each arm so GPU residency and caches can be measured consistently. In the original deployment, the trunk file was read once before engine launch to warm OS page cache. Keep the same settings on both arms. The captured short-task requests use `xhigh`, an 8,192-token completion limit and the original tool descriptors. The replay sends the three requests and a warm-up directly to the server. It reports decode rate and full request time. The extended 13-, 100- and 128-task runs used live OpenCode and are available as recorded evidence.

```sh
width=3  # Repeat with 6 after stopping the first server.
run="$repo/run-$width"
mkdir -p "$run"
python "$repo/replay.py" config --bin "$repo/bin" --models "$models" \
  --packed "$packed" --run "$run" --width "$width" > "$run/engine.json"
cat "$packed/trunk.gguf" > /dev/null
export QWEN_STRATA_TERMINAL="$PWD/terminal" QWEN_RELEASE_TOOL_RENDER=1 ROCR_VISIBLE_DEVICES=0
python -u "$repo/serve_qwen.py" --engine strata --config "$run/engine.json" \
  --host 127.0.0.1 --port 18097 --parallel 1 --strict-model --offline
```

In another terminal, run `python3 replay.py run --sample greedy` for seed 192613 at temperature 0, or `python3 replay.py run --sample default` for seed 192612 and the configured live sampling defaults. Pair both sides within a sampling mode. If the engine configuration uses a different port, set `--endpoint` to its chat completions endpoint. Stop each arm before starting the next. The archived system messages have their workspace paths normalized, which can shift token counts and timings during replay. Add `--production` with `--width 4` to render the later deployment variant with device-hit planning and route-window batching.

`python3 replay.py verify` uses the original logged rate, matching hashes and matching prompt/cache token counts. In `evidence.json`, the two wide-window checkpoint records include per-request token counts, draft/accepted counts and latency. The later full runs distinguish valid pairs from attempts and compare speed on jointly correct tasks. The Vulkan comparison used each engine's deployed context and naturally observed caches, so its decode ratio is a deployment comparison with multiple variables.
