# LookAtMyQuant Swift Runtime (iOS & macOS)

Standalone Swift Package (`LookAtMyQuantInkling`) built on [`mlx-swift`](https://github.com/ml-explore/mlx-swift) for running bit-packed **Inkling-2-Mini** builds on iOS 18+ and macOS 15+, including the **3.9+5.6 GB** memory-and-disk flash split ([`shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-3.9-5.6GB`](https://huggingface.co/shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-3.9-5.6GB)) and optional 4-bit DSpark speculative drafting.

## What is included

- `InklingKernels.swift` — custom Metal trellis (`ht1`–`ht3`, `rtr1`–`rtr4`), Lloyd-Max, and NVFP4 matmul/matmul-gather kernels plus Sylvester/Paley randomized Hadamard transforms.
- `Inkling.swift` — looped 48-visit Inkling-2-Mini decoder, KV cache, `InklingRunner` generation loop, and `DSparkDrafter`.
- `InklingSplit.swift` — RAM+flash split store (`inkling2-split-v1` / `inkling2-split-v2`): page-aligned `pread` with `F_NOCACHE` and double-buffered async I/O overlapped with GPU compute, grouped prefill streaming, cold-expert LRU cache, memory-mapped `int8 + fp16` token embeddings (`embed_int8.bin`), dual mode-switched routers (`routers_effort0.safetensors` auto-selected for `reasoning_effort = 0` prompts with zero extra resident RAM), and the Stage-2 layer-18 `mmap` Product-Key Memory + Empirical-Bayes oblique tree (`l18_memory_flash.bin` / `l18_memory_ram.safetensors`).
- `lamq-inkling-swift` — minimal macOS CLI runner for token-ID parity checks and speed benchmarks.

## Measured performance on iPhone Air (`3.9+5.6 GB`)

Measured on an iPhone Air (A19 Pro, Release build, thermal state nominal) running `shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-3.9-5.6GB` with default routing (`bias = 0.0`, `256 MB` LRU cache):

- **Decode speed:** **8.5–11.0 tok/s** (`10.98 tok/s` high-effort math, `10.26 tok/s` high-effort reasoning, `10.19 tok/s` math, `8.98 tok/s` reasoning, `8.90 tok/s` code, `8.52 tok/s` prose)
- **Time to first token:** **1.59–3.56 s** (34–62 prompt tokens)
- **Peak memory footprint:** **3.81–3.84 GB**
- **Parity vs. macOS Python MLX split runtime:** **304 / 304 tokens exact** across all 6 prompts

## Adding to an iOS or macOS Xcode project

Add this package via **File → Add Package Dependencies…** (pointing to `runtime_swift/` in a local clone of `https://github.com/ShinMegamiBoson/lookatmyquant`) or reference it in your `Package.swift`:

```swift
dependencies: [
    .package(path: "../lookatmyquant/runtime_swift"),
]
```

### Required iOS entitlements

For the `3.9+5.6 GB` build (~`3.84 GB` peak physical footprint) on iOS, enable these standard entitlements in your app's `.entitlements` file:

```xml
<key>com.apple.developer.kernel.increased-memory-limit</key>
<true/>
<key>com.apple.developer.kernel.extended-virtual-addressing</key>
<true/>
```

## Basic Swift usage

```swift
import Foundation
import LookAtMyQuantInkling

// Optional overrides (set before loading):
InklingSplitStore.cacheBytesOverride = 256_000_000
InklingSplitStore.routerBiasDelta = 0.0
InklingSplitStore.routerModeOverride = .auto // .auto (default), .highEffort, or .effort0

// Directory containing the downloaded Hugging Face model files (split.json, layer_*.safetensors, layer_*_cold.bin, ...)
let modelDir = URL(fileURLWithPath: "/path/to/Inkling-2-Mini-LookAtMyQuant-3.9-5.6GB")
let model = try Inkling2Model(directory: modelDir)

// Greedy generation from tokenized prompt IDs
let result = InklingRunner.generate(
    target: model,
    prompt: promptTokenIds,
    maxTokens: 256
)
print("Generated \(result.generatedTokens) tokens at \(result.decodeTokensPerSecond) tok/s (peak \(result.footprintPeakGB) GB)")
```

For token-by-token streaming or custom sampling, create a cache with `let cache = model.makeCache()` and call `model.forwardCore(tokenIds, cache: cache, allLogits: false)` (returns logits) or `model.forwardGreedy(tokenIds, cache: cache, allPositions: false)` (returns argmax token IDs directly).

## Building and testing on macOS

Because `mlx-swift` compiles Metal shader libraries (`.metallib`), build and test with `xcodebuild`:

```sh
cd runtime_swift
xcodebuild test -scheme LookAtMyQuantInkling-Package -destination 'platform=macOS'
xcodebuild build -scheme LookAtMyQuantInkling -destination 'generic/platform=iOS'
```
