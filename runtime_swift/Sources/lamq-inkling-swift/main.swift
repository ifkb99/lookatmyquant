import Foundation
import LookAtMyQuantInkling
import MLX

func usage() -> Never {
    fputs(
        """
        Usage: lamq-inkling-swift --model <dir> --prompt-ids <id,id,...> [--max-tokens 64] [--cache-mb 256] [--bias 0.0] [--router-mode auto|he|effort0] [--no-eos]
        """,
        stderr
    )
    exit(2)
}

var modelPath: String?
var promptIdsRaw: String?
var maxTokens = 64
var cacheMB: Int?
var routerBias: Float = 0.0
var routerMode: InklingRouterMode = .auto
var ignoreEOS = false

var i = 1
let args = CommandLine.arguments
while i < args.count {
    switch args[i] {
    case "--model":
        i += 1; guard i < args.count else { usage() }
        modelPath = args[i]
    case "--prompt-ids":
        i += 1; guard i < args.count else { usage() }
        promptIdsRaw = args[i]
    case "--max-tokens":
        i += 1; guard i < args.count, let v = Int(args[i]) else { usage() }
        maxTokens = v
    case "--cache-mb":
        i += 1; guard i < args.count, let v = Int(args[i]) else { usage() }
        cacheMB = v
    case "--bias":
        i += 1; guard i < args.count, let v = Float(args[i]) else { usage() }
        routerBias = v
    case "--router-mode":
        i += 1; guard i < args.count, let m = InklingRouterMode(rawValue: args[i]) else { usage() }
        routerMode = m
    case "--no-eos":
        ignoreEOS = true
    default:
        usage()
    }
    i += 1
}

guard let modelPath, let promptIdsRaw else { usage() }
let promptIds = promptIdsRaw.split(separator: ",").compactMap { Int($0.trimmingCharacters(in: .whitespaces)) }
guard !promptIds.isEmpty else { usage() }

if let cacheMB {
    InklingSplitStore.cacheBytesOverride = cacheMB * 1_000_000
}
InklingSplitStore.routerBiasDelta = routerBias
InklingSplitStore.routerModeOverride = routerMode

let tLoad0 = CFAbsoluteTimeGetCurrent()
let modelURL = URL(fileURLWithPath: modelPath)
let model: Inkling2Model
do {
    model = try Inkling2Model(directory: modelURL)
} catch {
    fputs("Failed to load model from \(modelPath): \(error)\n", stderr)
    exit(1)
}
let loadS = CFAbsoluteTimeGetCurrent() - tLoad0
let memLoaded = InklingMemoryInfo.footprintGB()
print(String(format: "[load] %.2fs footprint=%.3fGB peak=%.3fGB split=%@", loadS, memLoaded.current, memLoaded.peak, model.split != nil ? "yes" : "no"))

model.split?.resetStats()
let eos: Set<Int> = ignoreEOS ? [] : [200_010, 200_006, 199_999]
let res = InklingRunner.generate(
    target: model,
    drafter: nil,
    prompt: promptIds,
    maxTokens: maxTokens,
    eosIds: eos,
    name: modelURL.lastPathComponent
)

print(String(
    format: "[gen] tokens=%d ttft=%.2fs decode=%.2f tok/s peak=%.3fGB thermal=%@",
    res.generatedTokens, res.timeToFirstTokenS, res.decodeTokensPerSecond, res.footprintPeakGB, res.thermal
))
if let store = model.split {
    let pre = store.prefillStats
    let dec = store.stats - pre
    let tokN = max(1, res.generatedTokens - 1)
    let hitPct = dec.calls > 0 ? 100.0 * Double(dec.kept + dec.cached) / Double(dec.calls) : 0
    print(String(
        format: "[split] mode=%@ switches=%d prefill_mb=%.1f decode_mb_per_tok=%.1f hit=%.1f%% l18_kb_per_tok=%.1f",
        store.activeRouterMode.rawValue,
        store.stats.routerSwitches,
        Double(pre.bytesRead) / 1e6,
        Double(dec.bytesRead) / 1e6 / Double(tokN),
        hitPct,
        Double(dec.l18BytesRead) / 1e3 / Double(tokN)
    ))
}
print("[ids] \(res.tokenIds)")
