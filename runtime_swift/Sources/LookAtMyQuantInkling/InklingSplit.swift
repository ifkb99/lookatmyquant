import Foundation
import MLX

/// A memory-and-disk split of bit-packed Inkling-2-Mini (`inkling2-split-v1` / `inkling2-split-v2`, keyed on `split.json`).
/// Each layer's most-called experts are loaded with the layer and stay; the others sit in a raw `layer_XX_cold.bin`,
/// one page-aligned record an expert, and are read when the router picks them, through a small cache of the most
/// recently used. The input table is 8-bit rows, memory-mapped.

protocol InklingEmbedding {
    func callAsFunction(_ inputIds: [Int]) -> MLXArray
}

protocol InklingMoELayer {
    var allArrays: [MLXArray] { get }
    func callAsFunction(_ hiddenStates: MLXArray) -> MLXArray
}

extension InklingPackedEmbed: InklingEmbedding {}
extension InklingPackedMoE: InklingMoELayer {}

public struct InklingSplitManifest: Decodable {
    public struct Side: Decodable {
        public let fid: Int
        public let loc: Int?       // kept: its place in the layer's resident slab of that format
        public let codes: Int?     // left on disk: bytes of codes, then of scales, in its record
        public let scales: Int?
        public let outer: Float?   // nvfp4's scale for the whole expert
    }

    public struct Expert: Decodable {
        public let kept: Bool
        public let gu: Side
        public let dn: Side
        public let off: Int?
        public let len: Int?
    }

    public struct Layer: Decodable {
        public let cold_file: String
        public let experts: [Expert]
    }

    public struct Embed: Decodable {
        public let file: String
        public let rows: Int
        public let dim: Int
        public let scales_offset: Int
    }

    public struct L18PKM: Decodable {
        public let sub_k: Int
        public let n_heads: Int
        public let key_dim: Int
        public let top_k: Int
        public let emb_dim: Int
        public let silence_margin: Float
        public let offset: Int
        public let packed_bytes: Int
        public let scale_bytes: Int
        public let num_rows: Int
    }

    public struct L18TreeSpec: Decodable {
        public let num_nodes: Int
        public let num_leaves: Int
        public let max_depth: Int
        public let offset: Int
        public let packed_bytes: Int
        public let scale_bytes: Int
    }

    public struct L18Tree: Decodable {
        public let rank: Int
        public let route_dim: Int
        public let silence_margin: Float
        public let trees: [L18TreeSpec]
    }

    public struct L18: Decodable {
        public let layer_idx: Int
        public let flash_file: String
        public let ram_file: String
        public let special_ids: [Int]
        public let pkm: L18PKM
        public let tree: L18Tree
    }

    public struct DualRouters: Decodable {
        public let effort0_file: String
        public let he_file: String
        public let effort0_marker_ids: [Int]
        public let bypass_l18_on_effort0: Bool?
    }

    public let cache_bytes: Int
    public let kept_experts: Int
    public let kept_bytes: Int
    public let cold_experts: Int
    public let cold_bytes: Int
    public let page: Int
    public let embed: Embed
    public let l18: L18?
    public let dual_routers: DualRouters?
    public let layers: [Layer]
}

public enum InklingRouterMode: String, Sendable {
    case auto
    case highEffort = "he"
    case effort0
}

public final class InklingSplitStore {
    /// Set before the model loads: a cache size other than the build's, a prefill chunk size, a bonus added to the
    /// router score of every expert kept in memory (0 leaves the model's routing as it is), and an optional dual-router mode override.
    nonisolated(unsafe) public static var cacheBytesOverride: Int?
    nonisolated(unsafe) public static var prefillChunkOverride: Int?
    nonisolated(unsafe) public static var routerBiasDelta: Float = 0
    nonisolated(unsafe) public static var routerModeOverride: InklingRouterMode = .auto

    public static let defaultEffort0MarkerIds: [Int] = [200002, 200004, 34182, 279, 154554, 150628, 25, 220, 15, 200010]
    private static let tokMsgUser = 200000

    public struct Stats: Sendable {
        public var calls = 0          // expert uses: one for each of a token's eight experts at each layer visit
        public var kept = 0           // served by an expert that stays in memory
        public var cached = 0         // served by an expert read earlier and still in the cache
        public var reads = 0          // experts read from disk
        public var bytesRead = 0
        public var readSeconds = 0.0
        public var moeCalls = 0
        public var l18Calls = 0
        public var l18BytesRead = 0
        public var l18Seconds = 0.0
        public var routerSwitches = 0

        public init(calls: Int = 0, kept: Int = 0, cached: Int = 0, reads: Int = 0, bytesRead: Int = 0, readSeconds: Double = 0.0, moeCalls: Int = 0, l18Calls: Int = 0, l18BytesRead: Int = 0, l18Seconds: Double = 0.0, routerSwitches: Int = 0) {
            self.calls = calls; self.kept = kept; self.cached = cached; self.reads = reads
            self.bytesRead = bytesRead; self.readSeconds = readSeconds; self.moeCalls = moeCalls
            self.l18Calls = l18Calls; self.l18BytesRead = l18BytesRead; self.l18Seconds = l18Seconds
            self.routerSwitches = routerSwitches
        }

        public static func - (a: Stats, b: Stats) -> Stats {
            Stats(calls: a.calls - b.calls, kept: a.kept - b.kept, cached: a.cached - b.cached, reads: a.reads - b.reads,
                  bytesRead: a.bytesRead - b.bytesRead, readSeconds: a.readSeconds - b.readSeconds, moeCalls: a.moeCalls - b.moeCalls,
                  l18Calls: a.l18Calls - b.l18Calls, l18BytesRead: a.l18BytesRead - b.l18BytesRead, l18Seconds: a.l18Seconds - b.l18Seconds,
                  routerSwitches: a.routerSwitches - b.routerSwitches)
        }
    }

    struct Side {
        let fid: Int
        let codes: MLXArray
        let scales: MLXArray
        let outer: MLXArray?
    }

    final class Entry {
        let gu: Side
        let dn: Side
        let bytes: Int
        var tick: UInt64 = 0

        init(gu: Side, dn: Side, bytes: Int) {
            self.gu = gu
            self.dn = dn
            self.bytes = bytes
        }
    }

    private struct Key: Hashable {
        let layer: Int
        let eid: Int
    }

    final class PrefetchJob: @unchecked Sendable {
        let layer: Int
        let eid: Int
        let slot: Int
        let len: Int
        let group = DispatchGroup()
        var readSeconds: Double = 0

        init(layer: Int, eid: Int, slot: Int, len: Int) {
            self.layer = layer
            self.eid = eid
            self.slot = slot
            self.len = len
        }
    }

    public let directory: URL
    public let manifest: InklingSplitManifest
    public let cacheLimit: Int
    public let routerBiasDelta: Float
    public let routerModeOverride: InklingRouterMode
    public internal(set) var activeRouterMode: InklingRouterMode = .highEffort
    public private(set) var stats = Stats()
    public private(set) var prefillStats = Stats()
    public private(set) var cacheBytes = 0
    public private(set) var cachePeakBytes = 0
    private var cache: [Key: Entry] = [:]
    private var tick: UInt64 = 0
    private var fds: [Int32] = []
    private let buffers: [UnsafeMutableRawPointer]
    private let bufferBytes: Int
    private let ioQueue = DispatchQueue(label: "lamq.inkling.split.io", qos: .userInitiated)

    init(directory: URL) throws {
        self.directory = directory
        manifest = try JSONDecoder().decode(InklingSplitManifest.self, from: Data(contentsOf: directory.appending(path: "split.json")))
        cacheLimit = Self.cacheBytesOverride ?? manifest.cache_bytes
        routerBiasDelta = Self.routerBiasDelta
        routerModeOverride = Self.routerModeOverride
        let page = manifest.page
        let longest = manifest.layers.flatMap(\.experts).compactMap(\.len).max() ?? page
        bufferBytes = (longest + page - 1) / page * page
        var bufs: [UnsafeMutableRawPointer] = []
        for _ in 0 ..< 2 {
            var raw: UnsafeMutableRawPointer?
            guard posix_memalign(&raw, page, bufferBytes) == 0, let raw else {
                for b in bufs { free(b) }
                throw NSError(domain: "InklingSplitStore", code: 1, userInfo: [NSLocalizedDescriptionKey: "no read buffer"])
            }
            bufs.append(raw)
        }
        buffers = bufs
        for layer in manifest.layers {
            let fd = open(directory.appending(path: layer.cold_file).path, O_RDONLY)
            guard fd >= 0 else {
                throw NSError(domain: "InklingSplitStore", code: 2, userInfo: [NSLocalizedDescriptionKey: "cannot open \(layer.cold_file)"])
            }
            _ = fcntl(fd, F_NOCACHE, 1)    // a read goes to the flash and leaves nothing in the file cache
            _ = fcntl(fd, F_RDAHEAD, 0)
            fds.append(fd)
        }
    }

    deinit {
        ioQueue.sync {}
        for fd in fds { close(fd) }
        for b in buffers { free(b) }
    }

    public func resetStats() {
        stats = Stats()
        prefillStats = Stats()
    }

    public func markPrefillDone() { prefillStats = stats }

    public func clearCache() {
        cache.removeAll()
        cacheBytes = 0
    }

    func countCalls(_ n: Int, kept: Int = 0, cached: Int = 0) {
        stats.calls += n
        stats.kept += kept
        stats.cached += cached
    }

    func countCall(kept: Bool = false, cached: Bool = false) {
        stats.calls += 1
        if kept { stats.kept += 1 }
        if cached { stats.cached += 1 }
    }

    func countMoE() { stats.moeCalls += 1 }

    func recordL18(tokens: Int, bytes: Int, seconds: Double) {
        stats.l18Calls += tokens
        stats.l18BytesRead += bytes
        stats.l18Seconds += seconds
    }

    func recordRouterSwitch(to mode: InklingRouterMode) {
        activeRouterMode = mode
        stats.routerSwitches += 1
    }

    /// Detects `.effort0` when `promptIds` contains the `effort = 0` system header before the first user turn.
    public static func detectRouterMode(
        promptIds: [Int],
        dualRouters: InklingSplitManifest.DualRouters?,
        override: InklingRouterMode = .auto
    ) -> InklingRouterMode {
        guard let dr = dualRouters else { return .highEffort }
        if override == .highEffort || override == .effort0 { return override }
        let marker = dr.effort0_marker_ids.isEmpty ? defaultEffort0MarkerIds : dr.effort0_marker_ids
        let scanEnd = promptIds.firstIndex(of: tokMsgUser) ?? promptIds.count
        guard !marker.isEmpty, scanEnd >= marker.count else { return .highEffort }
        let first = marker[0]
        let lastStart = scanEnd - marker.count
        for i in 0 ... lastStart {
            if promptIds[i] == first {
                var matched = true
                for j in 1 ..< marker.count {
                    if promptIds[i + j] != marker[j] {
                        matched = false
                        break
                    }
                }
                if matched { return .effort0 }
            }
        }
        return .highEffort
    }

    public func detectRouterMode(promptIds: [Int]) -> InklingRouterMode {
        Self.detectRouterMode(promptIds: promptIds, dualRouters: manifest.dual_routers, override: routerModeOverride)
    }

    public func bypassL18(for mode: InklingRouterMode) -> Bool {
        guard let dr = manifest.dual_routers, mode == .effort0 else { return false }
        return dr.bypass_l18_on_effort0 ?? true
    }

    func lookupCached(layer: Int, eid: Int) -> Entry? {
        tick += 1
        let key = Key(layer: layer, eid: eid)
        guard let hit = cache[key] else { return nil }
        hit.tick = tick
        return hit
    }

    private func buildEntry(layer: Int, eid: Int, from buf: UnsafeMutableRawPointer, len: Int) -> Entry {
        let info = manifest.layers[layer].experts[eid]
        func side(_ s: InklingSplitManifest.Side, at base: Int) -> Side {
            let cB = s.codes!, sB = s.scales!
            let codes = MLXArray(UnsafeRawBufferPointer(start: buf + base, count: cB), [cB / 4], type: UInt32.self)
            if s.fid == InklingSplitMoE.nvfp4Fid {
                let scales = MLXArray(UnsafeRawBufferPointer(start: buf + base + cB, count: sB), [sB], type: UInt8.self)
                return Side(fid: s.fid, codes: codes, scales: scales, outer: MLXArray([s.outer!]))
            }
            let scales = MLXArray(UnsafeRawBufferPointer(start: buf + base + cB, count: sB), [sB / 2], type: Float16.self)
            return Side(fid: s.fid, codes: codes, scales: scales, outer: nil)
        }
        let gu = side(info.gu, at: 0)
        let dn = side(info.dn, at: info.gu.codes! + info.gu.scales!)
        return Entry(gu: gu, dn: dn, bytes: len)
    }

    private func insertCache(_ entry: Entry, layer: Int, eid: Int, pinned: Set<Int>) {
        let len = entry.bytes
        guard len <= cacheLimit else { return }
        tick += 1
        entry.tick = tick
        while cacheBytes + len > cacheLimit {
            var oldestKey: Key?
            var oldestTick: UInt64 = .max
            for (k, v) in cache {
                if k.layer == layer && pinned.contains(k.eid) { continue }
                if v.tick < oldestTick {
                    oldestTick = v.tick
                    oldestKey = k
                }
            }
            guard let evictKey = oldestKey, let removed = cache.removeValue(forKey: evictKey) else { break }
            cacheBytes -= removed.bytes
        }
        if cacheBytes + len <= cacheLimit {
            cache[Key(layer: layer, eid: eid)] = entry
            cacheBytes += len
            cachePeakBytes = max(cachePeakBytes, cacheBytes)
        }
    }

    /// Starts an asynchronous page-aligned `pread` into double-buffer `slot` (0 or 1) so NVMe runs concurrently with GPU.
    func startPrefetch(layer: Int, eid: Int, slot: Int) -> PrefetchJob {
        let info = manifest.layers[layer].experts[eid]
        let off = info.off!, len = info.len!
        let want = min(bufferBytes, (len + manifest.page - 1) / manifest.page * manifest.page)
        let fd = fds[layer]
        let bufAddr = UInt(bitPattern: buffers[slot])
        let job = PrefetchJob(layer: layer, eid: eid, slot: slot, len: len)
        job.group.enter()
        ioQueue.async {
            let buf = UnsafeMutableRawPointer(bitPattern: bufAddr)!
            let started = CFAbsoluteTimeGetCurrent()
            var got = 0
            while got < len {
                let r = pread(fd, buf + got, want - got, off_t(off + got))
                precondition(r > 0, "short read of layer \(layer) expert \(eid)")
                got += r
            }
            job.readSeconds = CFAbsoluteTimeGetCurrent() - started
            job.group.leave()
        }
        return job
    }

    /// Waits for `job`, wraps the read buffer into MLXArrays (copying out so `job.slot` is immediately reusable), and
    /// optionally admits the entry into the LRU cache.
    func finishPrefetch(_ job: PrefetchJob, admitToCache: Bool, pinned: Set<Int>) -> Entry {
        job.group.wait()
        stats.readSeconds += job.readSeconds
        stats.reads += 1
        stats.bytesRead += job.len
        let entry = buildEntry(layer: job.layer, eid: job.eid, from: buffers[job.slot], len: job.len)
        if admitToCache || cacheBytes + job.len <= cacheLimit {
            insertCache(entry, layer: job.layer, eid: job.eid, pinned: pinned)
        }
        return entry
    }

    /// Synchronous convenience fetch (kept for compatibility).
    func fetch(layer: Int, eid: Int, pinned: Set<Int>) -> (Entry, cached: Bool) {
        if let hit = lookupCached(layer: layer, eid: eid) {
            return (hit, true)
        }
        let job = startPrefetch(layer: layer, eid: eid, slot: 0)
        return (finishPrefetch(job, admitToCache: true, pinned: pinned), false)
    }
}

final class InklingInt8Embed: InklingEmbedding {
    private let mapped: Data
    private let rows: Int
    private let dim: Int
    private let scalesOffset: Int
    private let embedNormW: MLXArray
    private let eps: Float

    init(directory: URL, info: InklingSplitManifest.Embed, embedNormW: MLXArray, eps: Float) throws {
        mapped = try Data(contentsOf: directory.appending(path: info.file), options: .alwaysMapped)
        rows = info.rows
        dim = info.dim
        scalesOffset = info.scales_offset
        precondition(mapped.count == rows * (dim + 2))
        self.embedNormW = embedNormW.asType(.float32)
        self.eps = eps
        eval(self.embedNormW)
    }

    /// A row is its int8 values times its float16 scale: the original table's row, with no rotation to undo.
    func callAsFunction(_ inputIds: [Int]) -> MLXArray {
        let T = inputIds.count, n = dim
        var z = [Float](repeating: 0, count: T * n)
        mapped.withUnsafeBytes { raw in
            for (t, tok) in inputIds.enumerated() {
                precondition(tok >= 0 && tok < rows)
                let bits = UInt16(littleEndian: raw.loadUnaligned(fromByteOffset: scalesOffset + tok * 2, as: UInt16.self))
                let scale = Float(Float16(bitPattern: bits))
                let row = raw.baseAddress!.advanced(by: tok * n).assumingMemoryBound(to: Int8.self)
                for j in 0 ..< n { z[t * n + j] = Float(row[j]) * scale }
            }
        }
        return InklingOps.rmsNorm(MLXArray(z, [1, T, n]), weight: embedNormW, eps: eps)
    }
}

final class InklingSplitMoE: InklingMoELayer {
    static let nvfp4Fid = 7

    private struct Format {
        let k: Int
        let g: Int
        let K: Int
        let hashMult: UInt32
        let lut: MLXArray
    }

    private let layer: Int
    private let cfg: Inkling2Config
    private let store: InklingSplitStore
    private let experts: [InklingSplitManifest.Expert]
    private var routerW: MLXArray
    private var routerBias: MLXArray
    private let guSignsIn: MLXArray
    private let dnSignsIn: MLXArray
    private let formats: [Int: Format]
    private let e2m1: MLXArray?
    private let e4m3: MLXArray?
    private let guSlabs: [InklingSplitStore.Side]
    private let dnSlabs: [InklingSplitStore.Side]
    private let guSlabByFid: [Int: InklingSplitStore.Side]
    private let dnSlabByFid: [Int: InklingSplitStore.Side]

    init(layer: Int, arrays: [String: MLXArray], luts: [String: MLXArray], routerW: MLXArray, routerBias: MLXArray,
         cfg: Inkling2Config, store: InklingSplitStore) {
        self.layer = layer
        self.cfg = cfg
        self.store = store
        experts = store.manifest.layers[layer].experts
        self.routerW = routerW.asType(.float32)
        var bias = routerBias.asType(.float32)
        if store.routerBiasDelta != 0 {
            bias = bias + MLXArray(experts.map { $0.kept ? store.routerBiasDelta : 0 })
        }
        self.routerBias = bias
        guSignsIn = arrays["gu_signs_in"]!.asType(.float32)
        dnSignsIn = arrays["dn_signs_in"]!.asType(.float32)

        var fmts: [Int: Format] = [:]
        var gu: [InklingSplitStore.Side] = []
        var dn: [InklingSplitStore.Side] = []
        for (fid, name, k, g, K, hmult) in InklingPackedMoE.idToFmt {
            if let lut = luts[name] { fmts[Int(fid)] = Format(k: k, g: g, K: K, hashMult: hmult, lut: lut) }
            if let c = arrays["gu_\(name)_codes"], let s = arrays["gu_\(name)_scales"] {
                gu.append(.init(fid: Int(fid), codes: c, scales: s, outer: nil))
            }
            if let c = arrays["dn_\(name)_codes"], let s = arrays["dn_\(name)_scales"] {
                dn.append(.init(fid: Int(fid), codes: c, scales: s, outer: nil))
            }
        }
        if let c = arrays["gu_nvfp4_codes"], let s = arrays["gu_nvfp4_scales"], let o = arrays["gu_nvfp4_outer"] {
            gu.append(.init(fid: Self.nvfp4Fid, codes: c, scales: s, outer: o.asType(.float32)))
        }
        if let c = arrays["dn_nvfp4_codes"], let s = arrays["dn_nvfp4_scales"], let o = arrays["dn_nvfp4_outer"] {
            dn.append(.init(fid: Self.nvfp4Fid, codes: c, scales: s, outer: o.asType(.float32)))
        }
        formats = fmts
        guSlabs = gu
        dnSlabs = dn
        guSlabByFid = Dictionary(uniqueKeysWithValues: gu.map { ($0.fid, $0) })
        dnSlabByFid = Dictionary(uniqueKeysWithValues: dn.map { ($0.fid, $0) })
        e2m1 = luts["nvfp4_e2m1"]?.asType(.float32)
        e4m3 = luts["nvfp4_e4m3"]?.asType(.float32)
        for e in experts {
            for s in [e.gu, e.dn] {
                precondition(s.fid == Self.nvfp4Fid ? (e2m1 != nil && e4m3 != nil) : formats[s.fid] != nil, "layer \(layer): no table for format \(s.fid)")
            }
        }
    }

    var allArrays: [MLXArray] {
        var out = [routerW, routerBias, guSignsIn, dnSignsIn]
        for s in guSlabs + dnSlabs { out += [s.codes, s.scales] + [s.outer].compactMap { $0 } }
        out += formats.values.map(\.lut) + [e2m1, e4m3].compactMap { $0 }
        return out
    }

    func setRouter(weight: MLXArray, bias: MLXArray, applyBiasDelta: Bool) -> [MLXArray] {
        routerW = weight.asType(.float32)
        var b = bias.asType(.float32)
        if applyBiasDelta && store.routerBiasDelta != 0 {
            b = b + MLXArray(experts.map { $0.kept ? store.routerBiasDelta : 0 })
        }
        routerBias = b
        return [routerW, routerBias]
    }

    /// One side (gate-up or down) of the chosen experts: the resident slabs for the kept ones and a one-expert slab for
    /// each one read from disk, every other slot masked out, summed.
    private func side(
        _ slabs: [InklingSplitStore.Side], pick: (InklingSplitManifest.Expert) -> InklingSplitManifest.Side,
        cold: [(eid: Int, side: InklingSplitStore.Side)], eids: [Int32],
        xRaw: MLXArray, xRot: MLXArray, m: Int, n: Int, xDiv: Int
    ) -> MLXArray {
        var total: MLXArray?
        func run(_ s: InklingSplitStore.Side, _ ids: [UInt32]) {
            let y: MLXArray
            if s.fid == Self.nvfp4Fid {
                y = InklingKernels.nvfp4Matvec(
                    x: xRaw, codesU32: s.codes, scalesU8: s.scales, outerF32: s.outer!, e2m1F32: e2m1!, e4m3F32: e4m3!,
                    expertIds: MLXArray(ids), m: m, n: n, xDiv: xDiv
                )
            } else {
                let f = formats[s.fid]!
                y = InklingKernels.trellisMatvec(
                    xRot: xRot, codes: s.codes, scalesF16: s.scales, lutF16: f.lut, expertIds: MLXArray(ids),
                    m: m, n: n, k: f.k, g: f.g, lutEntries: f.K, hashMult: f.hashMult, xDiv: xDiv
                )
            }
            total = total.map { $0 + y } ?? y
        }
        for s in slabs {
            var ids = [UInt32](repeating: .max, count: eids.count)
            var any = false
            for (i, e) in eids.enumerated() {
                let info = experts[Int(e)]
                let p = pick(info)
                if info.kept && p.fid == s.fid {
                    ids[i] = UInt32(p.loc!)
                    any = true
                }
            }
            if any { run(s, ids) }
        }
        for (eid, s) in cold {
            run(s, eids.map { Int($0) == eid ? UInt32(0) : UInt32.max })
        }
        return total!
    }

    private func keptSide(_ slabMap: [Int: InklingSplitStore.Side], _ p: InklingSplitManifest.Side) -> InklingSplitStore.Side {
        let s = slabMap[p.fid]!
        let loc = p.loc!
        return .init(
            fid: p.fid,
            codes: s.codes[loc],
            scales: s.scales[loc],
            outer: s.outer.map { $0[loc ..< (loc + 1)] }
        )
    }

    /// Runs one expert on its `m` assigned tokens using `tBlk = 8` dense trellis matmul (or compact NVFP4 matvec),
    /// returning `[m, H]` weighted by each token's router weight.
    private func runSingleExpert(
        gu: InklingSplitStore.Side, dn: InklingSplitStore.Side,
        xRawM: MLXArray, xRotM: MLXArray, weights: [Float]
    ) -> MLXArray {
        let mCount = weights.count
        let yGu: MLXArray
        if gu.fid == Self.nvfp4Fid {
            yGu = InklingKernels.nvfp4Matvec(
                x: xRawM, codesU32: gu.codes, scalesU8: gu.scales, outerF32: gu.outer!,
                e2m1F32: e2m1!, e4m3F32: e4m3!,
                expertIds: MLXArray([UInt32](repeating: 0, count: mCount)),
                m: 2 * cfg.intermediateSize, n: cfg.hiddenSize, xDiv: 1
            )
        } else {
            let f = formats[gu.fid]!
            yGu = InklingKernels.trellisDenseMatmul(
                xRot: xRotM, codes: gu.codes, scalesF16: gu.scales, lutF16: f.lut,
                m: 2 * cfg.intermediateSize, n: cfg.hiddenSize,
                k: f.k, g: f.g, lutEntries: f.K, hashMult: f.hashMult
            )
        }
        let act = InklingOps.softcappedSwiglu(yGu, gateCap: cfg.mlpGateSoftcap, upCap: cfg.mlpUpSoftcap)
        let actRot = InklingKernels.rhtApplyIn(act, signsF32: dnSignsIn)
        let yDn: MLXArray
        if dn.fid == Self.nvfp4Fid {
            yDn = InklingKernels.nvfp4Matvec(
                x: act, codesU32: dn.codes, scalesU8: dn.scales, outerF32: dn.outer!,
                e2m1F32: e2m1!, e4m3F32: e4m3!,
                expertIds: MLXArray([UInt32](repeating: 0, count: mCount)),
                m: cfg.hiddenSize, n: cfg.intermediateSize, xDiv: 1
            )
        } else {
            let f = formats[dn.fid]!
            yDn = InklingKernels.trellisDenseMatmul(
                xRot: actRot, codes: dn.codes, scalesF16: dn.scales, lutF16: f.lut,
                m: cfg.hiddenSize, n: cfg.intermediateSize,
                k: f.k, g: f.g, lutEntries: f.K, hashMult: f.hashMult
            )
        }
        if mCount == 1 {
            return yDn * weights[0]
        }
        return yDn * MLXArray(weights, [mCount, 1])
    }

    /// Prefill (`N > 1`): groups all `N * kTop` slots by expert so every cold expert is read from disk at most once per
    /// layer visit, runs multi-token `trellisDenseMatmul` (`tBlk = 8`), and overlaps NVMe `pread` with Metal compute.
    private func callPrefill(_ flat: MLXArray, eids: [Int32], wNormHost: [Float], B: Int, T: Int, H: Int) -> MLXArray {
        let N = B * T
        let kTop = cfg.numExpertsPerTok
        let xRot = InklingKernels.rhtApplyIn(flat, signsF32: guSignsIn)
        eval(flat, xRot)

        var groups: [Int: (toks: [Int32], weights: [Float])] = [:]
        groups.reserveCapacity(min(128, eids.count))
        for i in 0 ..< eids.count {
            let e = Int(eids[i])
            let t = Int32(i / kTop)
            let w = wNormHost[i]
            if groups[e] != nil {
                groups[e]!.toks.append(t)
                groups[e]!.weights.append(w)
            } else {
                groups[e] = ([t], [w])
            }
        }

        var keptEids: [Int] = []
        var cachedCold: [(eid: Int, entry: InklingSplitStore.Entry)] = []
        var uncachedEids: [Int] = []
        var pinnedCached = Set<Int>()

        for (e, grp) in groups {
            let m = grp.toks.count
            if experts[e].kept {
                store.countCalls(m, kept: m)
                keptEids.append(e)
            } else if let hit = store.lookupCached(layer: layer, eid: e) {
                store.countCalls(m, cached: m)
                cachedCold.append((e, hit))
                pinnedCached.insert(e)
            } else {
                // One disk read serves all `m` tokens in this chunk (extra m-1 uses are served without another read).
                store.countCalls(m, cached: m - 1)
                uncachedEids.append(e)
            }
        }
        uncachedEids.sort { (experts[$0].off ?? 0) < (experts[$1].off ?? 0) }

        // Start reading the first cold expert on the I/O thread while GPU computes all kept + cached experts.
        var nextJob = uncachedEids.first.map { store.startPrefetch(layer: layer, eid: $0, slot: 0) }

        var accOut = MLXArray.zeros([N, H], dtype: .float32)
        var dispatched = 0

        for e in keptEids {
            let grp = groups[e]!
            let info = experts[e]
            autoreleasepool {
                let idx = MLXArray(grp.toks)
                let contrib = runSingleExpert(
                    gu: keptSide(guSlabByFid, info.gu),
                    dn: keptSide(dnSlabByFid, info.dn),
                    xRawM: flat[idx], xRotM: xRot[idx], weights: grp.weights
                )
                accOut = accOut.at[idx].add(contrib)
            }
            dispatched += 1
            if dispatched % 8 == 0 {
                eval(accOut)
            }
        }

        for (e, entry) in cachedCold {
            let grp = groups[e]!
            autoreleasepool {
                let idx = MLXArray(grp.toks)
                let contrib = runSingleExpert(
                    gu: entry.gu, dn: entry.dn,
                    xRawM: flat[idx], xRotM: xRot[idx], weights: grp.weights
                )
                accOut = accOut.at[idx].add(contrib)
            }
            dispatched += 1
            if dispatched % 8 == 0 {
                eval(accOut)
            }
        }
        if !uncachedEids.isEmpty && dispatched % 8 != 0 {
            asyncEval(accOut)
        }

        let isLoopLayer = layer >= cfg.loopStart && layer < cfg.loopEnd
        for i in 0 ..< uncachedEids.count {
            let job = nextJob!
            let e = uncachedEids[i]
            let grp = groups[e]!
            let hasLast = grp.toks.last == Int32(N - 1)
            let admit = (isLoopLayer && grp.toks.count >= 3) || hasLast
            let entry = store.finishPrefetch(job, admitToCache: admit, pinned: pinnedCached)
            if i + 1 < uncachedEids.count {
                nextJob = store.startPrefetch(layer: layer, eid: uncachedEids[i + 1], slot: (i + 1) & 1)
            } else {
                nextJob = nil
            }
            autoreleasepool {
                let idx = MLXArray(grp.toks)
                let contrib = runSingleExpert(
                    gu: entry.gu, dn: entry.dn,
                    xRawM: flat[idx], xRotM: xRot[idx], weights: grp.weights
                )
                accOut = accOut.at[idx].add(contrib)
            }
            dispatched += 1
            if dispatched % 8 == 0 {
                eval(accOut)
            } else if (dispatched & 3) == 0 {
                asyncEval(accOut)
            }
        }

        eval(accOut)
        return accOut.reshaped(B, T, H)
    }

    func callAsFunction(_ hiddenStates: MLXArray) -> MLXArray {
        let B = hiddenStates.dim(0), T = hiddenStates.dim(1), H = hiddenStates.dim(2)
        let N = B * T
        let kTop = cfg.numExpertsPerTok
        let flat = hiddenStates.reshaped(N, H).asType(.float32)

        let scores = sigmoid(matmul(flat, routerW.T))
        let biased = scores + routerBias.reshaped(1, -1)
        let idxTop = argPartition(-biased, kth: kTop - 1, axis: -1)[0..., ..<kTop]
        let wRaw = takeAlong(scores, idxTop, axis: -1)
        let wNorm = (wRaw / (sum(wRaw, axis: -1, keepDims: true) + 1e-20)) * cfg.routeScale

        // The chosen experts have to be known here, to read the ones that are not in memory.
        let eidsArr = idxTop.reshaped(-1).asType(.int32)
        let wNormFlat = wNorm.reshaped(-1).asType(.float32)
        eval(eidsArr, wNormFlat)
        let eids = eidsArr.asArray(Int32.self)
        let wNormHost = wNormFlat.asArray(Float.self)
        store.countMoE()

        if N > 1 {
            return callPrefill(flat, eids: eids, wNormHost: wNormHost, B: B, T: T, H: H)
        }

        // Decode (`N == 1`): overlap NVMe pread of uncached cold experts with GPU execution of kept + cached experts.
        let needed = Set(eids.map(Int.init))
        var keptOrCachedEids: [Int32] = []
        var keptOrCachedWeights: [Float] = []
        var cachedCold: [(eid: Int, entry: InklingSplitStore.Entry)] = []
        var uncached: [(eid: Int, weight: Float)] = []

        for i in 0 ..< eids.count {
            let e = Int(eids[i])
            if experts[e].kept {
                store.countCall(kept: true)
                keptOrCachedEids.append(eids[i])
                keptOrCachedWeights.append(wNormHost[i])
            } else if let hit = store.lookupCached(layer: layer, eid: e) {
                store.countCall(cached: true)
                keptOrCachedEids.append(eids[i])
                keptOrCachedWeights.append(wNormHost[i])
                cachedCold.append((e, hit))
            } else {
                store.countCall(cached: false)
                uncached.append((e, wNormHost[i]))
            }
        }
        uncached.sort { (experts[$0.eid].off ?? 0) < (experts[$1.eid].off ?? 0) }

        var nextJob = uncached.first.map { store.startPrefetch(layer: layer, eid: $0.eid, slot: 0) }
        let xRot = InklingKernels.rhtApplyIn(flat, signsF32: guSignsIn)

        var acc: MLXArray? = nil
        if !keptOrCachedEids.isEmpty {
            let mKC = keptOrCachedEids.count
            let yGu = side(
                guSlabs, pick: { $0.gu }, cold: cachedCold.map { ($0.eid, $0.entry.gu) }, eids: keptOrCachedEids,
                xRaw: flat, xRot: xRot, m: 2 * cfg.intermediateSize, n: cfg.hiddenSize, xDiv: mKC
            )
            let act = InklingOps.softcappedSwiglu(yGu, gateCap: cfg.mlpGateSoftcap, upCap: cfg.mlpUpSoftcap)
            let actRot = InklingKernels.rhtApplyIn(act, signsF32: dnSignsIn)
            let yDn = side(
                dnSlabs, pick: { $0.dn }, cold: cachedCold.map { ($0.eid, $0.entry.dn) }, eids: keptOrCachedEids,
                xRaw: act, xRot: actRot, m: cfg.hiddenSize, n: cfg.intermediateSize, xDiv: 1
            )
            acc = sum(yDn * MLXArray(keptOrCachedWeights, [mKC, 1]), axis: 0, keepDims: true)
            if !uncached.isEmpty {
                asyncEval(acc!, xRot)
            }
        }

        for i in 0 ..< uncached.count {
            let job = nextJob!
            let entry = store.finishPrefetch(job, admitToCache: true, pinned: needed)
            if i + 1 < uncached.count {
                nextJob = store.startPrefetch(layer: layer, eid: uncached[i + 1].eid, slot: (i + 1) & 1)
            } else {
                nextJob = nil
            }
            let contrib = runSingleExpert(
                gu: entry.gu, dn: entry.dn, xRawM: flat, xRotM: xRot, weights: [uncached[i].weight]
            )
            acc = acc.map { $0 + contrib } ?? contrib
            if i + 1 < uncached.count {
                asyncEval(acc!)
            }
        }

        return acc!.reshaped(B, T, H)
    }
}

// MARK: - Stage-2 L18 Flash Memory (1M-slot QuantSilentPKM + 2,440-leaf EmpiricalBayesKLTree)

final class InklingL18State {
    var seenModel = false
    var inThinking = false
    var promptHSum: [Double]
    var promptHCount = 0
    var cachedPromptE: MLXArray?

    init(hiddenSize: Int) {
        promptHSum = [Double](repeating: 0, count: hiddenSize)
    }
}

public final class InklingL18FlashMemory {
    private static let tokMsgUser = 200_000
    private static let tokMsgModel = 200_001
    private static let tokContentText = 200_004
    private static let tokContentThink = 200_008
    private static let tokEndMsg = 200_010
    private static let nibLUT: [Float] = [-8, -7, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7]

    private struct TreeHost {
        let spec: InklingSplitManifest.L18TreeSpec
        let isInternal: [UInt8]
        let leftChild: [Int32]
        let rightChild: [Int32]
        let nodeToLeaf: [Int32]
        let nodeW: [Float]      // [numNodes * routeDim]
        let nodeB: [Float]      // [numNodes]
        let ebShrink: [Float]   // [numLeaves]
    }

    public let layerIdx: Int
    let hiddenSize: Int
    private let specialSet: Set<Int>
    private let mapped: Data

    // PKM config & RAM weights
    private let pkmSpec: InklingSplitManifest.L18PKM
    private let k1N: MLXArray
    private let k2N: MLXArray
    private let wQ: MLXArray
    private let wV: MLXArray
    private let wGamma: MLXArray
    private let wQPrompt: MLXArray
    private let wVPrompt: MLXArray
    private let wGammaPrompt: MLXArray
    private let wGatePrompt: MLXArray
    private let wGateTok: MLXArray
    private let outScale: Float
    private let filmScale: Float
    private let thinkScale: Float
    private let promptGateBias: Float
    private let promptOutScale: Float
    private let promptFilmScale: Float
    private let tokGateBias: Float

    // EB-KLTree config & RAM weights
    private let treeSpec: InklingSplitManifest.L18Tree
    private let routeProj: MLXArray
    private let treeWGateW: MLXArray
    private let treeWGateB: Float
    private let treeScales: [Float]
    private let trees: [TreeHost]

    init(directory: URL, info: InklingSplitManifest.L18, hiddenSize: Int) throws {
        self.layerIdx = info.layer_idx
        self.hiddenSize = hiddenSize
        self.specialSet = Set(info.special_ids)
        self.pkmSpec = info.pkm
        self.treeSpec = info.tree

        mapped = try Data(contentsOf: directory.appending(path: info.flash_file), options: .alwaysMapped)
        let ram = try loadArrays(url: directory.appending(path: info.ram_file))

        func scalar(_ k: String) -> Float {
            let a = ram[k]!.asType(.float32).reshaped(-1)
            eval(a)
            return a.asArray(Float.self)[0]
        }

        let k1 = ram["pkm.k1"]!.asType(.float32)
        let k2 = ram["pkm.k2"]!.asType(.float32)
        k1N = InklingOps.unweightedRmsNorm(k1, eps: 1e-6)
        k2N = InklingOps.unweightedRmsNorm(k2, eps: 1e-6)
        wQ = ram["pkm.w_q"]!
        wV = ram["pkm.w_v"]!
        wGamma = ram["pkm.w_gamma"]!
        wQPrompt = ram["pkm.w_q_prompt"]!
        wVPrompt = ram["pkm.w_v_prompt"]!
        wGammaPrompt = ram["pkm.w_gamma_prompt"]!
        wGatePrompt = ram["pkm.w_gate_prompt"]!
        wGateTok = ram["pkm.w_gate_tok"]!

        outScale = scalar("pkm.out_scale")
        filmScale = scalar("pkm.film_scale")
        thinkScale = min(2.0, max(0.0, scalar("pkm.think_scale")))
        promptGateBias = scalar("pkm.prompt_gate_bias")
        promptOutScale = scalar("pkm.prompt_out_scale")
        promptFilmScale = scalar("pkm.prompt_film_scale")
        tokGateBias = scalar("pkm.tok_gate_bias")

        routeProj = ram["tree.route_proj"]!
        treeWGateW = ram["tree.w_gate_w"]!
        treeWGateB = scalar("tree.w_gate_b")
        let tsArr = ram["tree.tree_scales"]!.asType(.float32)
        eval(tsArr)
        treeScales = tsArr.asArray(Float.self)

        var builtTrees: [TreeHost] = []
        for (ti, spec) in info.tree.trees.enumerated() {
            let isInt = ram["tree.\(ti).is_internal"]!.asType(.uint8)
            let lc = ram["tree.\(ti).left_child"]!.asType(.int32)
            let rc = ram["tree.\(ti).right_child"]!.asType(.int32)
            let ntl = ram["tree.\(ti).node_to_leaf"]!.asType(.int32)
            let nw = ram["tree.\(ti).node_w"]!.asType(.float32)
            let nb = ram["tree.\(ti).node_b"]!.asType(.float32)
            let eb = ram["tree.\(ti).eb_shrink"]!.asType(.float32)
            eval(isInt, lc, rc, ntl, nw, nb, eb)
            builtTrees.append(TreeHost(
                spec: spec,
                isInternal: isInt.asArray(UInt8.self),
                leftChild: lc.asArray(Int32.self),
                rightChild: rc.asArray(Int32.self),
                nodeToLeaf: ntl.asArray(Int32.self),
                nodeW: nw.asArray(Float.self),
                nodeB: nb.asArray(Float.self),
                ebShrink: eb.asArray(Float.self)
            ))
        }
        trees = builtTrees

        eval(k1N, k2N, wQ, wV, wGamma, wQPrompt, wVPrompt, wGammaPrompt, wGatePrompt, wGateTok, routeProj, treeWGateW)
    }

    /// Exact top-k descending (stable on ties by smaller index) from a slice `ptr[0..<count]`.
    private static func topK(_ ptr: UnsafePointer<Float>, count: Int, k: Int) -> ([Float], [Int]) {
        var bestV = [Float](repeating: -.infinity, count: k)
        var bestI = [Int](repeating: 0, count: k)
        for i in 0 ..< count {
            let v = ptr[i]
            if v > bestV[k - 1] {
                var pos = k - 1
                while pos > 0 && v > bestV[pos - 1] {
                    bestV[pos] = bestV[pos - 1]
                    bestI[pos] = bestI[pos - 1]
                    pos -= 1
                }
                bestV[pos] = v
                bestI[pos] = i
            }
        }
        return (bestV, bestI)
    }

    private func pkmLookup(_ hIn: MLXArray, qWeight: MLXArray) -> (MLXArray, Int) {
        let T = hIn.dim(0)
        let nH = pkmSpec.n_heads
        let subK = pkmSpec.sub_k
        let keyDim = pkmSpec.key_dim
        let kSub = pkmSpec.top_k
        let embDim = pkmSpec.emb_dim
        let halfD = embDim / 2

        let qRaw = matmul(InklingOps.unweightedRmsNorm(hIn, eps: 1e-6), qWeight.asType(.float32).T)
            .reshaped(T, nH, 2, keyDim)
        let q1 = InklingOps.unweightedRmsNorm(qRaw[0..., 0..., 0, 0...], eps: 1e-6)
        let q2 = InklingOps.unweightedRmsNorm(qRaw[0..., 0..., 1, 0...], eps: 1e-6)
        let invS = Float(1.0 / Double(keyDim).squareRoot())
        let s1 = matmul(q1.transposed(1, 0, 2), k1N.transposed(0, 2, 1)).transposed(1, 0, 2) * invS
        let s2 = matmul(q2.transposed(1, 0, 2), k2N.transposed(0, 2, 1)).transposed(1, 0, 2) * invS
        eval(s1, s2)
        let s1Arr = s1.asArray(Float.self)
        let s2Arr = s2.asArray(Float.self)

        var eOut = [Float](repeating: 0, count: T * embDim)
        let invNH = Float(1.0) / Float(nH)
        let tblOff = pkmSpec.offset
        let scaleBase = tblOff + pkmSpec.packed_bytes

        var combS = [Float](repeating: 0, count: kSub * kSub)
        var combI = [Int](repeating: 0, count: kSub * kSub)

        mapped.withUnsafeBytes { raw in
            let base = raw.baseAddress!.assumingMemoryBound(to: UInt8.self)
            s1Arr.withUnsafeBufferPointer { s1Buf in
                s2Arr.withUnsafeBufferPointer { s2Buf in
                    for t in 0 ..< T {
                        let outOff = t * embDim
                        for h in 0 ..< nH {
                            let rowOff = (t * nH + h) * subK
                            let (v1, i1) = Self.topK(s1Buf.baseAddress! + rowOff, count: subK, k: kSub)
                            let (v2, i2) = Self.topK(s2Buf.baseAddress! + rowOff, count: subK, k: kSub)
                            var p = 0
                            for a in 0 ..< kSub {
                                let va = v1[a], ia = i1[a] * subK
                                for b in 0 ..< kSub {
                                    combS[p] = va + v2[b]
                                    combI[p] = ia + i2[b]
                                    p += 1
                                }
                            }
                            let (topS, sel) = combS.withUnsafeBufferPointer { Self.topK($0.baseAddress!, count: kSub * kSub, k: kSub) }
                            var maxL: Float = -.infinity
                            for j in 0 ..< kSub {
                                let l = topS[j] * 4.0
                                if l > maxL { maxL = l }
                            }
                            var ex = [Float](repeating: 0, count: kSub)
                            var sumE: Float = 0
                            for j in 0 ..< kSub {
                                let ev = expf(topS[j] * 4.0 - maxL)
                                ex[j] = ev
                                sumE += ev
                            }
                            let invSum = invNH / sumE
                            for j in 0 ..< kSub {
                                let idx = combI[sel[j]]
                                let bits = UInt16(littleEndian: raw.loadUnaligned(fromByteOffset: scaleBase + idx * 2, as: UInt16.self))
                                let sc = Float(Float16(bitPattern: bits))
                                if sc == 0 { continue }
                                let w = ex[j] * invSum * sc
                                let rowPtr = base + tblOff + idx * halfD
                                for c in 0 ..< halfD {
                                    let byte = Int(rowPtr[c])
                                    eOut[outOff + c * 2] += Self.nibLUT[byte & 0x0F] * w
                                    eOut[outOff + c * 2 + 1] += Self.nibLUT[byte >> 4] * w
                                }
                            }
                        }
                    }
                }
            }
        }
        let bytesRead = T * nH * kSub * (halfD + 2)
        return (MLXArray(eOut, [T, embDim]), bytesRead)
    }

    private func routeTree(_ tree: TreeHost, zRow: UnsafePointer<Float>, routeDim: Int) -> Int {
        var idx = 0
        for _ in 0 ..< tree.spec.max_depth {
            if tree.isInternal[idx] == 0 { break }
            let wBase = idx * routeDim
            var dot: Float = 0
            tree.nodeW.withUnsafeBufferPointer { wBuf in
                let wp = wBuf.baseAddress! + wBase
                for d in 0 ..< routeDim {
                    dot += zRow[d] * wp[d]
                }
            }
            idx = Int(dot > tree.nodeB[idx] ? tree.rightChild[idx] : tree.leftChild[idx])
        }
        return Int(tree.nodeToLeaf[idx])
    }

    func callAsFunction(_ h: MLXArray, inputIds: [Int], state: InklingL18State, store: InklingSplitStore) -> MLXArray {
        let tStart = CFAbsoluteTimeGetCurrent()
        let T = h.dim(1), H = h.dim(2)
        let hf = h[0].asType(.float32) // [T, H]

        var tokMaskArr = [Float](repeating: 0, count: T)
        var genMaskArr = [Float](repeating: 0, count: T)
        var thinkMaskArr = [Float](repeating: 0, count: T)
        var bytesRead = 0

        // Pull hf to CPU only if we still need to accumulate prompt tokens (prefill before <|message_model|>).
        var hfHost: [Float]?
        if !state.seenModel || inputIds.contains(Self.tokMsgUser) {
            eval(hf)
            hfHost = hf.asArray(Float.self)
        }

        for j in 0 ..< T {
            let tid = inputIds[j]
            let isSpec = specialSet.contains(tid)
            tokMaskArr[j] = isSpec ? 0.0 : 1.0
            if !state.seenModel {
                if tid == Self.tokMsgModel {
                    state.seenModel = true
                    if state.promptHCount > 0 {
                        let invC = 1.0 / Double(state.promptHCount)
                        let hP = state.promptHSum.map { Float($0 * invC) }
                        let (eP, nb) = pkmLookup(MLXArray(hP, [1, H]), qWeight: wQPrompt)
                        eval(eP)
                        state.cachedPromptE = eP
                        bytesRead += nb
                    } else {
                        state.cachedPromptE = MLXArray.zeros([1, pkmSpec.emb_dim], dtype: .float32)
                    }
                    genMaskArr[j] = 1.0
                } else if !isSpec, let host = hfHost {
                    let off = j * H
                    for d in 0 ..< H { state.promptHSum[d] += Double(host[off + d]) }
                    state.promptHCount += 1
                }
            } else {
                if tid == Self.tokMsgUser {
                    state.seenModel = false
                    state.inThinking = false
                    for d in 0 ..< H { state.promptHSum[d] = 0 }
                    state.promptHCount = 0
                    state.cachedPromptE = nil
                } else {
                    genMaskArr[j] = 1.0
                    if tid == Self.tokContentThink {
                        state.inThinking = true
                    } else if tid == Self.tokEndMsg || tid == Self.tokContentText {
                        state.inThinking = false
                    }
                    if state.inThinking && !isSpec {
                        thinkMaskArr[j] = 1.0
                    }
                }
            }
        }

        let tokMask = MLXArray(tokMaskArr, [T, 1])
        let thinkMask = MLXArray(thinkMaskArr, [T, 1])

        // 1) QuantSilentPKMTap
        let (eRaw, pkmBytes) = pkmLookup(hf, qWeight: wQ)
        bytesRead += pkmBytes
        let e = eRaw * tokMask

        let gtQ = InklingOps.unweightedRmsNorm(matmul(hf, wGateTok.asType(.float32).T), eps: 1e-6)
        let gtK = InklingOps.unweightedRmsNorm(e, eps: 1e-6)
        let invSqrtEmb = Float(1.0 / Double(pkmSpec.emb_dim).squareRoot())
        let gTok = sum(gtQ * gtK, axis: -1, keepDims: true) * invSqrtEmb + tokGateBias
        let mP = pkmSpec.silence_margin
        let invDenP = Float(1.0) / max(Float(1e-4), 1.0 - mP)
        var alphaT = maximum(tanh(gTok) - mP, MLXArray(Float(0))) * invDenP * tokMask
        alphaT = alphaT * (Float(1.0) + thinkMask * (thinkScale - Float(1.0)))

        let v = matmul(e, wV.asType(.float32).T)
        let gamma = tanh(matmul(e, wGamma.asType(.float32).T)) * filmScale
        var delta = (alphaT * outScale) * (v + gamma * hf)

        let hasGen = genMaskArr.contains { $0 > 0 }
        if let eP = state.cachedPromptE, hasGen {
            let genMask = MLXArray(genMaskArr, [T, 1])
            let gpQ = InklingOps.unweightedRmsNorm(matmul(hf, wGatePrompt.asType(.float32).T), eps: 1e-6)
            let gpK = InklingOps.unweightedRmsNorm(eP, eps: 1e-6)
            let gPr = sum(gpQ * gpK, axis: -1, keepDims: true) * invSqrtEmb + promptGateBias
            let alphaP = maximum(tanh(gPr) - mP, MLXArray(Float(0))) * invDenP * tokMask * genMask
            let vp = matmul(eP, wVPrompt.asType(.float32).T)
            let gp = tanh(matmul(eP, wGammaPrompt.asType(.float32).T)) * promptFilmScale
            delta = delta + (alphaP * promptOutScale) * (vp + gp * hf)
        }

        let h1 = hf + delta

        // 2) EmpiricalBayesKLTreeTap
        let h1Norm = InklingOps.unweightedRmsNorm(h1, eps: 1e-6)
        let gLogit = matmul(h1Norm, treeWGateW.asType(.float32).T) + treeWGateB
        let mT = treeSpec.silence_margin
        let invDenT = Float(1.0) / max(Float(1e-4), 1.0 - mT)
        let alphaG = maximum(tanh(gLogit) - mT, MLXArray(Float(0))) * invDenT * tokMask
        eval(alphaG)
        let alphaGArr = alphaG.asArray(Float.self)

        var anyTreeActive = false
        for a in alphaGArr where a > 0 { anyTreeActive = true; break }
        if !anyTreeActive {
            store.recordL18(tokens: T, bytes: bytesRead, seconds: CFAbsoluteTimeGetCurrent() - tStart)
            return h1.reshaped(1, T, H)
        }

        let zRoute = matmul(h1, routeProj.asType(.float32))
        eval(zRoute, h1Norm)
        let zArr = zRoute.asArray(Float.self)
        let h1NormArr = h1Norm.asArray(Float.self)

        let rank = treeSpec.rank
        let nSub = 2 * rank + 1
        let halfH = H / 2
        let routeDim = treeSpec.route_dim
        var deltaTot = [Float](repeating: 0, count: T * H)
        var zTmp = [Float](repeating: 0, count: rank)
        var leafOut = [Float](repeating: 0, count: H)

        mapped.withUnsafeBytes { raw in
            let base = raw.baseAddress!.assumingMemoryBound(to: UInt8.self)
            zArr.withUnsafeBufferPointer { zBuf in
                h1NormArr.withUnsafeBufferPointer { hnBuf in
                    for t in 0 ..< T {
                        let aG = alphaGArr[t]
                        if aG <= 0 { continue }
                        let zPtr = zBuf.baseAddress! + t * routeDim
                        let hnPtr = hnBuf.baseAddress! + t * H
                        let dstOff = t * H
                        for (ti, tree) in trees.enumerated() {
                            let leaf = routeTree(tree, zRow: zPtr, routeDim: routeDim)
                            let scaleAll = aG * treeScales[ti] * tree.ebShrink[leaf]
                            if scaleAll == 0 { continue }

                            let leafPackBase = tree.spec.offset + leaf * nSub * halfH
                            let leafScaleBase = tree.spec.offset + tree.spec.packed_bytes + leaf * nSub * 2
                            bytesRead += nSub * (halfH + 2)

                            // z_r = dot(A_r, h1Norm[t])
                            for r in 0 ..< rank {
                                let bits = UInt16(littleEndian: raw.loadUnaligned(fromByteOffset: leafScaleBase + r * 2, as: UInt16.self))
                                let sc = Float(Float16(bitPattern: bits))
                                if sc == 0 { zTmp[r] = 0; continue }
                                let rowPtr = base + leafPackBase + r * halfH
                                var acc: Float = 0
                                for c in 0 ..< halfH {
                                    let byte = Int(rowPtr[c])
                                    acc += Self.nibLUT[byte & 0x0F] * hnPtr[c * 2]
                                    acc += Self.nibLUT[byte >> 4] * hnPtr[c * 2 + 1]
                                }
                                zTmp[r] = acc * sc
                            }

                            // leafOut = sum_r B_r * z_r + b
                            for d in 0 ..< H { leafOut[d] = 0 }
                            for r in 0 ..< rank {
                                let zr = zTmp[r]
                                if zr == 0 { continue }
                                let rowIdx = rank + r
                                let bits = UInt16(littleEndian: raw.loadUnaligned(fromByteOffset: leafScaleBase + rowIdx * 2, as: UInt16.self))
                                let sc = Float(Float16(bitPattern: bits))
                                if sc == 0 { continue }
                                let coef = zr * sc
                                let rowPtr = base + leafPackBase + rowIdx * halfH
                                for c in 0 ..< halfH {
                                    let byte = Int(rowPtr[c])
                                    leafOut[c * 2] += Self.nibLUT[byte & 0x0F] * coef
                                    leafOut[c * 2 + 1] += Self.nibLUT[byte >> 4] * coef
                                }
                            }
                            let bBits = UInt16(littleEndian: raw.loadUnaligned(fromByteOffset: leafScaleBase + (2 * rank) * 2, as: UInt16.self))
                            let bSc = Float(Float16(bitPattern: bBits))
                            if bSc != 0 {
                                let rowPtr = base + leafPackBase + (2 * rank) * halfH
                                for c in 0 ..< halfH {
                                    let byte = Int(rowPtr[c])
                                    leafOut[c * 2] += Self.nibLUT[byte & 0x0F] * bSc
                                    leafOut[c * 2 + 1] += Self.nibLUT[byte >> 4] * bSc
                                }
                            }
                            for d in 0 ..< H {
                                deltaTot[dstOff + d] += leafOut[d] * scaleAll
                            }
                        }
                    }
                }
            }
        }

        let out = h1 + MLXArray(deltaTot, [T, H])
        store.recordL18(tokens: T, bytes: bytesRead, seconds: CFAbsoluteTimeGetCurrent() - tStart)
        return out.reshaped(1, T, H)
    }
}
