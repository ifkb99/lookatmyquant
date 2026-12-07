import Foundation
import MLX
import MLXNN
import Darwin
import os

// MARK: - Configuration & Metadata

public struct Inkling2Config: Decodable {
    public let hiddenSize: Int
    public let numHiddenLayers: Int
    public let vocabSize: Int
    public let unpaddedVocabSize: Int
    public let numAttentionHeads: Int
    public let numKeyValueHeads: Int
    public let headDim: Int
    public let dRel: Int
    public let relExtent: Int
    public let logScalingNFloor: Int
    public let logScalingAlpha: Float
    public let rmsNormEps: Float
    public let qkL2ClipThreshold: Float
    public let relL2ClipThreshold: Float
    public let localLayerIds: Set<Int>
    public let sconvKernelSize: Int
    public let convKernelSize: Int
    public let finalLogitSoftcapping: Float
    public let slidingWindowSize: Int
    public let nLayersPerAttnResBlock: Int
    public let nRoutedExperts: Int
    public let numExpertsPerTok: Int
    public let intermediateSize: Int
    public let mlpGateSoftcap: Float
    public let mlpUpSoftcap: Float
    public let routeScale: Float
    public let loopStart: Int
    public let loopEnd: Int
    public let loopPasses: Int
    public let loopGateRank: Int

    public var totalVisits: Int {
        numHiddenLayers + (loopPasses - 1) * (loopEnd - loopStart)
    }

    private struct RawRoot: Decodable {
        let text_config: RawText?
    }

    private struct RawLoop: Decodable {
        let core_start: Int?
        let core_end: Int?
        let num_passes: Int?
        let gate_rank: Int?
    }

    private struct RawText: Decodable {
        let hidden_size: Int
        let num_hidden_layers: Int
        let vocab_size: Int
        let unpadded_vocab_size: Int?
        let num_attention_heads: Int
        let num_key_value_heads: Int
        let head_dim: Int
        let d_rel: Int
        let rel_extent: Int
        let log_scaling_n_floor: Int
        let log_scaling_alpha: Float
        let rms_norm_eps: Float
        let qk_l2_clip_threshold: Float
        let rel_l2_clip_threshold: Float
        let local_layer_ids: [Int]
        let sconv_kernel_size: Int?
        let conv_kernel_size: Int?
        let final_logit_softcapping: Float
        let sliding_window_size: Int
        let n_layers_per_attn_res_block: Int
        let n_routed_experts: Int
        let num_experts_per_tok: Int
        let intermediate_size: Int
        let mlp_gate_softcap: Float
        let mlp_up_softcap: Float
        let route_scale: Float
        let loop_config: RawLoop?
    }

    public init(from decoder: Decoder) throws {
        let root = try? RawRoot(from: decoder)
        let tc: RawText
        if let sub = root?.text_config {
            tc = sub
        } else {
            tc = try RawText(from: decoder)
        }
        hiddenSize = tc.hidden_size
        numHiddenLayers = tc.num_hidden_layers
        vocabSize = tc.vocab_size
        unpaddedVocabSize = tc.unpadded_vocab_size ?? tc.vocab_size
        numAttentionHeads = tc.num_attention_heads
        numKeyValueHeads = tc.num_key_value_heads
        headDim = tc.head_dim
        dRel = tc.d_rel
        relExtent = tc.rel_extent
        logScalingNFloor = tc.log_scaling_n_floor
        logScalingAlpha = tc.log_scaling_alpha
        rmsNormEps = tc.rms_norm_eps
        qkL2ClipThreshold = tc.qk_l2_clip_threshold
        relL2ClipThreshold = tc.rel_l2_clip_threshold
        localLayerIds = Set(tc.local_layer_ids)
        let sc = tc.sconv_kernel_size ?? 4
        sconvKernelSize = sc
        convKernelSize = tc.conv_kernel_size ?? sc
        finalLogitSoftcapping = tc.final_logit_softcapping
        slidingWindowSize = tc.sliding_window_size
        nLayersPerAttnResBlock = tc.n_layers_per_attn_res_block
        nRoutedExperts = tc.n_routed_experts
        numExpertsPerTok = tc.num_experts_per_tok
        intermediateSize = tc.intermediate_size
        mlpGateSoftcap = tc.mlp_gate_softcap
        mlpUpSoftcap = tc.mlp_up_softcap
        routeScale = tc.route_scale
        loopStart = tc.loop_config?.core_start ?? 6
        loopEnd = tc.loop_config?.core_end ?? 18
        loopPasses = tc.loop_config?.num_passes ?? 3
        loopGateRank = tc.loop_config?.gate_rank ?? 64
    }

    public static func load(from url: URL) throws -> Inkling2Config {
        try JSONDecoder().decode(Inkling2Config.self, from: Data(contentsOf: url))
    }
}

// MARK: - Math Primitives

enum InklingOps {
    private static let onesCache = OSAllocatedUnfairLock(initialState: [Int: MLXArray]())

    static func ones(_ dim: Int) -> MLXArray {
        if let hit = onesCache.withLock({ $0[dim] }) { return hit }
        let arr = MLXArray.ones([dim], dtype: .float32)
        eval(arr)
        onesCache.withLock { $0[dim] = arr }
        return arr
    }

    static func unweightedRmsNorm(_ x: MLXArray, eps: Float = 1e-6) -> MLXArray {
        let xf = x.asType(.float32)
        return MLXFast.rmsNorm(xf, weight: ones(xf.dim(-1)), eps: eps)
    }

    static func rmsNorm(_ x: MLXArray, weight: MLXArray, eps: Float = 1e-6) -> MLXArray {
        MLXFast.rmsNorm(x.asType(.float32), weight: weight, eps: eps)
    }

    static func l2Clip(_ x: MLXArray, threshold: Float) -> MLXArray {
        let xf = x.asType(.float32)
        let norm = sqrt(sum(xf * xf, axis: -1, keepDims: true))
        return xf * minimum(MLXArray(threshold) / (norm + 1e-6), MLXArray(Float(1.0)))
    }

    static func logScale(_ x: MLXArray, positionIds: MLXArray, alpha: Float, nFloor: Int) -> MLXArray {
        let ratio = (positionIds.asType(.float32) + 1.0) / Float(nFloor)
        let tau = 1.0 + alpha * log(maximum(ratio, MLXArray(Float(1.0))))
        let shape = tau.shape + [1, 1]
        return x.asType(.float32) * tau.reshaped(shape)
    }

    static func softcap(_ x: MLXArray, cap: Float) -> MLXArray {
        tanh(x / cap) * cap
    }

    static func softcappedSwiglu(_ gateUp: MLXArray, gateCap: Float = 4.0, upCap: Float = 25.0) -> MLXArray {
        let parts = split(gateUp.asType(.float32), parts: 2, axis: -1)
        let g = parts[0], u = parts[1]
        return (tanh(g / gateCap) * gateCap) * sigmoid(g) * (tanh(u / upCap) * upCap)
    }

    static func blockAttnRes(query: MLXArray, blockStates: [MLXArray], partial: MLXArray) -> [MLXArray] {
        let stacked = stackedArrays(blockStates + [partial.asType(.float32)], axis: -2) // [B, T, S, H]
        let H = stacked.dim(-1)
        let q = query.asType(.float32).reshaped(-1, H) // [Q, H]
        let stN = unweightedRmsNorm(stacked, eps: 1e-6) // [B, T, S, H]
        let invSqrtH = Float(1.0 / Double(H).squareRoot())
        let scores = matmul(q, stN.transposed(0, 1, 3, 2)) * invSqrtH // [B, T, Q, S]
        let w = softmax(scores, axis: -1)
        let out = matmul(w, stN) // [B, T, Q, H]
        let nQ = q.dim(0)
        return (0 ..< nQ).map { i in out[0..., 0..., i, 0...] }
    }

    private static func stackedArrays(_ xs: [MLXArray], axis: Int) -> MLXArray {
        concatenated(xs.map { $0.expandedDimensions(axis: axis) }, axis: axis)
    }

    static func messageGate(
        _ h: MLXArray, msg: MLXArray, downW: MLXArray, forgetW: MLXArray, msgW: MLXArray
    ) -> MLXArray {
        let hf = h.asType(.float32)
        let mf = msg.asType(.float32)
        let cat = concatenated([unweightedRmsNorm(hf, eps: 1e-6), unweightedRmsNorm(mf, eps: 1e-6)], axis: -1)
            .asType(downW.dtype)
        let g = matmul(cat, downW.T)
        let fg = tanh(matmul(g, forgetW.T).asType(.float32))
        let mg = tanh(matmul(g, msgW.T).asType(.float32))
        return (1.0 - fg) * hf + mg * mf
    }
}

// MARK: - 48-Visit KV + 4-Tap Causal Conv Cache

public final class Inkling2Cache {
    public let cfg: Inkling2Config
    var keys: [MLXArray?]
    var values: [MLXArray?]
    var convStates: [[MLXArray?]]
    public var seqLen = 0
    var l18State: InklingL18State?
    var routerMode: InklingRouterMode?

    private var specRecording = false
    private var specBaseSeq = 0
    private var specBaseKvLen: [Int]
    private var specIsSliding: [Bool]

    init(_ cfg: Inkling2Config) {
        self.cfg = cfg
        let n = cfg.totalVisits
        keys = Array(repeating: nil, count: n)
        values = Array(repeating: nil, count: n)
        convStates = Array(repeating: Array(repeating: nil, count: 4), count: n)
        specBaseKvLen = Array(repeating: 0, count: n)
        specIsSliding = Array(repeating: false, count: n)
    }

    func beginSpecVerify() {
        specRecording = true
        specBaseSeq = seqLen
        for s in 0 ..< keys.count {
            specBaseKvLen[s] = keys[s]?.dim(2) ?? 0
        }
    }

    func commitSpecVerify(kAccept: Int, blockLen: Int) {
        specRecording = false
        seqLen = specBaseSeq + kAccept
        for slot in 0 ..< keys.count {
            let wantLen = specBaseKvLen[slot] + kAccept
            if var K = keys[slot], var V = values[slot] {
                if wantLen <= 0 {
                    keys[slot] = nil
                    values[slot] = nil
                } else {
                    if K.dim(2) > wantLen {
                        K = contiguous(K[0..., 0..., ..<wantLen, 0...])
                        V = contiguous(V[0..., 0..., ..<wantLen, 0...])
                    }
                    if specIsSliding[slot] && K.dim(2) > cfg.slidingWindowSize {
                        let start = K.dim(2) - cfg.slidingWindowSize
                        K = contiguous(K[0..., 0..., start..., 0...])
                        V = contiguous(V[0..., 0..., start..., 0...])
                    }
                    keys[slot] = K
                    values[slot] = V
                }
            }
            for ci in 0 ..< 4 {
                if let cf = convStates[slot][ci] {
                    let need = cf.dim(1) - blockLen
                    convStates[slot][ci] = cf[0..., kAccept ..< (kAccept + need), 0...] * Float(1.0)
                }
            }
        }
        evalState()
    }

    func updateKV(slot: Int, k: MLXArray, v: MLXArray, isSliding: Bool) -> (MLXArray, MLXArray) {
        specIsSliding[slot] = isSliding
        let kf = k.asType(.float16)
        let vf = v.asType(.float16)
        let K: MLXArray
        let V: MLXArray
        if let prevK = keys[slot], let prevV = values[slot] {
            K = concatenated([prevK, kf], axis: 2)
            V = concatenated([prevV, vf], axis: 2)
        } else {
            K = kf
            V = vf
        }
        if !specRecording && isSliding && K.dim(2) > cfg.slidingWindowSize {
            let start = K.dim(2) - cfg.slidingWindowSize
            keys[slot] = contiguous(K[0..., 0..., start..., 0...])
            values[slot] = contiguous(V[0..., 0..., start..., 0...])
        } else {
            keys[slot] = K
            values[slot] = V
        }
        return (K, V)
    }

    func updateConv(slot: Int, convIdx: Int, xBtc: MLXArray, kernelSize: Int) -> MLXArray {
        let B = xBtc.dim(0), T = xBtc.dim(1), C = xBtc.dim(2)
        let need = kernelSize - 1
        let prev = convStates[slot][convIdx] ?? MLXArray.zeros([B, need, C], dtype: .float32)
        let full = concatenated([prev, xBtc], axis: 1)
        if specRecording {
            convStates[slot][convIdx] = full
        } else if T >= need {
            convStates[slot][convIdx] = xBtc[0..., (T - need)..., 0...] * Float(1.0)
        } else {
            convStates[slot][convIdx] = concatenated([prev[0..., T..., 0...], xBtc], axis: 1)
        }
        return full
    }

    var allArrays: [MLXArray] {
        var out: [MLXArray] = []
        for i in 0 ..< keys.count {
            if let k = keys[i] { out.append(k) }
            if let v = values[i] { out.append(v) }
            for c in convStates[i] {
                if let c { out.append(c) }
            }
        }
        return out
    }

    public func evalState() {
        let arrs = allArrays
        if !arrs.isEmpty { eval(arrs) }
    }
}

// MARK: - Zero-Dirty-RAM Memory-Mapped Packed Embedding

final class InklingPackedEmbed {
    private struct BucketMeta: Decodable {
        let kb: Int
        let opt: String
        let rows: Int
        let k: Int
    }

    private struct TensorEntry: Decodable {
        let dtype: String
        let shape: [Int]
        let data_offsets: [Int]
    }

    private struct Bucket {
        let lo: Int
        let hi: Int
        let opt: String
        let k: Int
        let codesOffset: Int
        let scalesOffset: Int
        let signsHost: [Float]
        let levels: [Float]
        let lut: [Float]
    }

    private let mappedData: Data
    private let invOrder: [Int32]
    private let buckets: [Bucket]
    private let embedNormW: MLXArray
    private let hiddenSize: Int
    private let eps: Float
    private let invSqrtN: Float

    init(dir: URL, lutsHost: [String: [Float]], embedNormW: MLXArray, eps: Float) throws {
        let metaList = try JSONDecoder().decode(
            [BucketMeta].self, from: Data(contentsOf: dir.appending(path: "embed_meta.json"))
        )
        let stURL = dir.appending(path: "embed_packed.safetensors")
        let data = try Data(contentsOf: stURL, options: .alwaysMapped)
        let hs = embedNormW.dim(0)
        self.mappedData = data
        self.embedNormW = embedNormW.asType(.float32)
        self.hiddenSize = hs
        self.eps = eps
        self.invSqrtN = Float(1.0 / Double(hs).squareRoot())

        let headerLen: Int = data.withUnsafeBytes { raw in
            Int(UInt64(littleEndian: raw.loadUnaligned(fromByteOffset: 0, as: UInt64.self)))
        }
        let headerData = data.subdata(in: 8 ..< (8 + headerLen))
        let rawObj = try JSONSerialization.jsonObject(with: headerData) as? [String: Any] ?? [:]
        var entries: [String: (Int, Int, [Int])] = [:]
        for (k, v) in rawObj where k != "__metadata__" {
            guard let d = v as? [String: Any],
                  let offs = d["data_offsets"] as? [Int], offs.count == 2,
                  let shp = d["shape"] as? [Int] else { continue }
            entries[k] = (8 + headerLen + offs[0], 8 + headerLen + offs[1], shp)
        }

        guard let orderInfo = entries["order"] else {
            throw NSError(domain: "InklingPackedEmbed", code: 1, userInfo: [NSLocalizedDescriptionKey: "missing order in embed_packed.safetensors"])
        }
        let nVocab = orderInfo.2[0]
        var inv = [Int32](repeating: 0, count: nVocab)
        data.withUnsafeBytes { raw in
            for i in 0 ..< nVocab {
                let tok = Int(Int32(littleEndian: raw.loadUnaligned(fromByteOffset: orderInfo.0 + i * 4, as: Int32.self)))
                inv[tok] = Int32(i)
            }
        }
        self.invOrder = inv

        var built: [Bucket] = []
        var lo = 0
        for bm in metaList {
            let kb = bm.kb
            guard let cInfo = entries["b\(kb)_codes"],
                  let scInfo = entries["b\(kb)_scales"],
                  let sgInfo = entries["b\(kb)_signs_in"] else {
                throw NSError(domain: "InklingPackedEmbed", code: 2, userInfo: [NSLocalizedDescriptionKey: "missing bucket \(kb)"])
            }
            var signs = [Float](repeating: 0, count: hs)
            data.withUnsafeBytes { raw in
                let count = sgInfo.1 - sgInfo.0
                if count == hs {
                    for j in 0 ..< hs {
                        let s8 = raw.loadUnaligned(fromByteOffset: sgInfo.0 + j, as: Int8.self)
                        signs[j] = Float(s8)
                    }
                } else if count == hs * 2 {
                    for j in 0 ..< hs {
                        let bits = UInt16(littleEndian: raw.loadUnaligned(fromByteOffset: sgInfo.0 + j * 2, as: UInt16.self))
                        signs[j] = Float(Float16(bitPattern: bits))
                    }
                } else {
                    for j in 0 ..< hs {
                        let bits = UInt32(littleEndian: raw.loadUnaligned(fromByteOffset: sgInfo.0 + j * 4, as: UInt32.self))
                        signs[j] = Float(bitPattern: bits)
                    }
                }
            }
            var levels: [Float] = []
            var lut: [Float] = []
            if bm.opt.hasPrefix("lm") {
                guard let lvInfo = entries["b\(kb)_levels"] else {
                    throw NSError(domain: "InklingPackedEmbed", code: 3, userInfo: [NSLocalizedDescriptionKey: "missing levels \(kb)"])
                }
                let nLv = (lvInfo.1 - lvInfo.0) / 4
                levels = [Float](repeating: 0, count: nLv)
                data.withUnsafeBytes { raw in
                    for j in 0 ..< nLv {
                        let bits = UInt32(littleEndian: raw.loadUnaligned(fromByteOffset: lvInfo.0 + j * 4, as: UInt32.self))
                        levels[j] = Float(bitPattern: bits)
                    }
                }
            } else {
                lut = lutsHost[bm.opt] ?? []
            }
            built.append(Bucket(
                lo: lo, hi: lo + bm.rows, opt: bm.opt, k: bm.k,
                codesOffset: cInfo.0, scalesOffset: scInfo.0,
                signsHost: signs, levels: levels, lut: lut
            ))
            lo += bm.rows
        }
        self.buckets = built
        eval(self.embedNormW)
    }

    func callAsFunction(_ inputIds: [Int]) -> MLXArray {
        let T = inputIds.count
        let n = hiddenSize
        var qFlat = [Float](repeating: 0, count: T * n)
        var sFlat = [Float](repeating: 0, count: T * n)

        mappedData.withUnsafeBytes { raw in
            for (t, tokId) in inputIds.enumerated() {
                let pos = Int(invOrder[tokId])
                var bIdx = 0
                while bIdx + 1 < buckets.count && pos >= buckets[bIdx].hi { bIdx += 1 }
                let b = buckets[bIdx]
                let r = pos - b.lo
                let scBits = UInt16(littleEndian: raw.loadUnaligned(fromByteOffset: b.scalesOffset + r * 2, as: UInt16.self))
                let scale = Float(Float16(bitPattern: scBits))
                let rowOutBase = t * n

                for j in 0 ..< n {
                    sFlat[rowOutBase + j] = b.signsHost[j] * invSqrtN
                }

                if b.opt.hasPrefix("lm") {
                    if b.k == 8 {
                        let cBase = b.codesOffset + r * n
                        for j in 0 ..< n {
                            let idx = Int(raw.loadUnaligned(fromByteOffset: cBase + j, as: UInt8.self))
                            qFlat[rowOutBase + j] = b.levels[idx] * scale
                        }
                    } else {
                        let bpr = (n * 6) / 8
                        let cBase = b.codesOffset + r * bpr
                        for g4 in stride(from: 0, to: n, by: 4) {
                            let bo = cBase + (g4 / 4) * 3
                            let b0 = UInt32(raw.loadUnaligned(fromByteOffset: bo, as: UInt8.self))
                            let b1 = UInt32(raw.loadUnaligned(fromByteOffset: bo + 1, as: UInt8.self))
                            let b2 = UInt32(raw.loadUnaligned(fromByteOffset: bo + 2, as: UInt8.self))
                            let v = b0 | (b1 << 8) | (b2 << 16)
                            qFlat[rowOutBase + g4] = b.levels[Int(v & 63)] * scale
                            qFlat[rowOutBase + g4 + 1] = b.levels[Int((v >> 6) & 63)] * scale
                            qFlat[rowOutBase + g4 + 2] = b.levels[Int((v >> 12) & 63)] * scale
                            qFlat[rowOutBase + g4 + 3] = b.levels[Int((v >> 18) & 63)] * scale
                        }
                    }
                } else {
                    let k = b.k
                    let wpr = (n * k) / 32
                    let rBase = b.codesOffset + r * wpr * 4
                    for j in 0 ..< n {
                        let bp = (n - 1 - j) * k
                        let wi = bp >> 5
                        let off = bp & 31
                        let w0 = UInt64(UInt32(littleEndian: raw.loadUnaligned(fromByteOffset: rBase + wi * 4, as: UInt32.self)))
                        let w1: UInt64 = (wi + 1 < wpr)
                            ? UInt64(UInt32(littleEndian: raw.loadUnaligned(fromByteOffset: rBase + (wi + 1) * 4, as: UInt32.self)))
                            : 0
                        let hi = off > 0 ? (w1 << UInt64(32 - off)) : 0
                        let s = Int(((w0 >> UInt64(off)) | hi) & 4095)
                        qFlat[rowOutBase + j] = b.lut[s] * scale
                    }
                }
            }
        }

        let f = InklingKernels.hadamardFactors(n: n)
        let qArr = MLXArray(qFlat, [T, f.aDim, f.bDim])
        let sArr = MLXArray(sFlat, [1, T, n])
        let z = matmul(matmul(f.At, qArr), f.B).reshaped(1, T, n) * sArr
        return InklingOps.rmsNorm(z, weight: embedNormW, eps: eps)
    }
}

// MARK: - Packed LM Head, Packed Linear, and Packed MoE

final class InklingPackedLMHead {
    private struct BucketMeta: Decodable {
        let kb: Int
        let opt: String
        let rows: Int
        let k: Int
        let g: Int?
        let K: Int?
        let hash_mult: UInt32?
    }

    private struct Bucket {
        let isLM: Bool
        let rows: Int
        let k: Int
        let g: Int
        let K: Int
        let hashMult: UInt32
        let codes: MLXArray
        let scales: MLXArray
        let signsIn: MLXArray
        let levelsOrLut: MLXArray
    }

    private let order: MLXArray
    private let orderDraft: MLXArray
    private let invOrder: MLXArray
    private let buckets: [Bucket]
    private let draftBucketsCount: Int
    private let cap: Float

    init(dir: URL, luts: [String: MLXArray], cap: Float) throws {
        self.cap = cap
        let metaList = try JSONDecoder().decode(
            [BucketMeta].self, from: Data(contentsOf: dir.appending(path: "head_meta.json"))
        )
        let arrays = try loadArrays(url: dir.appending(path: "head_packed.safetensors"))
        guard let orderArr = arrays["order"] else {
            throw NSError(domain: "InklingPackedLMHead", code: 1, userInfo: [NSLocalizedDescriptionKey: "missing order"])
        }
        eval(orderArr)
        let orderI32 = orderArr.asType(.int32)
        let orderHost = orderI32.asArray(Int32.self)
        var inv = [Int32](repeating: 0, count: orderHost.count)
        for (i, tok) in orderHost.enumerated() { inv[Int(tok)] = Int32(i) }
        self.order = orderI32
        self.invOrder = MLXArray(inv)

        var built: [Bucket] = []
        for bm in metaList {
            let kb = bm.kb
            let codes = arrays["b\(kb)_codes"]!
            let scales = arrays["b\(kb)_scales"]!
            let signsIn = arrays["b\(kb)_signs_in"]!.asType(.float32)
            if bm.opt.hasPrefix("lm") {
                let levels = arrays["b\(kb)_levels"]!.asType(.float32)
                built.append(Bucket(
                    isLM: true, rows: bm.rows, k: bm.k, g: 1, K: 0, hashMult: 0,
                    codes: codes, scales: scales, signsIn: signsIn, levelsOrLut: levels
                ))
            } else {
                built.append(Bucket(
                    isLM: false, rows: bm.rows, k: bm.k, g: bm.g ?? 1, K: bm.K ?? 4096,
                    hashMult: bm.hash_mult ?? 0, codes: codes, scales: scales,
                    signsIn: signsIn, levelsOrLut: luts[bm.opt]!
                ))
            }
        }
        self.buckets = built
        let dCount = min(5, built.count)
        self.draftBucketsCount = dCount
        let draftRows = built.prefix(dCount).reduce(0) { $0 + $1.rows }
        self.orderDraft = MLXArray(Array(orderHost.prefix(draftRows)))
        eval(allArrays)
    }

    var allArrays: [MLXArray] {
        var out = [order, orderDraft, invOrder]
        for b in buckets { out += [b.codes, b.scales, b.signsIn, b.levelsOrLut] }
        return out
    }

    private func computeOrdered(_ x2: MLXArray, bucketCount: Int) -> MLXArray {
        let H = x2.dim(1)
        var parts: [MLXArray] = []
        parts.reserveCapacity(bucketCount)
        for idx in 0 ..< bucketCount {
            let b = buckets[idx]
            let xRot = InklingKernels.rhtApplyIn(x2, signsF32: b.signsIn)
            let y: MLXArray
            if b.isLM {
                y = InklingKernels.lmDenseMatmul(
                    xRot: xRot, codesU8: b.codes, scalesF16: b.scales, levelsF32: b.levelsOrLut,
                    m: b.rows, n: H, k: b.k
                )
            } else {
                y = InklingKernels.trellisDenseMatmul(
                    xRot: xRot, codes: b.codes, scalesF16: b.scales, lutF16: b.levelsOrLut,
                    m: b.rows, n: H, k: b.k, g: b.g, lutEntries: b.K, hashMult: b.hashMult
                )
            }
            parts.append(y)
        }
        return parts.count == 1 ? parts[0] : concatenated(parts, axis: -1)
    }

    func callAsFunction(_ h: MLXArray) -> MLXArray {
        let B = h.dim(0), T = h.dim(1), H = h.dim(2)
        let ordered = computeOrdered(h.reshaped(B * T, H), bucketCount: buckets.count)
        let logits = ordered.take(invOrder, axis: -1)
        return InklingOps.softcap(logits, cap: cap).reshaped(B, T, -1)
    }

    /// Exact greedy argmax over all 200,058 tokens, skipping monotonic `softcap` and 200K `invOrder` gather.
    func argmax(_ h: MLXArray) -> MLXArray {
        let B = h.dim(0), T = h.dim(1), H = h.dim(2)
        let ordered = computeOrdered(h.reshaped(B * T, H), bucketCount: buckets.count)
        let bestOrd = ordered.argMax(axis: -1)
        return order.take(bestOrd, axis: 0).reshaped(B, T)
    }

    /// Zero-extra-RAM 32,768-row shortlist argmax over top Fisher/frequency buckets (`b0..4`) for DSpark's 7-step RNN.
    func draftArgmax(_ h1d: MLXArray) -> MLXArray {
        let ordered = computeOrdered(h1d.reshaped(1, -1), bucketCount: draftBucketsCount)
        let bestOrd = ordered[0].argMax(axis: -1)
        return orderDraft.take(bestOrd, axis: 0)
    }
}

final class InklingPackedLinear {
    struct Meta: Decodable {
        let fmt: String
        let m: Int
        let n: Int
        let k: Int
        let g: Int?
        let K: Int?
        let hash_mult: UInt32?
        let safe: String
        let out_rot: Bool?
    }

    private let isLM: Bool
    private let m: Int
    private let n: Int
    private let k: Int
    private let g: Int
    private let K: Int
    private let hashMult: UInt32
    private let codes: MLXArray
    private let scales: MLXArray
    private let signsIn: MLXArray
    private let signsOut: MLXArray?
    private let levelsOrLut: MLXArray

    init(meta: Meta, arrays: [String: MLXArray], luts: [String: MLXArray]) {
        m = meta.m
        n = meta.n
        k = meta.k
        let s = meta.safe
        codes = arrays["lin_\(s)_codes"]!
        scales = arrays["lin_\(s)_scales"]!
        signsIn = arrays["lin_\(s)_signs_in"]!.asType(.float32)
        if meta.out_rot == true, let so = arrays["lin_\(s)_signs_out"] {
            signsOut = so.asType(.float32)
        } else {
            signsOut = nil
        }
        if meta.fmt.hasPrefix("lm") {
            isLM = true
            g = 1; K = 0; hashMult = 0
            levelsOrLut = arrays["lin_\(s)_levels"]!.asType(.float32)
        } else {
            isLM = false
            g = meta.g ?? 1
            K = meta.K ?? 4096
            hashMult = meta.hash_mult ?? 0
            levelsOrLut = luts[meta.fmt]!
        }
    }

    var allArrays: [MLXArray] {
        var out = [codes, scales, signsIn, levelsOrLut]
        if let signsOut { out.append(signsOut) }
        return out
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let shape = x.shape
        let T = shape.dropLast().reduce(1, *)
        let xRot = InklingKernels.rhtApplyIn(x.reshaped(T, n), signsF32: signsIn)
        var y: MLXArray
        if isLM {
            y = InklingKernels.lmDenseMatmul(
                xRot: xRot, codesU8: codes, scalesF16: scales, levelsF32: levelsOrLut, m: m, n: n, k: k
            )
        } else {
            y = InklingKernels.trellisDenseMatmul(
                xRot: xRot, codes: codes, scalesF16: scales, lutF16: levelsOrLut,
                m: m, n: n, k: k, g: g, lutEntries: K, hashMult: hashMult
            )
        }
        if let signsOut {
            y = InklingKernels.rhtApplyOut(y, signsOutF32: signsOut)
        }
        return y.reshaped(Array(shape.dropLast()) + [m])
    }
}

final class InklingPackedMoE {
    static let idToFmt: [(Int32, String, Int, Int, Int, UInt32)] = [
        (0, "ht1", 1, 4, 512, InklingKernels.hashMultU32),
        (1, "ht2", 2, 4, 512, InklingKernels.hashMultU32),
        (2, "ht3", 3, 2, 1024, InklingKernels.hashMultU32),
        (3, "rtr1", 1, 1, 4096, 0),
        (4, "rtr2", 2, 1, 4096, 0),
        (5, "rtr3", 3, 1, 4096, 0),
        (6, "rtr4", 4, 1, 4096, 0),
    ]

    private struct Slab {
        let fid: Int32
        let codes: MLXArray
        let scales: MLXArray
        let lut: MLXArray
        let k: Int
        let g: Int
        let K: Int
        let hashMult: UInt32
    }

    private let cfg: Inkling2Config
    private let routerW: MLXArray
    private let routerBias: MLXArray
    private let guSignsIn: MLXArray
    private let dnSignsIn: MLXArray
    private let nRg: Int
    private let guMapFid: MLXArray
    private let guMapLoc: MLXArray
    private let dnMapFid: MLXArray
    private let dnMapLoc: MLXArray
    private let sentinel: MLXArray
    private let guSlabs: [Slab]
    private let dnSlabs: [Slab]

    init(arrays: [String: MLXArray], luts: [String: MLXArray], routerW: MLXArray, routerBias: MLXArray, cfg: Inkling2Config) {
        self.cfg = cfg
        self.routerW = routerW.asType(.float32)
        self.routerBias = routerBias.asType(.float32)
        self.guSignsIn = arrays["gu_signs_in"]!.asType(.float32)
        self.dnSignsIn = arrays["dn_signs_in"]!.asType(.float32)
        if let guRgRaw = arrays["gu_rg_map"], let dnRgRaw = arrays["dn_rg_map"] {
            let guRg = guRgRaw.asType(.int32)
            let dnRg = dnRgRaw.asType(.int32)
            self.nRg = guRg.dim(1)
            self.guMapFid = contiguous(guRg[0..., 0..., 0])
            self.guMapLoc = contiguous(guRg[0..., 0..., 1].asType(.uint32))
            self.dnMapFid = contiguous(dnRg[0..., 0..., 0])
            self.dnMapLoc = contiguous(dnRg[0..., 0..., 1].asType(.uint32))
        } else {
            let guMap = arrays["gu_map"]!.asType(.int32)
            let dnMap = arrays["dn_map"]!.asType(.int32)
            self.nRg = 1
            self.guMapFid = contiguous(guMap[0..., 0])
            self.guMapLoc = contiguous(guMap[0..., 1].asType(.uint32))
            self.dnMapFid = contiguous(dnMap[0..., 0])
            self.dnMapLoc = contiguous(dnMap[0..., 1].asType(.uint32))
        }
        self.sentinel = MLXArray(UInt32.max)

        var gu: [Slab] = []
        var dn: [Slab] = []
        for (fid, fmt, k, g, K, hmult) in Self.idToFmt {
            if let c = arrays["gu_\(fmt)_codes"], let sc = arrays["gu_\(fmt)_scales"], let lut = luts[fmt] {
                gu.append(Slab(fid: fid, codes: c, scales: sc, lut: lut, k: k, g: g, K: K, hashMult: hmult))
            }
            if let c = arrays["dn_\(fmt)_codes"], let sc = arrays["dn_\(fmt)_scales"], let lut = luts[fmt] {
                dn.append(Slab(fid: fid, codes: c, scales: sc, lut: lut, k: k, g: g, K: K, hashMult: hmult))
            }
        }
        self.guSlabs = gu
        self.dnSlabs = dn
    }

    var allArrays: [MLXArray] {
        var out = [routerW, routerBias, guSignsIn, dnSignsIn, guMapFid, guMapLoc, dnMapFid, dnMapLoc, sentinel]
        for s in guSlabs { out += [s.codes, s.scales, s.lut] }
        for s in dnSlabs { out += [s.codes, s.scales, s.lut] }
        return out
    }

    func callAsFunction(_ hiddenStates: MLXArray) -> MLXArray {
        let B = hiddenStates.dim(0), T = hiddenStates.dim(1), H = hiddenStates.dim(2)
        let N = B * T
        let kTop = cfg.numExpertsPerTok
        let nSlots = N * kTop
        let flat = hiddenStates.reshaped(N, H).asType(.float32)

        let logits = matmul(flat, routerW.T)
        let scores = sigmoid(logits)
        let biased = scores + routerBias.reshaped(1, -1)
        let idxTop = argPartition(-biased, kth: kTop - 1, axis: -1)[0..., ..<kTop]
        let wRaw = takeAlong(scores, idxTop, axis: -1)
        let wNorm = (wRaw / (sum(wRaw, axis: -1, keepDims: true) + 1e-20)) * cfg.routeScale

        let eidsFlat = idxTop.reshaped(-1)
        let xRot = InklingKernels.rhtApplyIn(flat, signsF32: guSignsIn)
        let useGrouped = (N >= 2 && N <= 8)
        let guRowsFull = 2 * cfg.intermediateSize
        let dnRowsFull = cfg.hiddenSize

        var yGuTotal: MLXArray?
        if nRg > 1 {
            let rgRowsGu = guRowsFull / nRg
            if useGrouped {
                let eidsU32 = eidsFlat.asType(.uint32)
                for s in guSlabs {
                    let yF = InklingKernels.trellisMoEGroupedRG(
                        xRot: xRot, codes: s.codes, scalesF16: s.scales, lutF16: s.lut,
                        expertIdsU32: eidsU32, rgFid: guMapFid, rgLoc: guMapLoc, targetFid: s.fid,
                        mFull: guRowsFull, rgRows: rgRowsGu, nRg: nRg, n: cfg.hiddenSize,
                        k: s.k, g: s.g, lutEntries: s.K, hashMult: s.hashMult, xDiv: kTop
                    )
                    yGuTotal = yGuTotal.map { $0 + yF } ?? yF
                }
            } else {
                let guFids = guMapFid.take(eidsFlat, axis: 0).reshaped(-1)
                let guLocs = guMapLoc.take(eidsFlat, axis: 0).reshaped(-1)
                let singleGu = guSlabs.count == 1
                for s in guSlabs {
                    let locs = singleGu ? guLocs : which(guFids .== s.fid, guLocs, sentinel)
                    let yF = InklingKernels.trellisMatvec(
                        xRot: xRot, codes: s.codes, scalesF16: s.scales, lutF16: s.lut, expertIds: locs,
                        m: rgRowsGu, n: cfg.hiddenSize, k: s.k, g: s.g, lutEntries: s.K, hashMult: s.hashMult,
                        xDiv: kTop * nRg
                    ).reshaped(nSlots, guRowsFull)
                    yGuTotal = yGuTotal.map { $0 + yF } ?? yF
                }
            }
        } else {
            let guFids = guMapFid.take(eidsFlat, axis: 0)
            let guLocs = guMapLoc.take(eidsFlat, axis: 0)
            let singleGu = guSlabs.count == 1
            for s in guSlabs {
                let locs = singleGu ? guLocs : which(guFids .== s.fid, guLocs, sentinel)
                let yF = useGrouped
                    ? InklingKernels.trellisMoEGrouped(
                        xRot: xRot, codes: s.codes, scalesF16: s.scales, lutF16: s.lut, expertIds: locs,
                        m: guRowsFull, n: cfg.hiddenSize, k: s.k, g: s.g, lutEntries: s.K, hashMult: s.hashMult, xDiv: kTop
                    )
                    : InklingKernels.trellisMatvec(
                        xRot: xRot, codes: s.codes, scalesF16: s.scales, lutF16: s.lut, expertIds: locs,
                        m: guRowsFull, n: cfg.hiddenSize, k: s.k, g: s.g, lutEntries: s.K, hashMult: s.hashMult, xDiv: kTop
                    )
                yGuTotal = yGuTotal.map { $0 + yF } ?? yF
            }
        }

        let act = InklingOps.softcappedSwiglu(yGuTotal!, gateCap: cfg.mlpGateSoftcap, upCap: cfg.mlpUpSoftcap)
        let actRot = InklingKernels.rhtApplyIn(act, signsF32: dnSignsIn)

        var yDnTotal: MLXArray?
        if nRg > 1 {
            let rgRowsDn = dnRowsFull / nRg
            if useGrouped {
                let eidsU32 = eidsFlat.asType(.uint32)
                for s in dnSlabs {
                    let yF = InklingKernels.trellisMoEGroupedRG(
                        xRot: actRot, codes: s.codes, scalesF16: s.scales, lutF16: s.lut,
                        expertIdsU32: eidsU32, rgFid: dnMapFid, rgLoc: dnMapLoc, targetFid: s.fid,
                        mFull: dnRowsFull, rgRows: rgRowsDn, nRg: nRg, n: cfg.intermediateSize,
                        k: s.k, g: s.g, lutEntries: s.K, hashMult: s.hashMult, xDiv: 1
                    )
                    yDnTotal = yDnTotal.map { $0 + yF } ?? yF
                }
            } else {
                let dnFids = dnMapFid.take(eidsFlat, axis: 0).reshaped(-1)
                let dnLocs = dnMapLoc.take(eidsFlat, axis: 0).reshaped(-1)
                let singleDn = dnSlabs.count == 1
                for s in dnSlabs {
                    let locs = singleDn ? dnLocs : which(dnFids .== s.fid, dnLocs, sentinel)
                    let yF = InklingKernels.trellisMatvec(
                        xRot: actRot, codes: s.codes, scalesF16: s.scales, lutF16: s.lut, expertIds: locs,
                        m: rgRowsDn, n: cfg.intermediateSize, k: s.k, g: s.g, lutEntries: s.K, hashMult: s.hashMult,
                        xDiv: nRg
                    ).reshaped(nSlots, dnRowsFull)
                    yDnTotal = yDnTotal.map { $0 + yF } ?? yF
                }
            }
        } else {
            let dnFids = dnMapFid.take(eidsFlat, axis: 0)
            let dnLocs = dnMapLoc.take(eidsFlat, axis: 0)
            let singleDn = dnSlabs.count == 1
            for s in dnSlabs {
                let locs = singleDn ? dnLocs : which(dnFids .== s.fid, dnLocs, sentinel)
                let yF = useGrouped
                    ? InklingKernels.trellisMoEGrouped(
                        xRot: actRot, codes: s.codes, scalesF16: s.scales, lutF16: s.lut, expertIds: locs,
                        m: dnRowsFull, n: cfg.intermediateSize, k: s.k, g: s.g, lutEntries: s.K, hashMult: s.hashMult, xDiv: 1
                    )
                    : InklingKernels.trellisMatvec(
                        xRot: actRot, codes: s.codes, scalesF16: s.scales, lutF16: s.lut, expertIds: locs,
                        m: dnRowsFull, n: cfg.intermediateSize, k: s.k, g: s.g, lutEntries: s.K, hashMult: s.hashMult, xDiv: 1
                    )
                yDnTotal = yDnTotal.map { $0 + yF } ?? yF
            }
        }

        let out = sum(yDnTotal!.reshaped(N, kTop, H) * wNorm.expandedDimensions(axis: -1), axis: 1)
        return out.reshaped(B, T, H)
    }
}

// MARK: - Decoder Layer & 48-Visit Looped Inkling-2-Mini Model

final class InklingDecoderLayer {
    private struct LayerMeta: Decodable {
        let linears: [String: InklingPackedLinear.Meta]
    }

    let layerIdx: Int
    let cfg: Inkling2Config
    let isSliding: Bool
    let isLoop: Bool
    let isBlockBoundary: Bool

    private let qLin: InklingPackedLinear
    private let kLin: InklingPackedLinear
    private let vLin: InklingPackedLinear
    private let oLin: InklingPackedLinear
    private let oGate: InklingPackedLinear
    private let relLin: InklingPackedLinear

    private let attnInQ: MLXArray?
    private let mlpInQ: MLXArray
    private let inLn: MLXArray?
    private let qInLn: MLXArray?
    private let kInLn: MLXArray?
    private let vInLn: MLXArray?
    private let postAttnLn: MLXArray

    private let qScale: MLXArray
    private let relScale: MLXArray
    private let relProj: MLXArray
    private let sinkW: MLXArray

    private let kConvW: MLXArray?
    private let vConvW: MLXArray?
    private let kDynSt: MLXArray?
    private let kDynPr: MLXArray?
    private let vDynSt: MLXArray?
    private let vDynPr: MLXArray?
    private let postAttnConvW: MLXArray
    private let postMlpConvW: MLXArray

    private let qMsgGate: (MLXArray, MLXArray, MLXArray)?
    private let kMsgGate: (MLXArray, MLXArray, MLXArray)?
    private let vMsgGate: (MLXArray, MLXArray, MLXArray)?
    private let mlpMsgGate: (MLXArray, MLXArray, MLXArray)?

    let moe: any InklingMoELayer

    init(layerIdx: Int, cfg: Inkling2Config, dir: URL, luts: [String: MLXArray], st: [String: MLXArray], split: InklingSplitStore? = nil) throws {
        self.layerIdx = layerIdx
        self.cfg = cfg
        isSliding = cfg.localLayerIds.contains(layerIdx)
        isLoop = layerIdx >= cfg.loopStart && layerIdx < cfg.loopEnd
        isBlockBoundary = (layerIdx % cfg.nLayersPerAttnResBlock) == 0

        let tag = String(format: "layer_%02d", layerIdx)
        let meta = try JSONDecoder().decode(
            LayerMeta.self, from: Data(contentsOf: dir.appending(path: "\(tag)_meta.json"))
        )
        let arrays = try loadArrays(url: dir.appending(path: "\(tag)_packed.safetensors"))

        qLin = InklingPackedLinear(meta: meta.linears["self_attn.q_proj.linear"]!, arrays: arrays, luts: luts)
        kLin = InklingPackedLinear(meta: meta.linears["self_attn.k_proj.linear"]!, arrays: arrays, luts: luts)
        vLin = InklingPackedLinear(meta: meta.linears["self_attn.v_proj.linear"]!, arrays: arrays, luts: luts)
        oLin = InklingPackedLinear(meta: meta.linears["self_attn.o_proj.linear"]!, arrays: arrays, luts: luts)
        oGate = InklingPackedLinear(meta: meta.linears["self_attn.o_proj.gate_proj"]!, arrays: arrays, luts: luts)
        relLin = InklingPackedLinear(meta: meta.linears["self_attn.relative_position_bias.linear"]!, arrays: arrays, luts: luts)

        let p = "model.layers.\(layerIdx)."
        attnInQ = st[p + "attention_input.query"]?.asType(.float32)
        mlpInQ = st[p + "mlp_input.query"]!.asType(.float32)
        if isSliding {
            inLn = st[p + "input_layernorm.weight"]!.asType(.float32)
            qInLn = nil; kInLn = nil; vInLn = nil
        } else {
            inLn = nil
            qInLn = st[p + "q_input_layernorm.weight"]!.asType(.float32)
            kInLn = st[p + "k_input_layernorm.weight"]!.asType(.float32)
            vInLn = st[p + "v_input_layernorm.weight"]!.asType(.float32)
        }
        postAttnLn = st[p + "post_attention_layernorm.weight"]!.asType(.float32)

        qScale = st[p + "self_attn.q_proj.norm.scale"]!.asType(.float32)
        relScale = st[p + "self_attn.relative_position_bias.norm.scale"]!.asType(.float32)
        relProj = st[p + "self_attn.relative_position_bias.proj"]!.asType(.float32)
        sinkW = st[p + "self_attn.sink_proj.weight"]!.asType(.float32)

        if isSliding {
            kConvW = st[p + "self_attn.k_proj.sconv.conv1d.weight"]![0..., 0, 0...].T.asType(.float32)
            vConvW = st[p + "self_attn.v_proj.sconv.conv1d.weight"]![0..., 0, 0...].T.asType(.float32)
            kDynSt = nil; kDynPr = nil; vDynSt = nil; vDynPr = nil
        } else {
            kConvW = nil; vConvW = nil
            let nH = cfg.numKeyValueHeads
            let hD = cfg.headDim
            let K = cfg.sconvKernelSize
            kDynSt = st[p + "self_attn.k_proj.sconv.static_weight"]!.asType(.float32).T.reshaped(1, 1, nH, hD, K)
            kDynPr = st[p + "self_attn.k_proj.sconv.weight_proj.weight"]!.asType(.float32)
            vDynSt = st[p + "self_attn.v_proj.sconv.static_weight"]!.asType(.float32).T.reshaped(1, 1, nH, hD, K)
            vDynPr = st[p + "self_attn.v_proj.sconv.weight_proj.weight"]!.asType(.float32)
        }

        postAttnConvW = st[p + "post_attention_convolution.conv1d.weight"]![0..., 0, 0...].T.asType(.float32)
        postMlpConvW = st[p + "post_mlp_convolution.conv1d.weight"]![0..., 0, 0...].T.asType(.float32)

        if isLoop {
            func gate(_ gn: String) -> (MLXArray, MLXArray, MLXArray) {
                (
                    st[p + "\(gn).down_proj.weight"]!.asType(.bfloat16),
                    st[p + "\(gn).forget_gate_proj.weight"]!.asType(.bfloat16),
                    st[p + "\(gn).message_gate_proj.weight"]!.asType(.bfloat16)
                )
            }
            qMsgGate = gate("q_message_gate")
            kMsgGate = gate("k_message_gate")
            vMsgGate = gate("v_message_gate")
            mlpMsgGate = gate("mlp_message_gate")
        } else {
            qMsgGate = nil; kMsgGate = nil; vMsgGate = nil; mlpMsgGate = nil
        }

        if let split {
            moe = InklingSplitMoE(
                layer: layerIdx, arrays: arrays, luts: luts,
                routerW: st[p + "mlp.gate.weight"]!,
                routerBias: st[p + "mlp.gate.e_score_correction_bias"]!,
                cfg: cfg, store: split
            )
        } else {
            moe = InklingPackedMoE(
                arrays: arrays, luts: luts,
                routerW: st[p + "mlp.gate.weight"]!,
                routerBias: st[p + "mlp.gate.e_score_correction_bias"]!,
                cfg: cfg
            )
        }
    }

    var allArrays: [MLXArray] {
        var out = qLin.allArrays + kLin.allArrays + vLin.allArrays + oLin.allArrays + oGate.allArrays + relLin.allArrays
        out += [mlpInQ, postAttnLn, qScale, relScale, relProj, sinkW, postAttnConvW, postMlpConvW]
        out += [attnInQ, inLn, qInLn, kInLn, vInLn, kConvW, vConvW, kDynSt, kDynPr, vDynSt, vDynPr].compactMap { $0 }
        for g in [qMsgGate, kMsgGate, vMsgGate, mlpMsgGate].compactMap({ $0 }) {
            out += [g.0, g.1, g.2]
        }
        out += moe.allArrays
        return out
    }

    private func shortConv(_ x: MLXArray, wKc: MLXArray, cache: Inkling2Cache, slot: Int, convIdx: Int) -> MLXArray {
        let K = wKc.dim(0)
        let xf = x.asType(.float32)
        let ctx = cache.updateConv(slot: slot, convIdx: convIdx, xBtc: xf, kernelSize: K)
        let invS = Float(1.0 / Double(K + 1).squareRoot())
        let T = xf.dim(1)
        if K == 4 && T == 1 {
            return (sum(ctx * wKc.expandedDimensions(axis: 0), axis: 1, keepDims: true) + xf) * invS
        }
        let c0 = ctx[0..., 0 ..< T, 0...] * wKc[0 ..< 1, 0...].expandedDimensions(axis: 0)
        let c1 = ctx[0..., 1 ..< (T + 1), 0...] * wKc[1 ..< 2, 0...].expandedDimensions(axis: 0)
        let c2 = ctx[0..., 2 ..< (T + 2), 0...] * wKc[2 ..< 3, 0...].expandedDimensions(axis: 0)
        let c3 = ctx[0..., 3 ..< (T + 3), 0...] * wKc[3 ..< 4, 0...].expandedDimensions(axis: 0)
        return (c0 + c1 + c2 + c3 + xf) * invS
    }

    private func dynamicShortConv(
        _ x: MLXArray, dynIn: MLXArray, stHk: MLXArray, projW: MLXArray, numHeads: Int,
        cache: Inkling2Cache, slot: Int, convIdx: Int
    ) -> MLXArray {
        let B = x.dim(0), T = x.dim(1), C = x.dim(2)
        let K = stHk.dim(4)
        let headDim = C / numHeads
        let xf = x.asType(.float32)
        let ctx = cache.updateConv(slot: slot, convIdx: convIdx, xBtc: xf, kernelSize: K)
        let invS = Float(1.0 / Double(2 * K + 1).squareRoot())
        let dyn = matmul(dynIn.asType(.float32), projW.T).reshaped(B, T, numHeads, 1, K)
        let w = stHk + dyn
        let c0 = ctx[0..., 3 ..< (T + 3), 0...].reshaped(B, T, numHeads, headDim)
        let c1 = ctx[0..., 2 ..< (T + 2), 0...].reshaped(B, T, numHeads, headDim)
        let c2 = ctx[0..., 1 ..< (T + 1), 0...].reshaped(B, T, numHeads, headDim)
        let c3 = ctx[0..., 0 ..< T, 0...].reshaped(B, T, numHeads, headDim)
        let w0 = w[0..., 0..., 0..., 0..., 0]
        let w1 = w[0..., 0..., 0..., 0..., 1]
        let w2 = w[0..., 0..., 0..., 0..., 2]
        let w3 = w[0..., 0..., 0..., 0..., 3]
        let out = (c0 * w0 + c1 * w1 + c2 * w2 + c3 * w3).reshaped(B, T, C)
        return (out + xf) * invS
    }

    func callAsFunction(
        _ hiddenStates: MLXArray,
        blockStates: [MLXArray],
        positionIds: MLXArray,
        cache: Inkling2Cache,
        cacheSlot: Int,
        messages: [MLXArray]? = nil
    ) -> MLXArray {
        let B = hiddenStates.dim(0), T = hiddenStates.dim(1)
        let blockResidual = hiddenStates

        let qIn: MLXArray
        let kIn: MLXArray
        let vIn: MLXArray

        if isSliding {
            let h = attnInQ.map { InklingOps.blockAttnRes(query: $0, blockStates: blockStates, partial: hiddenStates)[0] } ?? hiddenStates
            if let messages, let qg = qMsgGate, let kg = kMsgGate, let vg = vMsgGate {
                qIn = InklingOps.rmsNorm(InklingOps.messageGate(h, msg: messages[0], downW: qg.0, forgetW: qg.1, msgW: qg.2), weight: inLn!, eps: cfg.rmsNormEps)
                kIn = InklingOps.rmsNorm(InklingOps.messageGate(h, msg: messages[1], downW: kg.0, forgetW: kg.1, msgW: kg.2), weight: inLn!, eps: cfg.rmsNormEps)
                vIn = InklingOps.rmsNorm(InklingOps.messageGate(h, msg: messages[2], downW: vg.0, forgetW: vg.1, msgW: vg.2), weight: inLn!, eps: cfg.rmsNormEps)
            } else {
                let normed = InklingOps.rmsNorm(h, weight: inLn!, eps: cfg.rmsNormEps)
                qIn = normed; kIn = normed; vIn = normed
            }
        } else {
            var qH: MLXArray, kH: MLXArray, vH: MLXArray
            if let attnInQ {
                let trio = InklingOps.blockAttnRes(query: attnInQ, blockStates: blockStates, partial: hiddenStates)
                qH = trio[0]; kH = trio[1]; vH = trio[2]
            } else {
                qH = hiddenStates; kH = hiddenStates; vH = hiddenStates
            }
            if let messages, let qg = qMsgGate, let kg = kMsgGate, let vg = vMsgGate {
                qH = InklingOps.messageGate(qH, msg: messages[0], downW: qg.0, forgetW: qg.1, msgW: qg.2)
                kH = InklingOps.messageGate(kH, msg: messages[1], downW: kg.0, forgetW: kg.1, msgW: kg.2)
                vH = InklingOps.messageGate(vH, msg: messages[2], downW: vg.0, forgetW: vg.1, msgW: vg.2)
            }
            qIn = InklingOps.rmsNorm(qH, weight: qInLn!, eps: cfg.rmsNormEps)
            kIn = InklingOps.rmsNorm(kH, weight: kInLn!, eps: cfg.rmsNormEps)
            vIn = InklingOps.rmsNorm(vH, weight: vInLn!, eps: cfg.rmsNormEps)
        }

        // Q, K, V projections
        var q = qLin(qIn).reshaped(B, T, cfg.numAttentionHeads, cfg.headDim)
        q = InklingOps.l2Clip(q * qScale, threshold: cfg.qkL2ClipThreshold)
        if !isSliding {
            q = InklingOps.logScale(q, positionIds: positionIds, alpha: cfg.logScalingAlpha, nFloor: cfg.logScalingNFloor)
        }
        q = q.transposed(0, 2, 1, 3)

        var kRaw = kLin(kIn)
        var vRaw = vLin(vIn)
        if isSliding {
            kRaw = shortConv(kRaw, wKc: kConvW!, cache: cache, slot: cacheSlot, convIdx: 0)
            vRaw = shortConv(vRaw, wKc: vConvW!, cache: cache, slot: cacheSlot, convIdx: 1)
        } else {
            kRaw = dynamicShortConv(kRaw, dynIn: kIn, stHk: kDynSt!, projW: kDynPr!, numHeads: cfg.numKeyValueHeads, cache: cache, slot: cacheSlot, convIdx: 0)
            vRaw = dynamicShortConv(vRaw, dynIn: vIn, stHk: vDynSt!, projW: vDynPr!, numHeads: cfg.numKeyValueHeads, cache: cache, slot: cacheSlot, convIdx: 1)
        }

        let k = InklingOps.l2Clip(kRaw.reshaped(B, T, cfg.numKeyValueHeads, cfg.headDim), threshold: cfg.qkL2ClipThreshold).transposed(0, 2, 1, 3)
        let v = InklingOps.unweightedRmsNorm(vRaw.reshaped(B, T, cfg.numKeyValueHeads, cfg.headDim), eps: cfg.rmsNormEps).transposed(0, 2, 1, 3)

        let (kAll, vAll) = cache.updateKV(slot: cacheSlot, k: k, v: v, isSliding: isSliding)
        let kvLen = kAll.dim(2)

        // Relative position bias
        var relSt = relLin(qIn).reshaped(B, T, cfg.numAttentionHeads, cfg.dRel)
        relSt = InklingOps.l2Clip(relSt * relScale, threshold: cfg.relL2ClipThreshold)
        if !isSliding {
            relSt = InklingOps.logScale(relSt, positionIds: positionIds, alpha: cfg.logScalingAlpha, nFloor: cfg.logScalingNFloor)
        }
        let relLogits = matmul(relSt, relProj).transposed(0, 2, 1, 3) // [B, 24, T, relExtent]

        let qPos = positionIds[0] // [T]
        let kvEnd = cache.seqLen + T
        let kvStart = kvEnd - kvLen
        let kvPos = MLXArray(Int32(kvStart) ..< Int32(kvEnd)) // [kvLen]
        let relDist = qPos.expandedDimensions(axis: 1) - kvPos.expandedDimensions(axis: 0) // [T, kvLen]
        let validRel = (relDist .>= 0) .&& (relDist .< Int32(cfg.relExtent))
        let gIdx = clip(relDist, min: 0, max: cfg.relExtent - 1)
        let gIdxFull = broadcast(gIdx.reshaped(1, 1, T, kvLen), to: [B, cfg.numAttentionHeads, T, kvLen])
        let gathered = takeAlong(relLogits, gIdxFull, axis: -1)
        let posBias = which(validRel.reshaped(1, 1, T, kvLen), gathered, MLXArray(Float(0.0)))

        // Causal (+ sliding window) GQA SDPA with per-token sinks
        let allowed = isSliding
            ? ((relDist .>= 0) .&& (relDist .< Int32(cfg.slidingWindowSize)))
            : (relDist .>= 0)
        let sinks = matmul(qIn, sinkW.T).transposed(0, 2, 1).expandedDimensions(axis: -1) // [B, 24, T, 1]
        let nKv = cfg.numKeyValueHeads
        let nRep = cfg.numAttentionHeads / nKv
        let D = cfg.headDim

        let qg = q.reshaped(B, nKv, nRep, T, D)
        let kg = kAll.asType(.float32).expandedDimensions(axis: 2)
        let vg = vAll.asType(.float32).expandedDimensions(axis: 2)
        let pb = posBias.reshaped(B, nKv, nRep, T, kvLen)
        let al = allowed.reshaped(1, 1, 1, T, kvLen)
        let sk = sinks.reshaped(B, nKv, nRep, T, 1)
        let invSqrtD = Float(1.0 / Double(D).squareRoot())

        var scores = matmul(qg, kg.transposed(0, 1, 2, 4, 3)) * invSqrtD + pb
        scores = which(al, scores, MLXArray(Float(-1e9)))
        let combined = concatenated([scores, sk], axis: -1)
        let probs = softmax(combined, axis: -1)[0..., 0..., 0..., 0..., ..<kvLen]
        var attnOut = matmul(probs, vg)
            .reshaped(B, nKv * nRep, T, D)
            .transposed(0, 2, 1, 3)
            .reshaped(B, T, nKv * nRep * D)

        let gate = sigmoid(oGate(qIn))
        attnOut = oLin(attnOut * gate)
        attnOut = shortConv(attnOut, wKc: postAttnConvW, cache: cache, slot: cacheSlot, convIdx: 2)

        let localBlocks: [MLXArray]
        let residual: MLXArray
        let hPost: MLXArray
        if isBlockBoundary {
            localBlocks = blockStates + [blockResidual.asType(.float32)]
            residual = attnOut
            hPost = attnOut
        } else {
            localBlocks = blockStates
            residual = blockResidual.asType(.float32) + attnOut
            hPost = residual
        }

        var hMlp = InklingOps.blockAttnRes(query: mlpInQ, blockStates: localBlocks, partial: hPost)[0]
        if let messages, let mg = mlpMsgGate {
            hMlp = InklingOps.messageGate(hMlp, msg: messages[3], downW: mg.0, forgetW: mg.1, msgW: mg.2)
        }
        hMlp = InklingOps.rmsNorm(hMlp, weight: postAttnLn, eps: cfg.rmsNormEps)

        var mlpOut = moe(hMlp)
        mlpOut = shortConv(mlpOut, wKc: postMlpConvW, cache: cache, slot: cacheSlot, convIdx: 3)
        return residual + mlpOut
    }
}

public final class Inkling2Model {
    public let cfg: Inkling2Config
    let embed: any InklingEmbedding
    /// Set when the folder is a memory-and-disk split (it holds `split.json`): the store its experts are read through.
    public let split: InklingSplitStore?
    /// Optional Stage-2 L18 flash memory tap (1M-slot PKM + EB-KLTree).
    public let l18Memory: InklingL18FlashMemory?
    private let prefillChunk: Int
    let lmHead: InklingPackedLMHead
    private let finalInQ: MLXArray
    private let finalNormW: MLXArray
    private let messageInQ: MLXArray
    private let layers: [InklingDecoderLayer]

    public init(directory: URL) throws {
        let localCfg = try Inkling2Config.load(from: directory.appending(path: "config.json"))
        cfg = localCfg
        let lutsRaw = try loadArrays(url: directory.appending(path: "luts.safetensors"))
        eval(Array(lutsRaw.values))
        var lutsHost: [String: [Float]] = [:]
        for (k, v) in lutsRaw {
            let f = v.asType(.float32)
            eval(f)
            lutsHost[k] = f.asArray(Float.self)
        }

        let st = try loadArrays(url: directory.appending(path: "steering.safetensors"))
        let store = FileManager.default.fileExists(atPath: directory.appending(path: "split.json").path)
            ? try InklingSplitStore(directory: directory) : nil
        split = store
        if let store, let l18Info = store.manifest.l18 {
            l18Memory = try InklingL18FlashMemory(directory: directory, info: l18Info, hiddenSize: localCfg.hiddenSize)
        } else {
            l18Memory = nil
        }
        // Split builds stream cold experts one at a time in prefill, so a 64-token chunk uses <25 MB activation RAM
        // while avoiding repeated cache thrashing across the 48 layer visits.
        prefillChunk = InklingSplitStore.prefillChunkOverride ?? (store == nil ? 16 : 64)
        if let store {
            embed = try InklingInt8Embed(
                directory: directory, info: store.manifest.embed,
                embedNormW: st["model.embed_tokens.embed_norm.weight"]!, eps: localCfg.rmsNormEps
            )
        } else {
            embed = try InklingPackedEmbed(
                dir: directory,
                lutsHost: lutsHost,
                embedNormW: st["model.embed_tokens.embed_norm.weight"]!,
                eps: localCfg.rmsNormEps
            )
        }
        finalInQ = st["model.final_input.query"]!.asType(.float32)
        finalNormW = st["model.norm.weight"]!.asType(.float32)
        messageInQ = st["model.message_input.query"]!.asType(.float32)
        eval(finalInQ, finalNormW, messageInQ)

        var builtLayers: [InklingDecoderLayer] = []
        builtLayers.reserveCapacity(localCfg.numHiddenLayers)
        for i in 0 ..< localCfg.numHiddenLayers {
            let layer = try autoreleasepool {
                try InklingDecoderLayer(layerIdx: i, cfg: localCfg, dir: directory, luts: lutsRaw, st: st, split: store)
            }
            eval(layer.allArrays)
            Memory.clearCache()
            builtLayers.append(layer)
        }
        layers = builtLayers

        lmHead = try autoreleasepool {
            try InklingPackedLMHead(dir: directory, luts: lutsRaw, cap: localCfg.finalLogitSoftcapping)
        }
        if let store, store.manifest.dual_routers != nil, store.routerModeOverride == .effort0 {
            try setRouterMode(.effort0)
        }
        Memory.clearCache()
    }

    /// Swaps active split MoE routers in place (`.highEffort` vs `.effort0`) with zero extra resident RAM.
    public func setRouterMode(_ mode: InklingRouterMode) throws {
        guard let store = split, let dr = store.manifest.dual_routers else { return }
        let target: InklingRouterMode = (mode == .effort0) ? .effort0 : .highEffort
        guard target != store.activeRouterMode else { return }
        let fname = (target == .effort0) ? dr.effort0_file : dr.he_file
        try autoreleasepool {
            let arrays = try loadArrays(url: store.directory.appending(path: fname))
            var updated: [MLXArray] = []
            updated.reserveCapacity(layers.count * 2)
            for i in 0 ..< layers.count {
                guard let splitMoE = layers[i].moe as? InklingSplitMoE else { continue }
                let p = "model.layers.\(i).mlp.gate."
                guard let w = arrays[p + "weight"], let b = arrays[p + "e_score_correction_bias"] else {
                    throw NSError(domain: "Inkling2Model", code: 3, userInfo: [NSLocalizedDescriptionKey: "Missing router tensors for layer \(i) in \(fname)"])
                }
                updated += splitMoE.setRouter(weight: w, bias: b, applyBiasDelta: target == .highEffort)
            }
            eval(updated)
        }
        Memory.clearCache()
        store.recordRouterSwitch(to: target)
    }

    private func syncRouterMode(_ inputIds: [Int], cache: Inkling2Cache) {
        guard let store = split, store.manifest.dual_routers != nil else { return }
        let target: InklingRouterMode
        if cache.seqLen == 0 {
            target = store.detectRouterMode(promptIds: inputIds)
            cache.routerMode = target
        } else {
            target = cache.routerMode ?? store.activeRouterMode
        }
        if target != store.activeRouterMode {
            try? setRouterMode(target)
        }
    }

    public func makeCache() -> Inkling2Cache {
        let c = Inkling2Cache(cfg)
        if l18Memory != nil { c.l18State = InklingL18State(hiddenSize: cfg.hiddenSize) }
        return c
    }

    public func forwardCore(
        _ inputIds: [Int],
        cache: Inkling2Cache,
        allLogits: Bool,
        tapVisits: [Int] = []
    ) -> (logits: MLXArray, taps: MLXArray?) {
        runCore(inputIds, cache: cache, allPositions: allLogits, greedyArgmax: false, tapVisits: tapVisits)
    }

    /// Exact greedy token IDs (`int32[1, T]` or `int32[1, 1]`), skipping 200K `invOrder` gather and `softcap` allocations.
    public func forwardGreedy(
        _ inputIds: [Int],
        cache: Inkling2Cache,
        allPositions: Bool,
        tapVisits: [Int] = []
    ) -> (predIds: MLXArray, taps: MLXArray?) {
        runCore(inputIds, cache: cache, allPositions: allPositions, greedyArgmax: true, tapVisits: tapVisits)
    }

    private func runCore(
        _ inputIds: [Int],
        cache: Inkling2Cache,
        allPositions: Bool,
        greedyArgmax: Bool,
        tapVisits: [Int]
    ) -> (MLXArray, MLXArray?) {
        syncRouterMode(inputIds, cache: cache)
        // Chunk long prefills into <=16-token slices so peak activation RAM stays <40 MB inside iPhone Air's 5.99 GiB cap.
        if !allPositions && inputIds.count > prefillChunk {
            let chunk = prefillChunk
            var tapParts: [MLXArray] = []
            var t0 = 0
            while t0 + chunk < inputIds.count {
                autoreleasepool {
                    let slice = Array(inputIds[t0 ..< (t0 + chunk)])
                    let (_, subTaps) = forwardStep(
                        slice, cache: cache, allPositions: false, computeHead: false, greedyArgmax: greedyArgmax, tapVisits: tapVisits
                    )
                    if let subTaps {
                        eval(subTaps)
                        tapParts.append(subTaps)
                    }
                    cache.evalState()
                    Memory.clearCache()
                }
                t0 += chunk
            }
            let tail = Array(inputIds[t0...])
            let (out, lastTaps) = forwardStep(
                tail, cache: cache, allPositions: false, computeHead: true, greedyArgmax: greedyArgmax, tapVisits: tapVisits
            )
            if let lastTaps {
                eval(out, lastTaps)
                tapParts.append(lastTaps)
                cache.evalState()
                let fullTaps = tapParts.count == 1 ? tapParts[0] : concatenated(tapParts, axis: 0)
                eval(fullTaps)
                return (out, fullTaps)
            }
            eval(out)
            cache.evalState()
            return (out, nil)
        }
        return forwardStep(
            inputIds, cache: cache, allPositions: allPositions, computeHead: true, greedyArgmax: greedyArgmax, tapVisits: tapVisits
        )
    }

    private func forwardStep(
        _ inputIds: [Int],
        cache: Inkling2Cache,
        allPositions: Bool,
        computeHead: Bool,
        greedyArgmax: Bool,
        tapVisits: [Int]
    ) -> (MLXArray, MLXArray?) {
        var h = embed(inputIds) // [1, T, H]
        let T = h.dim(1)
        let positionIds = MLXArray(Int32(cache.seqLen) ..< Int32(cache.seqLen + T)).reshaped(1, T)
        var blockStates: [MLXArray] = []
        let tapSet = Set(tapVisits)
        var captured: [Int: MLXArray] = [:]
        var visit = 0

        let flushPass = T > 8

        // 1. Pre-loop layers (L0..5)
        for i in 0 ..< cfg.loopStart {
            if tapSet.contains(visit) { captured[visit] = h[0].asType(.float32) }
            let L = layers[i]
            let newH = L(h, blockStates: blockStates, positionIds: positionIds, cache: cache, cacheSlot: i)
            if L.isBlockBoundary { blockStates.append(h.asType(.float32)) }
            h = newH
            visit += 1
        }
        if flushPass { eval([h] + blockStates + Array(captured.values) + cache.allArrays) }

        let preLoopH = h
        let preLoopBlocks = blockStates
        let numPre = preLoopBlocks.count

        // 2. Pass 0 over loop layers (L6..17)
        for i in cfg.loopStart ..< cfg.loopEnd {
            if tapSet.contains(visit) { captured[visit] = h[0].asType(.float32) }
            let L = layers[i]
            let newH = L(h, blockStates: blockStates, positionIds: positionIds, cache: cache, cacheSlot: i)
            if L.isBlockBoundary { blockStates.append(h.asType(.float32)) }
            h = newH
            visit += 1
        }
        if flushPass { eval([h, preLoopH] + blockStates + preLoopBlocks + Array(captured.values) + cache.allArrays) }

        // 3. Passes 1..loopPasses-1 with cross-pass messages
        let numLoop = cfg.loopEnd - cfg.loopStart
        for loopIdx in 1 ..< cfg.loopPasses {
            let prevBlocks = Array(blockStates.dropFirst(numPre + 1))
            let prevH = h
            h = preLoopH
            blockStates = preLoopBlocks
            let cacheOffset = cfg.numHiddenLayers + (loopIdx - 1) * numLoop - cfg.loopStart
            for (loopLayerIdx, i) in (cfg.loopStart ..< cfg.loopEnd).enumerated() {
                if tapSet.contains(visit) { captured[visit] = h[0].asType(.float32) }
                let L = layers[i]
                let msgs = InklingOps.blockAttnRes(query: messageInQ[loopLayerIdx], blockStates: prevBlocks, partial: prevH)
                let newH = L(h, blockStates: blockStates, positionIds: positionIds, cache: cache, cacheSlot: i + cacheOffset, messages: msgs)
                if L.isBlockBoundary { blockStates.append(h.asType(.float32)) }
                h = newH
                visit += 1
            }
            if flushPass { eval([h, preLoopH] + blockStates + preLoopBlocks + Array(captured.values) + cache.allArrays) }
        }

        // 4. Post-loop layers (L18..23)
        for i in cfg.loopEnd ..< cfg.numHiddenLayers {
            if tapSet.contains(visit) { captured[visit] = h[0].asType(.float32) }
            let L = layers[i]
            var newH = L(h, blockStates: blockStates, positionIds: positionIds, cache: cache, cacheSlot: i)
            if let l18Memory, let store = split, i == l18Memory.layerIdx, !store.bypassL18(for: store.activeRouterMode) {
                if cache.l18State == nil { cache.l18State = InklingL18State(hiddenSize: cfg.hiddenSize) }
                newH = l18Memory(newH, inputIds: inputIds, state: cache.l18State!, store: store)
            }
            if L.isBlockBoundary { blockStates.append(h.asType(.float32)) }
            h = newH
            visit += 1
        }

        // 5. Final AttnRes + norm + unpadded lm_head
        h = InklingOps.blockAttnRes(query: finalInQ, blockStates: blockStates, partial: h)[0]
        h = InklingOps.rmsNorm(h, weight: finalNormW, eps: cfg.rmsNormEps)
        if tapSet.contains(visit) { captured[visit] = h[0].asType(.float32) }
        cache.seqLen += T

        let headOut: MLXArray
        if computeHead {
            let headIn = allPositions ? h : h[0..., (T - 1)..., 0...]
            headOut = greedyArgmax ? lmHead.argmax(headIn) : lmHead(headIn)
        } else {
            headOut = h[0..., (T - 1)..., ..<1]
        }

        if !tapVisits.isEmpty {
            let stacked = concatenated(tapVisits.map { captured[$0]!.expandedDimensions(axis: 1) }, axis: 1) // [T, 4, H]
            return (headOut, stacked)
        }
        return (headOut, nil)
    }
}

// MARK: - 3-Layer 4-Bit DSpark MTP Drafter

public final class DSparkDrafter {
    private struct QLinear {
        let w: MLXArray
        let scales: MLXArray?
        let biases: MLXArray?
        let bits: Int
        let groupSize: Int

        init(weights: [String: MLXArray], key: String, bits: Int = 4, groupSize: Int = 64) {
            let raw = weights[key]!
            if let sc = weights[key + ".scales"], let bi = weights[key + ".biases"] {
                w = raw; scales = sc; biases = bi
            } else {
                w = raw.asType(.float32); scales = nil; biases = nil
            }
            self.bits = bits
            self.groupSize = groupSize
        }

        var allArrays: [MLXArray] { [w, scales, biases].compactMap { $0 } }

        func callAsFunction(_ x: MLXArray) -> MLXArray {
            if let scales, let biases {
                return quantizedMM(
                    x.asType(.bfloat16), w, scales: scales, biases: biases,
                    transpose: true, groupSize: groupSize, bits: bits
                ).asType(.float32)
            }
            return matmul(x.asType(.float32), w.T)
        }
    }

    private struct QEmbedding {
        let w: MLXArray
        let scales: MLXArray?
        let biases: MLXArray?
        let bits: Int
        let groupSize: Int

        init(weights: [String: MLXArray], key: String, bits: Int = 4, groupSize: Int = 64) {
            w = weights[key]!
            scales = weights[key + ".scales"]
            biases = weights[key + ".biases"]
            self.bits = bits
            self.groupSize = groupSize
        }

        var allArrays: [MLXArray] { [w, scales, biases].compactMap { $0 } }

        func callAsFunction(_ idx: MLXArray) -> MLXArray {
            if let scales, let biases {
                return dequantized(
                    w.take(idx, axis: 0),
                    scales: scales.take(idx, axis: 0),
                    biases: biases.take(idx, axis: 0),
                    groupSize: groupSize, bits: bits
                ).asType(.float32)
            }
            return w.take(idx, axis: 0).asType(.float32)
        }
    }

    private struct Layer {
        let dflareNorm: MLXArray
        let inLn: MLXArray
        let postLn: MLXArray
        let qNorm: MLXArray
        let kNorm: MLXArray
        let kNormCtx: MLXArray
        let qProj: QLinear
        let kProj: QLinear
        let vProj: QLinear
        let kProjCtx: QLinear
        let vProjCtx: QLinear
        let oProj: QLinear
        let gateProj: QLinear
        let upProj: QLinear
        let downProj: QLinear

        var allArrays: [MLXArray] {
            [dflareNorm, inLn, postLn, qNorm, kNorm, kNormCtx]
                + qProj.allArrays + kProj.allArrays + vProj.allArrays
                + kProjCtx.allArrays + vProjCtx.allArrays + oProj.allArrays
                + gateProj.allArrays + upProj.allArrays + downProj.allArrays
        }
    }

    private struct RawRoot: Decodable {
        struct MTP: Decodable {
            let hidden_size: Int
            let num_hidden_layers: Int
            let num_attention_heads: Int
            let num_key_value_heads: Int
            let head_dim: Int
            let rms_norm_eps: Float
            let rope_theta: Float
            let local_layer_ids: [Int]
            let sliding_window_size: Int
            let block_size: Int
            let markov_rank: Int
            let target_layer_ids: [Int]
        }
        let mtp_config: MTP
    }

    let hiddenSize: Int
    let numLayers: Int
    let numHeads: Int
    let numKvHeads: Int
    let headDim: Int
    let nRep: Int
    let eps: Float
    let ropeTheta: Float
    let localLayers: Set<Int>
    let window: Int
    let blockSize: Int
    let markovRank: Int
    let targetLayerIds: [Int]

    private let fuseAlpha: MLXArray
    private let maskEmbed: MLXArray
    private let finalNorm: MLXArray
    private let layers: [Layer]
    private let markovW1: QEmbedding
    private let rnnProjW: QLinear
    private let rnnProjB: MLXArray
    private let hiddenOutW: QLinear
    private let hiddenOutB: MLXArray
    private let headDflareNorm: MLXArray
    private let ropeInvFreq: MLXArray

    private var ctxK: [MLXArray?]
    private var ctxV: [MLXArray?]
    private(set) var ctxLen = 0
    var fRnn: MLXArray?

    public init(directory: URL, fallbackConfigURL: URL) throws {
        let cfgURL = FileManager.default.fileExists(atPath: directory.appending(path: "config.json").path)
            ? directory.appending(path: "config.json")
            : fallbackConfigURL
        let root = try JSONDecoder().decode(RawRoot.self, from: Data(contentsOf: cfgURL))
        let mc = root.mtp_config
        hiddenSize = mc.hidden_size
        numLayers = mc.num_hidden_layers
        numHeads = mc.num_attention_heads
        numKvHeads = mc.num_key_value_heads
        headDim = mc.head_dim
        nRep = numHeads / numKvHeads
        eps = mc.rms_norm_eps
        ropeTheta = mc.rope_theta
        localLayers = Set(mc.local_layer_ids)
        window = mc.sliding_window_size
        blockSize = mc.block_size
        markovRank = mc.markov_rank
        targetLayerIds = mc.target_layer_ids

        let stURL = FileManager.default.fileExists(atPath: directory.appending(path: "mtp_4bit.safetensors").path)
            ? directory.appending(path: "mtp_4bit.safetensors")
            : directory.appending(path: "mtp.safetensors")
        let w = try loadArrays(url: stURL)

        fuseAlpha = softmax(w["fuse_weight"]!.asType(.float32), axis: -1)
        maskEmbed = w["mask_embed"]!.asType(.float32)
        finalNorm = w["norm.weight"]!.asType(.float32)

        var built: [Layer] = []
        for i in 0 ..< numLayers {
            let p = "layers.\(i)."
            built.append(Layer(
                dflareNorm: w[p + "dflare_norm.weight"]!.asType(.float32),
                inLn: w[p + "input_layernorm.weight"]!.asType(.float32),
                postLn: w[p + "post_attention_layernorm.weight"]!.asType(.float32),
                qNorm: w[p + "self_attn.q_norm.weight"]!.asType(.float32),
                kNorm: w[p + "self_attn.k_norm.weight"]!.asType(.float32),
                kNormCtx: w[p + "self_attn.k_norm_ctx.weight"]!.asType(.float32),
                qProj: QLinear(weights: w, key: p + "self_attn.q_proj.weight"),
                kProj: QLinear(weights: w, key: p + "self_attn.k_proj.weight"),
                vProj: QLinear(weights: w, key: p + "self_attn.v_proj.weight"),
                kProjCtx: QLinear(weights: w, key: p + "self_attn.k_proj_ctx.weight"),
                vProjCtx: QLinear(weights: w, key: p + "self_attn.v_proj_ctx.weight"),
                oProj: QLinear(weights: w, key: p + "self_attn.o_proj.weight"),
                gateProj: QLinear(weights: w, key: p + "mlp.gate_proj.weight"),
                upProj: QLinear(weights: w, key: p + "mlp.up_proj.weight"),
                downProj: QLinear(weights: w, key: p + "mlp.down_proj.weight")
            ))
        }
        layers = built

        markovW1 = QEmbedding(weights: w, key: "markov_head.markov_w1.weight")
        rnnProjW = QLinear(weights: w, key: "markov_head.rnn_proj.weight")
        rnnProjB = w["markov_head.rnn_proj.bias"]!.asType(.float32)
        hiddenOutW = QLinear(weights: w, key: "markov_head.hidden_out.weight")
        hiddenOutB = w["markov_head.hidden_out.bias"]!.asType(.float32)
        headDflareNorm = w["markov_head.dflare_norm.weight"]!.asType(.float32)

        let half = headDim / 2
        let freqs = (0 ..< half).map { Float(exp(-log(Double(mc.rope_theta)) * Double($0) / Double(half))) }
        ropeInvFreq = MLXArray(freqs).reshaped(1, half)

        ctxK = Array(repeating: nil, count: numLayers)
        ctxV = Array(repeating: nil, count: numLayers)

        var toEval = [fuseAlpha, maskEmbed, finalNorm, rnnProjB, hiddenOutB, headDflareNorm, ropeInvFreq]
        toEval += markovW1.allArrays + rnnProjW.allArrays + hiddenOutW.allArrays
        for l in layers { toEval += l.allArrays }
        eval(toEval)
        Memory.clearCache()
    }

    public func reset() {
        ctxK = Array(repeating: nil, count: numLayers)
        ctxV = Array(repeating: nil, count: numLayers)
        ctxLen = 0
        fRnn = nil
    }

    private func applyRope(_ x: MLXArray, positions: MLXArray) -> MLXArray {
        let half = headDim / 2
        let angles = positions.asType(.float32).reshaped(-1, 1) * ropeInvFreq // [T, half]
        let c = cos(angles).reshaped(1, 1, -1, half)
        let s = sin(angles).reshaped(1, 1, -1, half)
        let xf = x.asType(.float32)
        let x1 = xf[0..., 0..., 0..., ..<half]
        let x2 = xf[0..., 0..., 0..., half...]
        return concatenated([x1 * c - x2 * s, x2 * c + x1 * s], axis: -1)
    }

    private func mixRmsNorm(_ targets: MLXArray, alpha: MLXArray, weight: MLXArray) -> MLXArray {
        let mixed = sum(targets.asType(.float32) * alpha.reshaped(1, -1, 1), axis: 1)
        return InklingOps.rmsNorm(mixed, weight: weight, eps: eps)
    }

    func pushContext(_ targetTaps: MLXArray, startPos: Int) {
        let T = targetTaps.dim(0)
        guard T > 0 else { return }
        let positions = MLXArray(Int32(startPos) ..< Int32(startPos + T))
        for (i, L) in layers.enumerated() {
            let ctx = mixRmsNorm(targetTaps, alpha: fuseAlpha[i], weight: L.dflareNorm)
            var k = L.kProjCtx(ctx).reshaped(1, T, numKvHeads, headDim)
            let v = L.vProjCtx(ctx).reshaped(1, T, numKvHeads, headDim).transposed(0, 2, 1, 3).asType(.float16)
            k = InklingOps.rmsNorm(k, weight: L.kNormCtx, eps: eps).transposed(0, 2, 1, 3)
            let kf = applyRope(k, positions: positions).asType(.float16)
            if let prevK = ctxK[i], let prevV = ctxV[i] {
                ctxK[i] = concatenated([prevK, kf], axis: 2)
                ctxV[i] = concatenated([prevV, v], axis: 2)
            } else {
                ctxK[i] = kf
                ctxV[i] = v
            }
            if localLayers.contains(i), let curK = ctxK[i], let curV = ctxV[i], curK.dim(2) > window {
                let st = curK.dim(2) - window
                ctxK[i] = contiguous(curK[0..., 0..., st..., 0...])
                ctxV[i] = contiguous(curV[0..., 0..., st..., 0...])
            }
        }
        ctxLen = startPos + T
        fRnn = mixRmsNorm(targetTaps[(T - 1)..., 0..., 0...], alpha: fuseAlpha[numLayers], weight: headDflareNorm)[0]
        evalState()
    }

    func evalState() {
        var arrs: [MLXArray] = []
        for i in 0 ..< numLayers {
            if let k = ctxK[i] { arrs.append(k) }
            if let v = ctxV[i] { arrs.append(v) }
        }
        if let fRnn { arrs.append(fRnn) }
        if !arrs.isEmpty { eval(arrs) }
    }

    /// Proposes `[anchorTok, d_1, ..., d_{verifyLen - 1}]` with bounded peak memory.
    func propose(
        anchorTok: Int,
        verifyLen: Int? = nil,
        embed: any InklingEmbedding,
        lmHead: InklingPackedLMHead
    ) -> [Int] {
        let bLen = blockSize // Always run the 3 bidirectional layers at their trained width 8
        let vLen = min(bLen, max(2, verifyLen ?? bLen))
        let ancEmb = embed([anchorTok])[0, 0, 0...] // [H]
        let masks = broadcast(maskEmbed.reshaped(1, hiddenSize), to: [bLen - 1, hiddenSize])
        var h = concatenated([ancEmb.reshaped(1, hiddenSize), masks], axis: 0) // [8, H]
        let positions = MLXArray(Int32(ctxLen) ..< Int32(ctxLen + bLen))

        let invSqrtD = Float(1.0 / Double(headDim).squareRoot())
        for (i, L) in layers.enumerated() {
            let res = h
            let xn = InklingOps.rmsNorm(h, weight: L.inLn, eps: eps)
            var q = L.qProj(xn).reshaped(1, bLen, numHeads, headDim)
            var k = L.kProj(xn).reshaped(1, bLen, numKvHeads, headDim)
            let v = L.vProj(xn).reshaped(1, bLen, numKvHeads, headDim).transposed(0, 2, 1, 3)
            q = applyRope(InklingOps.rmsNorm(q, weight: L.qNorm, eps: eps).transposed(0, 2, 1, 3), positions: positions)
            k = applyRope(InklingOps.rmsNorm(k, weight: L.kNorm, eps: eps).transposed(0, 2, 1, 3), positions: positions)

            let kAll = ctxK[i].map { concatenated([$0.asType(.float32), k], axis: 2) } ?? k
            let vAll = ctxV[i].map { concatenated([$0.asType(.float32), v], axis: 2) } ?? v

            // Zero-copy GQA bidirectional attention over [ctx_kv, self_block_kv]
            let qg = q.reshaped(1, numKvHeads, nRep, bLen, headDim)
            let kg = kAll.expandedDimensions(axis: 2)
            let vg = vAll.expandedDimensions(axis: 2)
            let scores = matmul(qg, kg.transposed(0, 1, 2, 4, 3)) * invSqrtD
            let probs = softmax(scores, axis: -1)
            let attnOut = matmul(probs, vg)
                .reshaped(1, numHeads, bLen, headDim)
                .transposed(0, 2, 1, 3)
                .reshaped(bLen, numHeads * headDim)
            h = res + L.oProj(attnOut)

            let res2 = h
            let mn = InklingOps.rmsNorm(h, weight: L.postLn, eps: eps)
            h = res2 + L.downProj(silu(L.gateProj(mn)) * L.upProj(mn))
        }

        h = InklingOps.rmsNorm(h, weight: finalNorm, eps: eps) // [8, H]

        var state = MLXArray.zeros([markovRank], dtype: .float32)
        var prevTok = MLXArray([Int32(anchorTok)])
        var toks: [MLXArray] = [prevTok]
        toks.reserveCapacity(vLen)
        let fRnnVec = fRnn!

        for s in 1 ..< vLen {
            let prevEmb = markovW1(prevTok)[0]
            let hs = h[s]
            let inp = concatenated([state, prevEmb, hs, fRnnVec], axis: 0).reshaped(1, -1)
            let proj = (rnnProjW(inp) + rnnProjB)[0]
            let parts = split(proj, parts: 3, axis: 0)
            let gate = sigmoid(parts[0])
            state = gate * state + (1.0 - gate) * tanh(parts[1])
            let latent = tanh(parts[2])
            let deltaH = hiddenOutW(latent.reshaped(1, -1))[0] + hiddenOutB
            let nxt = lmHead.draftArgmax(hs + deltaH).reshaped(1).asType(.int32)
            toks.append(nxt)
            prevTok = nxt
        }
        let draftArr = concatenated(toks, axis: 0)
        eval(draftArr)
        return draftArr.asArray(Int32.self).map(Int.init)
    }
}

// MARK: - Process Memory Helper & Generation Runner

public enum InklingMemoryInfo {
    /// Returns current and peak physical memory footprint in decimal gigabytes (`1e9` bytes).
    public static func footprintGB() -> (current: Double, peak: Double) {
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<integer_t>.size)
        let kr = withUnsafeMutablePointer(to: &info) { ptr in
            ptr.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
            }
        }
        guard kr == KERN_SUCCESS else { return (0, 0) }
        return (Double(info.phys_footprint) / 1e9, Double(info.ledger_phys_footprint_peak) / 1e9)
    }
}

public struct InklingGenerationResult: Sendable {
    public var model: String
    public var method: String
    public var blockSize: Int
    public var timeToFirstTokenS: Double = 0
    public var generatedTokens: Int = 0
    public var decodeTokensPerSecond: Double = 0
    public var rounds: Int = 0
    public var meanTokensPerRound: Double = 1
    public var footprintPeakGB: Double = 0
    public var thermal: String = "nominal"
    public var tokenIds: [Int] = []

    public init(model: String, method: String, blockSize: Int) {
        self.model = model
        self.method = method
        self.blockSize = blockSize
    }
}

public enum InklingRunner {
    public static func generate(
        target: Inkling2Model,
        drafter: DSparkDrafter? = nil,
        prompt: [Int],
        maxTokens: Int,
        blockSize: Int? = nil,
        adaptive: Bool = true,
        eosIds: Set<Int> = [200_010, 200_006, 199_999],
        name: String = "inkling-2-mini"
    ) -> InklingGenerationResult {
        let vLen = min(drafter?.blockSize ?? 8, max(2, blockSize ?? (drafter?.blockSize ?? 8)))
        var r = InklingGenerationResult(model: name, method: drafter == nil ? "plain" : "dspark", blockSize: drafter == nil ? 1 : vLen)
        let cache = target.makeCache()
        let tapIds = drafter?.targetLayerIds ?? []
        drafter?.reset()

        let start = Date()
        let (firstPreds, taps) = target.forwardGreedy(prompt, cache: cache, allPositions: false, tapVisits: tapIds)
        let firstArr = firstPreds[0, 0]
        if let taps { eval(firstArr, taps) } else { eval(firstArr) }
        cache.evalState()
        var anchor = Int(firstArr.item(Int32.self))
        if let drafter, let taps {
            drafter.pushContext(taps, startPos: 0)
        }
        Memory.clearCache()
        let firstAt = Date()
        r.timeToFirstTokenS = firstAt.timeIntervalSince(start)
        target.split?.markPrefillDone()

        var out = [anchor]
        var lengths: [Int] = []

        if let drafter, !eosIds.contains(anchor) {
            var ewmaAccept = 5.0
            var serialCooldown = 0
            var serialBurstLen = 16

            while out.count < maxTokens && !eosIds.contains(anchor) {
                var done = false
                autoreleasepool {
                    if adaptive && serialCooldown > 0 {
                        let pos = cache.seqLen
                        let (sPreds, sTaps) = target.forwardGreedy([anchor], cache: cache, allPositions: false, tapVisits: tapIds)
                        let nxtArr = sPreds[0, 0]
                        eval(nxtArr, sTaps!)
                        cache.evalState()
                        let nxt = Int(nxtArr.item(Int32.self))
                        drafter.pushContext(sTaps!, startPos: pos)
                        out.append(nxt)
                        lengths.append(1)
                        anchor = nxt
                        serialCooldown -= 1
                        return
                    }

                    let dynCap = adaptive
                        ? (ewmaAccept >= 4.5 ? vLen : (ewmaAccept >= 3.2 ? min(5, vLen) : min(4, vLen)))
                        : vLen
                    let curBlock = min(dynCap, maxTokens - out.count + 1)
                    if curBlock < 2 {
                        let (sPreds, _) = target.forwardGreedy([anchor], cache: cache, allPositions: false)
                        let nxtArr = sPreds[0, 0]
                        eval(nxtArr)
                        cache.evalState()
                        out.append(Int(nxtArr.item(Int32.self)))
                        done = true
                        return
                    }

                    let draftBlock = drafter.propose(anchorTok: anchor, verifyLen: curBlock, embed: target.embed, lmHead: target.lmHead)
                    let basePos = cache.seqLen
                    cache.beginSpecVerify()
                    let (verPreds2D, verTaps) = target.forwardGreedy(draftBlock, cache: cache, allPositions: true, tapVisits: tapIds)
                    let verPreds = verPreds2D[0]
                    eval(verPreds, verTaps!)
                    let preds = verPreds.asArray(Int32.self).map(Int.init)

                    var kMatch = 0
                    for j in 1 ..< curBlock {
                        if preds[j - 1] == draftBlock[j] { kMatch += 1 } else { break }
                    }
                    let kCommit = kMatch + 1
                    cache.commitSpecVerify(kAccept: kCommit, blockLen: curBlock)
                    drafter.pushContext(verTaps![..<kCommit], startPos: basePos)

                    let raw = Array(draftBlock[1 ..< (kMatch + 1)]) + [preds[kMatch]]
                    for tok in raw {
                        if out.count >= maxTokens { break }
                        out.append(tok)
                        anchor = tok
                        if eosIds.contains(tok) { break }
                    }
                    lengths.append(raw.count)
                    ewmaAccept = 0.6 * ewmaAccept + 0.4 * Double(raw.count)
                    if adaptive && lengths.count >= 2 && ewmaAccept < 2.7 {
                        serialCooldown = serialBurstLen
                        serialBurstLen = min(48, serialBurstLen * 2)
                        ewmaAccept = 3.4
                    }
                }
                if done { break }
            }
        } else if !eosIds.contains(anchor) {
            while out.count < maxTokens && !eosIds.contains(anchor) {
                autoreleasepool {
                    let (sPreds, _) = target.forwardGreedy([anchor], cache: cache, allPositions: false)
                    let nxtArr = sPreds[0, 0]
                    eval(nxtArr)
                    cache.evalState()
                    let nxt = Int(nxtArr.item(Int32.self))
                    out.append(nxt)
                    anchor = nxt
                }
            }
        }

        Memory.clearCache()
        let dt = max(Date().timeIntervalSince(firstAt), 1e-9)
        r.generatedTokens = out.count
        r.decodeTokensPerSecond = out.count > 1 ? Double(out.count - 1) / dt : 0
        r.rounds = lengths.count
        r.meanTokensPerRound = lengths.isEmpty ? 1 : Double(lengths.reduce(0, +)) / Double(lengths.count)
        r.footprintPeakGB = InklingMemoryInfo.footprintGB().peak
        let states = ["nominal", "fair", "serious", "critical"]
        let idx = ProcessInfo.processInfo.thermalState.rawValue
        r.thermal = (0 ..< states.count).contains(idx) ? states[idx] : "unknown"
        r.tokenIds = out
        return r
    }
}
