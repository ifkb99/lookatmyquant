import Foundation
import MLX
import os

/// Half-warp Apple Silicon Metal kernels and Sylvester/Paley Randomized Hadamard Transform
/// for LookAtMyQuant bit-packed Inkling-2-Mini (`ht1..ht3` 4 KB SRAM, `rtr1..rtr4` 8 KB SRAM, `lm6`/`lm8`).
enum InklingKernels {
    static let hashMultU32: UInt32 = 0x9E37_79B1
    static let hashMultHex = "0x9e3779b1u"

    struct HadamardFactors: @unchecked Sendable {
        let A: MLXArray
        let At: MLXArray
        let B: MLXArray
        let Bt: MLXArray
        let invS: MLXArray
        let aDim: Int
        let bDim: Int
    }

    private struct TrellisKey: Hashable {
        let kind: Int
        let k: Int
        let n: Int
        let g: Int
        let lutEntries: Int
        let hashMult: UInt32
        let tBlk: Int
    }

    private struct LMKey: Hashable {
        let k: Int
        let n: Int
        let tBlk: Int
    }

    private static let factorCache = OSAllocatedUnfairLock(initialState: [Int: HadamardFactors]())
    private static let trellisCache = OSAllocatedUnfairLock(initialState: [TrellisKey: MLXFast.MLXFastKernel]())
    private static let lmCache = OSAllocatedUnfairLock(initialState: [LMKey: MLXFast.MLXFastKernel]())
    private static let metaCache = OSAllocatedUnfairLock(initialState: [[UInt32]: MLXArray]())

    static func metaU32(_ vals: [UInt32]) -> MLXArray {
        if let hit = metaCache.withLock({ $0[vals] }) { return hit }
        let arr = MLXArray(vals)
        eval(arr)
        metaCache.withLock { $0[vals] = arr }
        return arr
    }

    // MARK: - Sylvester / Paley Randomized Hadamard Transform

    private static func isPrime(_ q: Int) -> Bool {
        guard q > 1 else { return false }
        let limit = Int(Double(q).squareRoot())
        if limit >= 2 {
            for d in 2 ... limit where q % d == 0 { return false }
        }
        return true
    }

    private static func sylvester(_ a: Int) -> (rows: Int, flat: [Double]) {
        var size = 1
        var h = [1.0]
        let target = 1 << a
        while size < target {
            let next = size * 2
            var out = [Double](repeating: 0, count: next * next)
            for r in 0 ..< size {
                for c in 0 ..< size {
                    let v = h[r * size + c]
                    out[r * next + c] = v
                    out[r * next + (c + size)] = v
                    out[(r + size) * next + c] = v
                    out[(r + size) * next + (c + size)] = -v
                }
            }
            h = out
            size = next
        }
        return (size, h)
    }

    private static func paley(_ q: Int) -> (rows: Int, flat: [Double]) {
        var squares = Set<Int>()
        for x in 1 ..< q { squares.insert((x * x) % q) }
        var chi = [Double](repeating: 0, count: q)
        for a in 1 ..< q { chi[a] = squares.contains(a) ? 1.0 : -1.0 }

        let n = q + 1
        var s = [Double](repeating: 0, count: n * n)
        for c in 1 ..< n { s[c] = 1.0 }
        for r in 1 ..< n { s[r * n] = -1.0 }
        for r in 0 ..< q {
            for c in 0 ..< q {
                let idx = ((c - r) % q + q) % q
                s[(r + 1) * n + (c + 1)] = chi[idx]
            }
        }
        for i in 0 ..< n { s[i * n + i] += 1.0 }
        return (n, s)
    }

    private static func transpose(_ m: (rows: Int, flat: [Double])) -> [Float] {
        let d = m.rows
        var out = [Float](repeating: 0, count: d * d)
        for r in 0 ..< d {
            for c in 0 ..< d {
                out[c * d + r] = Float(m.flat[r * d + c])
            }
        }
        return out
    }

    static func hadamardFactors(n: Int) -> HadamardFactors {
        if let hit = factorCache.withLock({ $0[n] }) { return hit }
        let maxA = Int(log2(Double(n)))
        for a in stride(from: maxA, through: 0, by: -1) {
            if n % (1 << a) != 0 { continue }
            let p = n / (1 << a)
            if p == 1 || p == 2 || (isPrime(p - 1) && (p - 1) % 4 == 3) {
                let matA: (rows: Int, flat: [Double])
                let matB: (rows: Int, flat: [Double])
                if p == 1 && a > 1 {
                    matA = sylvester(a / 2)
                    matB = sylvester(a - a / 2)
                } else {
                    matA = sylvester(a)
                    if p == 2 {
                        matB = (2, [1.0, 1.0, 1.0, -1.0])
                    } else if p == 1 {
                        matB = (1, [1.0])
                    } else {
                        matB = paley(p - 1)
                    }
                }
                let A = MLXArray(matA.flat.map(Float.init), [matA.rows, matA.rows])
                let At = MLXArray(transpose(matA), [matA.rows, matA.rows])
                let B = MLXArray(matB.flat.map(Float.init), [matB.rows, matB.rows])
                let Bt = MLXArray(transpose(matB), [matB.rows, matB.rows])
                let invS = MLXArray(Float(1.0 / Double(n).squareRoot()))
                eval(A, At, B, Bt, invS)
                let res = HadamardFactors(A: A, At: At, B: B, Bt: Bt, invS: invS, aDim: matA.rows, bDim: matB.rows)
                factorCache.withLock { $0[n] = res }
                return res
            }
        }
        fatalError("No Hadamard construction for n=\(n)")
    }

    static func rhtApplyIn(_ x: MLXArray, signsF32: MLXArray) -> MLXArray {
        let n = x.dim(-1)
        let f = hadamardFactors(n: n)
        let xf = x.asType(.float32) * signsF32
        let y = matmul(matmul(f.A, xf.reshaped(-1, f.aDim, f.bDim)), f.Bt)
        return (y * f.invS).reshaped(x.shape)
    }

    static func rhtApplyOut(_ y: MLXArray, signsOutF32: MLXArray) -> MLXArray {
        let m = y.dim(-1)
        let f = hadamardFactors(n: m)
        let yf = y.asType(.float32).reshaped(-1, f.aDim, f.bDim)
        let z = matmul(matmul(f.At, yf), f.B).reshaped(y.shape)
        return z * (signsOutF32 * f.invS)
    }

    // MARK: - Half-Warp Row-Trellis Kernels (`ht1..ht3`, `rtr1..rtr4`)

    private static func makeHalfwarpTrellisKernel(
        k: Int, n: Int, g: Int, lutEntries: Int, hashMult: UInt32, sg: Int = 16, rps: Int = 4
    ) -> MLXFast.MLXFastKernel {
        let key = TrellisKey(kind: 0, k: k, n: n, g: g, lutEntries: lutEntries, hashMult: hashMult, tBlk: 1)
        if let hit = trellisCache.withLock({ $0[key] }) { return hit }

        let ch = (n % 256 == 0 && 16 % g == 0) ? 16 : 8
        precondition(n % (16 * ch) == 0 && ch % g == 0)
        let iters = n / (16 * ch)
        let wpr = (n * k) / 32
        let mod32 = (ch * k) % 32
        let needOff = mod32 != 0
        let span = (ch - g) * k + 12 + (mod32 == 16 ? 16 : (needOff ? 31 : 0))
        let nw = (span + 31) / 32
        let slots = g == 1 ? 1 : (g == 2 ? 2 : 4)
        let vec = slots == 1 ? "half" : "half\(slots)"
        let log2K = Int(round(log2(Double(lutEntries))))
        let shift = 32 - log2K
        let useHash = hashMult != 0

        let header = "#define RPS \(rps)u\n#define SG \(sg)u\n"
        var L: [String] = []
        L.append("const uint tg = threadgroup_position_in_grid.x;")
        L.append("const uint simd = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;")
        L.append("const uint hw = lane >> 4, hl = lane & 15u;")
        L.append("const uint tid = simd * 32u + lane;")
        L.append("const uint iters = \(iters)u;")
        L.append("const uint wpr = \(wpr)u;")
        L.append("const uint m_rows = meta[0];")
        L.append("const uint n_slots = meta[1];")
        L.append("const uint x_div = meta[2];")
        L.append("const uint ntg = meta[3];")
        L.append("bool any_valid = false;")
        L.append("for (uint s = 0; s < n_slots; s++) {")
        L.append("    if (expert_ids[s] != 0xFFFFFFFFu) { any_valid = true; break; }")
        L.append("}")
        L.append("if (!any_valid) {")
        L.append("    const ulong total = (ulong)n_slots * m_rows;")
        L.append("    const ulong stride = (ulong)ntg * \(sg * 32)u;")
        L.append("    for (ulong i = (ulong)tg * \(sg * 32)u + tid; i < total; i += stride) y[i] = 0.0f;")
        L.append("    return;")
        L.append("}")
        L.append("threadgroup \(vec) tg_lut[\(lutEntries)];")
        if slots == 1 {
            L.append("for (uint idx = tid; idx < \(lutEntries)u; idx += \(sg * 32)u) tg_lut[idx] = lut[idx];")
        } else if slots == 2 {
            L.append("for (uint idx = tid; idx < \(lutEntries)u; idx += \(sg * 32)u) tg_lut[idx] = half2(lut[2u * idx], lut[2u * idx + 1u]);")
        } else {
            L.append("for (uint idx = tid; idx < \(lutEntries)u; idx += \(sg * 32)u) tg_lut[idx] = half4(lut[4u * idx], lut[4u * idx + 1u], lut[4u * idx + 2u], lut[4u * idx + 3u]);")
        }
        L.append("threadgroup_barrier(mem_flags::mem_threadgroup);")
        L.append("const uint blocks_per_slot = (m_rows + RPS - 1u) / RPS;")
        L.append("const uint total_blocks = n_slots * blocks_per_slot;")
        L.append("const uint blocks_per_tg = SG * 2u;")
        L.append("const ulong expert_code_stride = (ulong)m_rows * wpr;")
        L.append("for (uint rb = tg; rb * blocks_per_tg < total_blocks; rb += ntg) {")
        L.append("    const uint gb = rb * blocks_per_tg + simd * 2u + hw;")
        L.append("    if (gb >= total_blocks) continue;")
        L.append("    const uint slot = gb / blocks_per_slot;")
        L.append("    const uint r0 = (gb - slot * blocks_per_slot) * RPS;")
        L.append("    const uint eid = expert_ids[slot];")
        L.append("    if (eid == 0xFFFFFFFFu) {")
        L.append("        if (hl == 0u) {")
        L.append("            #pragma unroll")
        L.append("            for (uint r = 0; r < RPS; r++) {")
        L.append("                if (r0 + r < m_rows) y[(ulong)slot * m_rows + r0 + r] = 0.0f;")
        L.append("            }")
        L.append("        }")
        L.append("        continue;")
        L.append("    }")
        L.append("    const uint x_row = (x_div == 1u) ? slot : (slot / x_div);")
        L.append("    const device float* xs = x + (ulong)x_row * \(n)u;")
        L.append("    const device uint* ecodes = codes + (ulong)eid * expert_code_stride;")
        L.append("    const device half* escales = scales + (ulong)eid * m_rows;")
        L.append("    float acc[RPS];")
        L.append("    for (uint r = 0; r < RPS; r++) acc[r] = 0.0f;")
        L.append("    for (uint it = 0; it < iters; it++) {")
        L.append("        const uint c = hl + 16u * it;")
        L.append("        float xr[\(ch)];")
        for i in 0 ..< ch { L.append("        xr[\(i)] = xs[c * \(ch)u + \(i)u];") }
        L.append("        const uint B = (\(n)u - \(ch)u * (c + 1u)) * \(k)u, w0 = B >> 5;")
        if needOff { L.append("        const uint o = B & 31u;") }
        L.append("        #pragma unroll")
        L.append("        for (uint r = 0; r < RPS; r++) {")
        L.append("            const uint row = min(r0 + r, m_rows - 1u);")
        L.append("            const device uint* p = ecodes + (ulong)row * wpr + w0;")
        L.append("            uint w[\(nw + 1)];")
        for i in 0 ..< nw { L.append("            w[\(i)] = (w0 + \(i)u < wpr) ? p[\(i)] : 0u;") }
        L.append("            w[\(nw)] = 0u;")
        var constOff = !needOff
        if mod32 == 16 {
            L.append("            if (o != 0u) {")
            for i in 0 ..< nw { L.append("                w[\(i)] = (w[\(i)] >> 16u) | (w[\(i + 1)] << 16u);") }
            L.append("            }")
            constOff = true
        }
        L.append("            float a_val = 0.0f;")
        for i in stride(from: 0, to: ch, by: g) {
            let last = i + g - 1
            let bit = (ch - 1 - last) * k
            if !constOff {
                L.append("            { const uint bit = o + \(bit)u, wi = bit >> 5, off = bit & 31u;")
                L.append("              const uint s = ((w[wi] >> off) | (off == 0u ? 0u : (w[wi + 1] << (32u - off)))) & 4095u;")
            } else {
                let wi = bit >> 5, off = bit & 31
                if off + 12 <= 32 {
                    L.append("            { const uint s = extract_bits(w[\(wi)], \(off)u, 12u);")
                } else {
                    let lo = 32 - off
                    L.append("            { const uint s = insert_bits(extract_bits(w[\(wi)], \(off)u, \(lo)u), w[\(wi + 1)], \(lo)u, \(12 - lo)u);")
                }
            }
            if useHash {
                L.append("              const uint idx = (s * \(hashMultHex)) >> \(shift)u;")
            } else {
                L.append("              const uint idx = s;")
            }
            if slots == 1 {
                L.append("              a_val += (float)tg_lut[idx] * xr[\(i)]; }")
            } else {
                L.append("              const \(vec) v = tg_lut[idx];")
                let terms = (0 ..< g).map { "(float)v[\($0)] * xr[\(i + $0)]" }.joined(separator: " + ")
                L.append("              a_val += \(terms); }")
            }
        }
        L.append("            acc[r] += a_val;")
        L.append("        }")
        L.append("    }")
        L.append("    #pragma unroll")
        L.append("    for (uint r = 0; r < RPS; r++) {")
        L.append("        float s = acc[r];")
        L.append("        s += simd_shuffle_xor(s, 8u);")
        L.append("        s += simd_shuffle_xor(s, 4u);")
        L.append("        s += simd_shuffle_xor(s, 2u);")
        L.append("        s += simd_shuffle_xor(s, 1u);")
        L.append("        if (hl == 0u && r0 + r < m_rows) y[(ulong)slot * m_rows + r0 + r] = s * (float)escales[r0 + r];")
        L.append("    }")
        L.append("}")

        let kern = MLXFast.metalKernel(
            name: "hw_tr_k\(k)_n\(n)_g\(g)_E\(lutEntries)_h\(useHash ? 1 : 0)",
            inputNames: ["x", "codes", "scales", "lut", "expert_ids", "meta"],
            outputNames: ["y"],
            source: L.joined(separator: "\n"),
            header: header
        )
        trellisCache.withLock { $0[key] = kern }
        return kern
    }

    private static func makeHalfwarpTrellisDenseBtKernel(
        k: Int, n: Int, g: Int, lutEntries: Int, hashMult: UInt32, tBlk: Int, sg: Int = 16
    ) -> MLXFast.MLXFastKernel {
        let key = TrellisKey(kind: 1, k: k, n: n, g: g, lutEntries: lutEntries, hashMult: hashMult, tBlk: tBlk)
        if let hit = trellisCache.withLock({ $0[key] }) { return hit }

        let ch = (n % 256 == 0 && 16 % g == 0) ? 16 : 8
        precondition(n % (16 * ch) == 0 && ch % g == 0)
        let iters = n / (16 * ch)
        let wpr = (n * k) / 32
        let mod32 = (ch * k) % 32
        let needOff = mod32 != 0
        let span = (ch - g) * k + 12 + (mod32 == 16 ? 16 : (needOff ? 31 : 0))
        let nw = (span + 31) / 32
        let slots = g == 1 ? 1 : (g == 2 ? 2 : 4)
        let vec = slots == 1 ? "half" : "half\(slots)"
        let log2K = Int(round(log2(Double(lutEntries))))
        let shift = 32 - log2K
        let useHash = hashMult != 0

        let header = "#define SG \(sg)u\n#define TBLK \(tBlk)u\n"
        var L: [String] = []
        L.append("const uint tg = threadgroup_position_in_grid.x;")
        L.append("const uint simd = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;")
        L.append("const uint hw = lane >> 4, hl = lane & 15u;")
        L.append("const uint tid = simd * 32u + lane;")
        L.append("const uint iters = \(iters)u;")
        L.append("const uint wpr = \(wpr)u;")
        L.append("const uint m_rows = meta[0];")
        L.append("const uint ntg = meta[1];")
        L.append("threadgroup \(vec) tg_lut[\(lutEntries)];")
        if slots == 1 {
            L.append("for (uint idx = tid; idx < \(lutEntries)u; idx += \(sg * 32)u) tg_lut[idx] = lut[idx];")
        } else if slots == 2 {
            L.append("for (uint idx = tid; idx < \(lutEntries)u; idx += \(sg * 32)u) tg_lut[idx] = half2(lut[2u * idx], lut[2u * idx + 1u]);")
        } else {
            L.append("for (uint idx = tid; idx < \(lutEntries)u; idx += \(sg * 32)u) tg_lut[idx] = half4(lut[4u * idx], lut[4u * idx + 1u], lut[4u * idx + 2u], lut[4u * idx + 3u]);")
        }
        L.append("threadgroup_barrier(mem_flags::mem_threadgroup);")
        L.append("const uint rows_per_tg = SG * 2u;")
        L.append("for (uint rb = tg; rb * rows_per_tg < m_rows; rb += ntg) {")
        L.append("    const uint row = rb * rows_per_tg + simd * 2u + hw;")
        L.append("    if (row >= m_rows) continue;")
        L.append("    float acc[TBLK];")
        L.append("    #pragma unroll")
        L.append("    for (uint t = 0; t < TBLK; t++) acc[t] = 0.0f;")
        L.append("    const device uint* row_codes = codes + (ulong)row * wpr;")
        L.append("    for (uint it = 0; it < iters; it++) {")
        L.append("        const uint c = hl + 16u * it;")
        L.append("        const uint col0 = c * \(ch)u;")
        L.append("        const uint B = (\(n)u - \(ch)u * (c + 1u)) * \(k)u, w0 = B >> 5;")
        if needOff { L.append("        const uint o = B & 31u;") }
        L.append("        const device uint* p = row_codes + w0;")
        L.append("        uint w[\(nw + 1)];")
        for i in 0 ..< nw { L.append("        w[\(i)] = (w0 + \(i)u < wpr) ? p[\(i)] : 0u;") }
        L.append("        w[\(nw)] = 0u;")
        var constOff = !needOff
        if mod32 == 16 {
            L.append("        if (o != 0u) {")
            for i in 0 ..< nw { L.append("            w[\(i)] = (w[\(i)] >> 16u) | (w[\(i + 1)] << 16u);") }
            L.append("        }")
            constOff = true
        }
        for i in stride(from: 0, to: ch, by: g) {
            let last = i + g - 1
            let bit = (ch - 1 - last) * k
            if !constOff {
                L.append("        { const uint bit = o + \(bit)u, wi = bit >> 5, off = bit & 31u;")
                L.append("          const uint s = ((w[wi] >> off) | (off == 0u ? 0u : (w[wi + 1] << (32u - off)))) & 4095u;")
            } else {
                let wi = bit >> 5, off = bit & 31
                if off + 12 <= 32 {
                    L.append("        { const uint s = extract_bits(w[\(wi)], \(off)u, 12u);")
                } else {
                    let lo = 32 - off
                    L.append("        { const uint s = insert_bits(extract_bits(w[\(wi)], \(off)u, \(lo)u), w[\(wi + 1)], \(lo)u, \(12 - lo)u);")
                }
            }
            if useHash {
                L.append("          const uint idx = (s * \(hashMultHex)) >> \(shift)u;")
            } else {
                L.append("          const uint idx = s;")
            }
            if slots == 1 {
                L.append("          const float v0 = (float)tg_lut[idx];")
                L.append("          #pragma unroll")
                L.append("          for (uint t = 0; t < TBLK; t++) acc[t] += v0 * x[(ulong)t * \(n)u + col0 + \(i)u]; }")
            } else {
                L.append("          const \(vec) v = tg_lut[idx];")
                for u in 0 ..< g { L.append("          const float vf\(u) = (float)v[\(u)];") }
                L.append("          #pragma unroll")
                let terms = (0 ..< g).map { "vf\($0) * x[(ulong)t * \(n)u + col0 + \(i + $0)u]" }.joined(separator: " + ")
                L.append("          for (uint t = 0; t < TBLK; t++) acc[t] += \(terms); }")
            }
        }
        L.append("    }")
        L.append("    const float sc = (float)scales[row];")
        L.append("    #pragma unroll")
        L.append("    for (uint t = 0; t < TBLK; t++) {")
        L.append("        float s = acc[t];")
        L.append("        s += simd_shuffle_xor(s, 8u);")
        L.append("        s += simd_shuffle_xor(s, 4u);")
        L.append("        s += simd_shuffle_xor(s, 2u);")
        L.append("        s += simd_shuffle_xor(s, 1u);")
        L.append("        if (hl == 0u) y[(ulong)t * m_rows + row] = s * sc;")
        L.append("    }")
        L.append("}")

        let kern = MLXFast.metalKernel(
            name: "hw_tr_bt\(tBlk)_k\(k)_n\(n)_g\(g)_E\(lutEntries)_h\(useHash ? 1 : 0)",
            inputNames: ["x", "codes", "scales", "lut", "meta"],
            outputNames: ["y"],
            source: L.joined(separator: "\n"),
            header: header
        )
        trellisCache.withLock { $0[key] = kern }
        return kern
    }

    private static func makeHalfwarpTrellisMoEGroupedKernel(
        k: Int, n: Int, g: Int, lutEntries: Int, hashMult: UInt32, sg: Int = 16
    ) -> MLXFast.MLXFastKernel {
        let key = TrellisKey(kind: 2, k: k, n: n, g: g, lutEntries: lutEntries, hashMult: hashMult, tBlk: 0)
        if let hit = trellisCache.withLock({ $0[key] }) { return hit }

        let ch = (n % 256 == 0 && 16 % g == 0) ? 16 : 8
        precondition(n % (16 * ch) == 0 && ch % g == 0)
        let iters = n / (16 * ch)
        let wpr = (n * k) / 32
        let mod32 = (ch * k) % 32
        let needOff = mod32 != 0
        let span = (ch - g) * k + 12 + (mod32 == 16 ? 16 : (needOff ? 31 : 0))
        let nw = (span + 31) / 32
        let slots = g == 1 ? 1 : (g == 2 ? 2 : 4)
        let vec = slots == 1 ? "half" : "half\(slots)"
        let log2K = Int(round(log2(Double(lutEntries))))
        let shift = 32 - log2K
        let useHash = hashMult != 0

        let header = "#define SG \(sg)u\n"
        var L: [String] = []
        L.append("const uint tg = threadgroup_position_in_grid.x;")
        L.append("const uint simd = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;")
        L.append("const uint hw = lane >> 4, hl = lane & 15u;")
        L.append("const uint tid = simd * 32u + lane;")
        L.append("const uint iters = \(iters)u;")
        L.append("const uint wpr = \(wpr)u;")
        L.append("const uint m_rows = meta[0];")
        L.append("const uint n_slots = meta[1];")
        L.append("const uint x_div = meta[2];")
        L.append("const uint ntg = meta[3];")
        L.append("const uint n_experts = meta[4];")

        L.append("threadgroup uint tg_eids[64];")
        L.append("threadgroup uint tg_e_cnt[128];")
        L.append("threadgroup uint tg_e_p0[128];")
        L.append("threadgroup uint tg_e_p1[128];")
        L.append("threadgroup uint tg_u_eid[128];")
        L.append("threadgroup uint tg_u_slots[128];")
        L.append("threadgroup uint tg_u_cnt[128];")
        L.append("threadgroup uint tg_n_active;")
        L.append("if (tid < n_slots) tg_eids[tid] = expert_ids[tid];")
        L.append("threadgroup_barrier(mem_flags::mem_threadgroup);")

        L.append("for (uint s = 0; s < n_slots; s++) {")
        L.append("    if (tg_eids[s] == 0xFFFFFFFFu) {")
        L.append("        for (uint r = tg * \(sg * 32)u + tid; r < m_rows; r += ntg * \(sg * 32)u) y[(ulong)s * m_rows + r] = 0.0f;")
        L.append("    }")
        L.append("}")

        L.append("if (tid < n_experts) {")
        L.append("    uint p0 = 0u, p1 = 0u, cnt = 0u;")
        L.append("    for (uint s = 0; s < n_slots; s++) {")
        L.append("        if (tg_eids[s] == tid && cnt < 8u) {")
        L.append("            if (cnt < 4u) p0 |= (s << (cnt * 8u));")
        L.append("            else p1 |= (s << ((cnt - 4u) * 8u));")
        L.append("            cnt++;")
        L.append("        }")
        L.append("    }")
        L.append("    tg_e_cnt[tid] = cnt; tg_e_p0[tid] = p0; tg_e_p1[tid] = p1;")
        L.append("}")
        L.append("threadgroup_barrier(mem_flags::mem_threadgroup);")
        L.append("if (tid == 0u) {")
        L.append("    uint n_act = 0u;")
        L.append("    for (uint e = 0; e < n_experts; e++) {")
        L.append("        uint c = tg_e_cnt[e];")
        L.append("        if (c == 0u) continue;")
        L.append("        if (c <= 4u) {")
        L.append("            tg_u_eid[n_act] = e; tg_u_slots[n_act] = tg_e_p0[e]; tg_u_cnt[n_act] = c; n_act++;")
        L.append("        } else {")
        L.append("            tg_u_eid[n_act] = e; tg_u_slots[n_act] = tg_e_p0[e]; tg_u_cnt[n_act] = 4u; n_act++;")
        L.append("            tg_u_eid[n_act] = e; tg_u_slots[n_act] = tg_e_p1[e]; tg_u_cnt[n_act] = c - 4u; n_act++;")
        L.append("        }")
        L.append("    }")
        L.append("    tg_n_active = n_act;")
        L.append("}")
        L.append("threadgroup_barrier(mem_flags::mem_threadgroup);")
        L.append("const uint n_active = tg_n_active;")
        L.append("if (n_active == 0u) return;")

        L.append("threadgroup \(vec) tg_lut[\(lutEntries)];")
        if slots == 1 {
            L.append("for (uint idx = tid; idx < \(lutEntries)u; idx += \(sg * 32)u) tg_lut[idx] = lut[idx];")
        } else if slots == 2 {
            L.append("for (uint idx = tid; idx < \(lutEntries)u; idx += \(sg * 32)u) tg_lut[idx] = half2(lut[2u * idx], lut[2u * idx + 1u]);")
        } else {
            L.append("for (uint idx = tid; idx < \(lutEntries)u; idx += \(sg * 32)u) tg_lut[idx] = half4(lut[4u * idx], lut[4u * idx + 1u], lut[4u * idx + 2u], lut[4u * idx + 3u]);")
        }
        L.append("threadgroup_barrier(mem_flags::mem_threadgroup);")

        L.append("const uint total_rows = n_active * m_rows;")
        L.append("const uint rows_per_tg = SG * 2u;")
        L.append("const ulong expert_code_stride = (ulong)m_rows * wpr;")
        L.append("for (uint rb = tg; rb * rows_per_tg < total_rows; rb += ntg) {")
        L.append("    const uint g_row = rb * rows_per_tg + simd * 2u + hw;")
        L.append("    if (g_row >= total_rows) continue;")
        L.append("    const uint u = g_row / m_rows;")
        L.append("    const uint row = g_row - u * m_rows;")
        L.append("    const uint eid = tg_u_eid[u];")
        L.append("    const uint cnt = tg_u_cnt[u];")
        L.append("    const uint packed = tg_u_slots[u];")
        L.append("    const device uint* row_codes = codes + (ulong)eid * expert_code_stride + (ulong)row * wpr;")
        L.append("    const float sc = (float)scales[(ulong)eid * m_rows + row];")

        func emitBody(_ cVal: Int) {
            for b in 0 ..< cVal {
                L.append("        const uint s\(b) = (packed >> \(b * 8)u) & 0xFFu;")
                L.append("        const device float* x\(b) = x + (ulong)((x_div == 1u) ? s\(b) : (s\(b) / x_div)) * \(n)u;")
                L.append("        float a\(b) = 0.0f;")
            }
            L.append("        for (uint it = 0; it < iters; it++) {")
            L.append("            const uint c = hl + 16u * it;")
            L.append("            const uint col0 = c * \(ch)u;")
            L.append("            const uint B = (\(n)u - \(ch)u * (c + 1u)) * \(k)u, w0 = B >> 5;")
            if needOff { L.append("            const uint o = B & 31u;") }
            L.append("            const device uint* p = row_codes + w0;")
            L.append("            uint w[\(nw + 1)];")
            for i in 0 ..< nw { L.append("            w[\(i)] = (w0 + \(i)u < wpr) ? p[\(i)] : 0u;") }
            L.append("            w[\(nw)] = 0u;")
            var constOff = !needOff
            if mod32 == 16 {
                L.append("            if (o != 0u) {")
                for i in 0 ..< nw { L.append("                w[\(i)] = (w[\(i)] >> 16u) | (w[\(i + 1)] << 16u);") }
                L.append("            }")
                constOff = true
            }
            for i in stride(from: 0, to: ch, by: g) {
                let last = i + g - 1
                let bit = (ch - 1 - last) * k
                if !constOff {
                    L.append("            { const uint bit = o + \(bit)u, wi = bit >> 5, off = bit & 31u;")
                    L.append("              const uint s = ((w[wi] >> off) | (off == 0u ? 0u : (w[wi + 1] << (32u - off)))) & 4095u;")
                } else {
                    let wi = bit >> 5, off = bit & 31
                    if off + 12 <= 32 {
                        L.append("            { const uint s = extract_bits(w[\(wi)], \(off)u, 12u);")
                    } else {
                        let lo = 32 - off
                        L.append("            { const uint s = insert_bits(extract_bits(w[\(wi)], \(off)u, \(lo)u), w[\(wi + 1)], \(lo)u, \(12 - lo)u);")
                    }
                }
                if useHash {
                    L.append("              const uint idx = (s * \(hashMultHex)) >> \(shift)u;")
                } else {
                    L.append("              const uint idx = s;")
                }
                if slots == 1 {
                    L.append("              const float v0 = (float)tg_lut[idx];")
                    for b in 0 ..< cVal { L.append("              a\(b) += v0 * x\(b)[col0 + \(i)u];") }
                    L.append("            }")
                } else {
                    L.append("              const \(vec) v = tg_lut[idx];")
                    for u in 0 ..< g { L.append("              const float vf\(u) = (float)v[\(u)];") }
                    for b in 0 ..< cVal {
                        let tb = (0 ..< g).map { "vf\($0) * x\(b)[col0 + \(i + $0)u]" }.joined(separator: " + ")
                        L.append("              a\(b) += \(tb);")
                    }
                    L.append("            }")
                }
            }
            L.append("        }")
            for b in 0 ..< cVal {
                L.append("        a\(b) += simd_shuffle_xor(a\(b), 8u); a\(b) += simd_shuffle_xor(a\(b), 4u); a\(b) += simd_shuffle_xor(a\(b), 2u); a\(b) += simd_shuffle_xor(a\(b), 1u);")
                L.append("        if (hl == 0u) y[(ulong)s\(b) * m_rows + row] = a\(b) * sc;")
            }
        }

        L.append("    if (cnt == 1u) {")
        emitBody(1)
        L.append("    } else if (cnt == 2u) {")
        emitBody(2)
        L.append("    } else if (cnt == 3u) {")
        emitBody(3)
        L.append("    } else {")
        emitBody(4)
        L.append("    }")
        L.append("}")

        let kern = MLXFast.metalKernel(
            name: "hw_moe_grp_k\(k)_n\(n)_g\(g)_E\(lutEntries)_h\(useHash ? 1 : 0)",
            inputNames: ["x", "codes", "scales", "lut", "expert_ids", "meta"],
            outputNames: ["y"],
            source: L.joined(separator: "\n"),
            header: header
        )
        trellisCache.withLock { $0[key] = kern }
        return kern
    }

    private static func makeHalfwarpTrellisMoEGroupedRGKernel(
        k: Int, n: Int, g: Int, lutEntries: Int, hashMult: UInt32, sg: Int = 16
    ) -> MLXFast.MLXFastKernel {
        let key = TrellisKey(kind: 3, k: k, n: n, g: g, lutEntries: lutEntries, hashMult: hashMult, tBlk: 0)
        if let hit = trellisCache.withLock({ $0[key] }) { return hit }

        let ch = (n % 256 == 0 && 16 % g == 0) ? 16 : 8
        precondition(n % (16 * ch) == 0 && ch % g == 0)
        let iters = n / (16 * ch)
        let wpr = (n * k) / 32
        let mod32 = (ch * k) % 32
        let needOff = mod32 != 0
        let span = (ch - g) * k + 12 + (mod32 == 16 ? 16 : (needOff ? 31 : 0))
        let nw = (span + 31) / 32
        let slots = g == 1 ? 1 : (g == 2 ? 2 : 4)
        let vec = slots == 1 ? "half" : "half\(slots)"
        let log2K = Int(round(log2(Double(lutEntries))))
        let shift = 32 - log2K
        let useHash = hashMult != 0

        let header = "#define SG \(sg)u\n"
        var L: [String] = []
        L.append("const uint tg = threadgroup_position_in_grid.x;")
        L.append("const uint simd = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;")
        L.append("const uint hw = lane >> 4, hl = lane & 15u;")
        L.append("const uint tid = simd * 32u + lane;")
        L.append("const uint iters = \(iters)u;")
        L.append("const uint wpr = \(wpr)u;")
        L.append("const uint m_full = meta[0];")
        L.append("const uint rg_rows = meta[1];")
        L.append("const uint n_rg = meta[2];")
        L.append("const uint n_slots = meta[3];")
        L.append("const uint x_div = meta[4];")
        L.append("const uint ntg = meta[5];")
        L.append("const uint n_experts = meta[6];")
        L.append("const uint target_fid = meta[7];")

        L.append("threadgroup uint tg_eids[64];")
        L.append("threadgroup uint tg_e_cnt[128];")
        L.append("threadgroup uint tg_e_p0[128];")
        L.append("threadgroup uint tg_e_p1[128];")
        L.append("threadgroup uint tg_u_eid[128];")
        L.append("threadgroup uint tg_u_slots[128];")
        L.append("threadgroup uint tg_u_cnt[128];")
        L.append("threadgroup uint tg_n_active;")
        L.append("if (tid < n_slots) tg_eids[tid] = expert_ids[tid];")
        L.append("threadgroup_barrier(mem_flags::mem_threadgroup);")

        L.append("if (tid < n_experts) {")
        L.append("    uint p0 = 0u, p1 = 0u, cnt = 0u;")
        L.append("    for (uint s = 0; s < n_slots; s++) {")
        L.append("        if (tg_eids[s] == tid && cnt < 8u) {")
        L.append("            if (cnt < 4u) p0 |= (s << (cnt * 8u));")
        L.append("            else p1 |= (s << ((cnt - 4u) * 8u));")
        L.append("            cnt++;")
        L.append("        }")
        L.append("    }")
        L.append("    tg_e_cnt[tid] = cnt; tg_e_p0[tid] = p0; tg_e_p1[tid] = p1;")
        L.append("}")
        L.append("threadgroup_barrier(mem_flags::mem_threadgroup);")
        L.append("if (tid == 0u) {")
        L.append("    uint n_act = 0u;")
        L.append("    for (uint e = 0; e < n_experts; e++) {")
        L.append("        uint c = tg_e_cnt[e];")
        L.append("        if (c == 0u) continue;")
        L.append("        if (c <= 4u) {")
        L.append("            tg_u_eid[n_act] = e; tg_u_slots[n_act] = tg_e_p0[e]; tg_u_cnt[n_act] = c; n_act++;")
        L.append("        } else {")
        L.append("            tg_u_eid[n_act] = e; tg_u_slots[n_act] = tg_e_p0[e]; tg_u_cnt[n_act] = 4u; n_act++;")
        L.append("            tg_u_eid[n_act] = e; tg_u_slots[n_act] = tg_e_p1[e]; tg_u_cnt[n_act] = c - 4u; n_act++;")
        L.append("        }")
        L.append("    }")
        L.append("    tg_n_active = n_act;")
        L.append("}")
        L.append("threadgroup_barrier(mem_flags::mem_threadgroup);")
        L.append("const uint n_active = tg_n_active;")
        L.append("if (n_active == 0u) return;")

        L.append("threadgroup \(vec) tg_lut[\(lutEntries)];")
        if slots == 1 {
            L.append("for (uint idx = tid; idx < \(lutEntries)u; idx += \(sg * 32)u) tg_lut[idx] = lut[idx];")
        } else if slots == 2 {
            L.append("for (uint idx = tid; idx < \(lutEntries)u; idx += \(sg * 32)u) tg_lut[idx] = half2(lut[2u * idx], lut[2u * idx + 1u]);")
        } else {
            L.append("for (uint idx = tid; idx < \(lutEntries)u; idx += \(sg * 32)u) tg_lut[idx] = half4(lut[4u * idx], lut[4u * idx + 1u], lut[4u * idx + 2u], lut[4u * idx + 3u]);")
        }
        L.append("threadgroup_barrier(mem_flags::mem_threadgroup);")

        L.append("const uint total_rows = n_active * m_full;")
        L.append("const uint rows_per_tg = SG * 2u;")
        L.append("for (uint rb = tg; rb * rows_per_tg < total_rows; rb += ntg) {")
        L.append("    const uint g_row = rb * rows_per_tg + simd * 2u + hw;")
        L.append("    if (g_row >= total_rows) continue;")
        L.append("    const uint u = g_row / m_full;")
        L.append("    const uint full_row = g_row - u * m_full;")
        L.append("    const uint rg = full_row / rg_rows;")
        L.append("    const uint r_loc = full_row - rg * rg_rows;")
        L.append("    const uint eid = tg_u_eid[u];")
        L.append("    const uint cnt = tg_u_cnt[u];")
        L.append("    const uint packed = tg_u_slots[u];")
        L.append("    const uint rg_idx = eid * n_rg + rg;")
        L.append("    if ((uint)rg_fid[rg_idx] != target_fid) {")
        L.append("        if (hl == 0u) {")
        L.append("            for (uint b = 0; b < cnt; b++) {")
        L.append("                const uint sb = (packed >> (b * 8u)) & 0xFFu;")
        L.append("                y[(ulong)sb * m_full + full_row] = 0.0f;")
        L.append("            }")
        L.append("        }")
        L.append("        continue;")
        L.append("    }")
        L.append("    const uint slab_idx = rg_loc[rg_idx];")
        L.append("    const ulong slab_row = (ulong)slab_idx * rg_rows + r_loc;")
        L.append("    const device uint* row_codes = codes + slab_row * wpr;")
        L.append("    const float sc = (float)scales[slab_row];")

        func emitBody(_ cVal: Int) {
            for b in 0 ..< cVal {
                L.append("        const uint s\(b) = (packed >> \(b * 8)u) & 0xFFu;")
                L.append("        const device float* x\(b) = x + (ulong)((x_div == 1u) ? s\(b) : (s\(b) / x_div)) * \(n)u;")
                L.append("        float a\(b) = 0.0f;")
            }
            L.append("        for (uint it = 0; it < iters; it++) {")
            L.append("            const uint c = hl + 16u * it;")
            L.append("            const uint col0 = c * \(ch)u;")
            L.append("            const uint B = (\(n)u - \(ch)u * (c + 1u)) * \(k)u, w0 = B >> 5;")
            if needOff { L.append("            const uint o = B & 31u;") }
            L.append("            const device uint* p = row_codes + w0;")
            L.append("            uint w[\(nw + 1)];")
            for i in 0 ..< nw { L.append("            w[\(i)] = (w0 + \(i)u < wpr) ? p[\(i)] : 0u;") }
            L.append("            w[\(nw)] = 0u;")
            var constOff = !needOff
            if mod32 == 16 {
                L.append("            if (o != 0u) {")
                for i in 0 ..< nw { L.append("                w[\(i)] = (w[\(i)] >> 16u) | (w[\(i + 1)] << 16u);") }
                L.append("            }")
                constOff = true
            }
            for i in stride(from: 0, to: ch, by: g) {
                let last = i + g - 1
                let bit = (ch - 1 - last) * k
                if !constOff {
                    L.append("            { const uint bit = o + \(bit)u, wi = bit >> 5, off = bit & 31u;")
                    L.append("              const uint s = ((w[wi] >> off) | (off == 0u ? 0u : (w[wi + 1] << (32u - off)))) & 4095u;")
                } else {
                    let wi = bit >> 5, off = bit & 31
                    if off + 12 <= 32 {
                        L.append("            { const uint s = extract_bits(w[\(wi)], \(off)u, 12u);")
                    } else {
                        let lo = 32 - off
                        L.append("            { const uint s = insert_bits(extract_bits(w[\(wi)], \(off)u, \(lo)u), w[\(wi + 1)], \(lo)u, \(12 - lo)u);")
                    }
                }
                if useHash {
                    L.append("              const uint idx = (s * \(hashMultHex)) >> \(shift)u;")
                } else {
                    L.append("              const uint idx = s;")
                }
                if slots == 1 {
                    L.append("              const float v0 = (float)tg_lut[idx];")
                    for b in 0 ..< cVal { L.append("              a\(b) += v0 * x\(b)[col0 + \(i)u];") }
                    L.append("            }")
                } else {
                    L.append("              const \(vec) v = tg_lut[idx];")
                    for u in 0 ..< g { L.append("              const float vf\(u) = (float)v[\(u)];") }
                    for b in 0 ..< cVal {
                        let tb = (0 ..< g).map { "vf\($0) * x\(b)[col0 + \(i + $0)u]" }.joined(separator: " + ")
                        L.append("              a\(b) += \(tb);")
                    }
                    L.append("            }")
                }
            }
            L.append("        }")
            for b in 0 ..< cVal {
                L.append("        a\(b) += simd_shuffle_xor(a\(b), 8u); a\(b) += simd_shuffle_xor(a\(b), 4u); a\(b) += simd_shuffle_xor(a\(b), 2u); a\(b) += simd_shuffle_xor(a\(b), 1u);")
                L.append("        if (hl == 0u) y[(ulong)s\(b) * m_full + full_row] = a\(b) * sc;")
            }
        }

        L.append("    if (cnt == 1u) {")
        emitBody(1)
        L.append("    } else if (cnt == 2u) {")
        emitBody(2)
        L.append("    } else if (cnt == 3u) {")
        emitBody(3)
        L.append("    } else {")
        emitBody(4)
        L.append("    }")
        L.append("}")

        let kern = MLXFast.metalKernel(
            name: "hw_moe_grp_rg_k\(k)_n\(n)_g\(g)_E\(lutEntries)_h\(useHash ? 1 : 0)",
            inputNames: ["x", "codes", "scales", "lut", "expert_ids", "rg_fid", "rg_loc", "meta"],
            outputNames: ["y"],
            source: L.joined(separator: "\n"),
            header: header
        )
        trellisCache.withLock { $0[key] = kern }
        return kern
    }

    static func trellisMatvec(
        xRot: MLXArray, codes: MLXArray, scalesF16: MLXArray, lutF16: MLXArray, expertIds: MLXArray,
        m: Int, n: Int, k: Int, g: Int, lutEntries: Int, hashMult: UInt32,
        xDiv: Int = 1, tgCount: Int = 64
    ) -> MLXArray {
        let nSlots = expertIds.dim(0)
        let blocksPerSlot = (m + 3) / 4
        let totalBlocks = nSlots * blocksPerSlot
        let ntg = max(1, min(tgCount, (totalBlocks + 31) / 32))
        let kern = makeHalfwarpTrellisKernel(k: k, n: n, g: g, lutEntries: lutEntries, hashMult: hashMult)
        let meta = metaU32([UInt32(m), UInt32(nSlots), UInt32(xDiv), UInt32(ntg)])
        let out = kern(
            [xRot.reshaped(-1), codes.reshaped(-1), scalesF16.reshaped(-1), lutF16.reshaped(-1), expertIds, meta],
            grid: (ntg * 16 * 32, 1, 1),
            threadGroup: (16 * 32, 1, 1),
            outputShapes: [[nSlots * m]],
            outputDTypes: [.float32]
        )[0]
        return out.reshaped(nSlots, m)
    }

    static func trellisDenseMatmul(
        xRot: MLXArray, codes: MLXArray, scalesF16: MLXArray, lutF16: MLXArray,
        m: Int, n: Int, k: Int, g: Int, lutEntries: Int, hashMult: UInt32, tgCount: Int = 64
    ) -> MLXArray {
        let x2 = xRot.reshaped(-1, n)
        let T = x2.dim(0)
        let zeroEid = metaU32([0])
        if T == 1 {
            return trellisMatvec(
                xRot: x2, codes: codes, scalesF16: scalesF16, lutF16: lutF16, expertIds: zeroEid,
                m: m, n: n, k: k, g: g, lutEntries: lutEntries, hashMult: hashMult, xDiv: 1, tgCount: tgCount
            )
        }
        var parts: [MLXArray] = []
        let cFlat = codes.reshaped(-1)
        let sFlat = scalesF16.reshaped(-1)
        let lFlat = lutF16.reshaped(-1)
        let ntg = max(1, min(tgCount, (m + 31) / 32))
        let meta = metaU32([UInt32(m), UInt32(ntg)])
        var t0 = 0
        while t0 < T {
            let tb = min(8, T - t0)
            if tb == 1 {
                parts.append(trellisMatvec(
                    xRot: x2[t0 ..< (t0 + 1)], codes: codes, scalesF16: scalesF16, lutF16: lutF16, expertIds: zeroEid,
                    m: m, n: n, k: k, g: g, lutEntries: lutEntries, hashMult: hashMult, xDiv: 1, tgCount: tgCount
                ))
            } else {
                let kern = makeHalfwarpTrellisDenseBtKernel(k: k, n: n, g: g, lutEntries: lutEntries, hashMult: hashMult, tBlk: tb)
                let out = kern(
                    [x2[t0 ..< (t0 + tb)].reshaped(-1), cFlat, sFlat, lFlat, meta],
                    grid: (ntg * 16 * 32, 1, 1),
                    threadGroup: (16 * 32, 1, 1),
                    outputShapes: [[tb * m]],
                    outputDTypes: [.float32]
                )[0]
                parts.append(out.reshaped(tb, m))
            }
            t0 += 8
        }
        return parts.count == 1 ? parts[0] : concatenated(parts, axis: 0)
    }

    static func trellisMoEGrouped(
        xRot: MLXArray, codes: MLXArray, scalesF16: MLXArray, lutF16: MLXArray, expertIds: MLXArray,
        m: Int, n: Int, k: Int, g: Int, lutEntries: Int, hashMult: UInt32,
        xDiv: Int = 1, tgCount: Int = 64
    ) -> MLXArray {
        let nSlots = expertIds.dim(0)
        let nExperts = codes.dim(0)
        if nSlots > 64 || nExperts > 128 {
            return trellisMatvec(
                xRot: xRot, codes: codes, scalesF16: scalesF16, lutF16: lutF16, expertIds: expertIds,
                m: m, n: n, k: k, g: g, lutEntries: lutEntries, hashMult: hashMult, xDiv: xDiv, tgCount: tgCount
            )
        }
        let kern = makeHalfwarpTrellisMoEGroupedKernel(k: k, n: n, g: g, lutEntries: lutEntries, hashMult: hashMult)
        let meta = metaU32([UInt32(m), UInt32(nSlots), UInt32(xDiv), UInt32(tgCount), UInt32(nExperts)])
        let out = kern(
            [xRot.reshaped(-1), codes.reshaped(-1), scalesF16.reshaped(-1), lutF16.reshaped(-1), expertIds, meta],
            grid: (tgCount * 16 * 32, 1, 1),
            threadGroup: (16 * 32, 1, 1),
            outputShapes: [[nSlots * m]],
            outputDTypes: [.float32]
        )[0]
        return out.reshaped(nSlots, m)
    }

    static func trellisMoEGroupedRG(
        xRot: MLXArray, codes: MLXArray, scalesF16: MLXArray, lutF16: MLXArray,
        expertIdsU32: MLXArray, rgFid: MLXArray, rgLoc: MLXArray, targetFid: Int32,
        mFull: Int, rgRows: Int, nRg: Int, n: Int,
        k: Int, g: Int, lutEntries: Int, hashMult: UInt32,
        xDiv: Int = 1, tgCount: Int = 64
    ) -> MLXArray {
        let nSlots = expertIdsU32.dim(0)
        let nExperts = rgFid.dim(0)
        let kern = makeHalfwarpTrellisMoEGroupedRGKernel(k: k, n: n, g: g, lutEntries: lutEntries, hashMult: hashMult)
        let meta = metaU32([
            UInt32(mFull), UInt32(rgRows), UInt32(nRg), UInt32(nSlots),
            UInt32(xDiv), UInt32(tgCount), UInt32(nExperts), UInt32(bitPattern: targetFid),
        ])
        let out = kern(
            [
                xRot.reshaped(-1), codes.reshaped(-1), scalesF16.reshaped(-1), lutF16.reshaped(-1),
                expertIdsU32, rgFid.reshaped(-1), rgLoc.reshaped(-1), meta,
            ],
            grid: (tgCount * 16 * 32, 1, 1),
            threadGroup: (16 * 32, 1, 1),
            outputShapes: [[nSlots * mFull]],
            outputDTypes: [.float32]
        )[0]
        return out.reshaped(nSlots, mFull)
    }

    // MARK: - Half-Warp Lloyd-Max (`lm6` / `lm8`) Kernels

    private static func makeHalfwarpLMKernel(k: Int, n: Int, sg: Int = 16, rps: Int = 4) -> MLXFast.MLXFastKernel {
        let key = LMKey(k: k, n: n, tBlk: 1)
        if let hit = lmCache.withLock({ $0[key] }) { return hit }
        precondition((k == 6 || k == 8) && n % 64 == 0)
        let ch = n % 256 == 0 ? 16 : 8
        let iters = n / (16 * ch)
        let bpr = (n * k) / 8
        let nLevels = 1 << k

        let header = "#define RPS \(rps)u\n#define SG \(sg)u\n"
        var L: [String] = []
        L.append("const uint tg = threadgroup_position_in_grid.x;")
        L.append("const uint simd = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;")
        L.append("const uint hw = lane >> 4, hl = lane & 15u;")
        L.append("const uint tid = simd * 32u + lane;")
        L.append("const uint iters = \(iters)u;")
        L.append("const uint bpr = \(bpr)u;")
        L.append("const uint m_rows = meta[0];")
        L.append("const uint n_slots = meta[1];")
        L.append("const uint ntg = meta[2];")
        L.append("threadgroup float tg_lut[\(nLevels)];")
        L.append("for (uint idx = tid; idx < \(nLevels)u; idx += \(sg * 32)u) tg_lut[idx] = levels[idx];")
        L.append("threadgroup_barrier(mem_flags::mem_threadgroup);")
        L.append("const uint blocks_per_slot = (m_rows + RPS - 1u) / RPS;")
        L.append("const uint total_blocks = n_slots * blocks_per_slot;")
        L.append("const uint blocks_per_tg = SG * 2u;")
        L.append("for (uint rb = tg; rb * blocks_per_tg < total_blocks; rb += ntg) {")
        L.append("    const uint gb = rb * blocks_per_tg + simd * 2u + hw;")
        L.append("    if (gb >= total_blocks) continue;")
        L.append("    const uint slot = gb / blocks_per_slot;")
        L.append("    const uint r0 = (gb - slot * blocks_per_slot) * RPS;")
        L.append("    const device float* xs = x + (ulong)slot * \(n)u;")
        L.append("    float acc[RPS];")
        L.append("    for (uint r = 0; r < RPS; r++) acc[r] = 0.0f;")
        L.append("    for (uint it = 0; it < iters; it++) {")
        L.append("        const uint c = hl + 16u * it;")
        L.append("        float xr[\(ch)];")
        for i in 0 ..< ch { L.append("        xr[\(i)] = xs[c * \(ch)u + \(i)u];") }
        L.append("        const uint byte_off = (c * \(ch)u * \(k)u) >> 3;")
        L.append("        #pragma unroll")
        L.append("        for (uint r = 0; r < RPS; r++) {")
        L.append("            const uint row = min(r0 + r, m_rows - 1u);")
        L.append("            const device uchar* p = codes + (ulong)row * bpr + byte_off;")
        L.append("            float a_val = 0.0f;")
        if k == 8 {
            for i in stride(from: 0, to: ch, by: 4) {
                L.append("            a_val += tg_lut[p[\(i)]] * xr[\(i)] + tg_lut[p[\(i + 1)]] * xr[\(i + 1)] + tg_lut[p[\(i + 2)]] * xr[\(i + 2)] + tg_lut[p[\(i + 3)]] * xr[\(i + 3)];")
            }
        } else {
            for g4 in stride(from: 0, to: ch, by: 4) {
                let bo = (g4 / 4) * 3
                L.append("            { const uint v = (uint)p[\(bo)] | ((uint)p[\(bo + 1)] << 8) | ((uint)p[\(bo + 2)] << 16);")
                L.append("              a_val += tg_lut[v & 63u] * xr[\(g4)] + tg_lut[(v >> 6) & 63u] * xr[\(g4 + 1)] + tg_lut[(v >> 12) & 63u] * xr[\(g4 + 2)] + tg_lut[(v >> 18) & 63u] * xr[\(g4 + 3)]; }")
            }
        }
        L.append("            acc[r] += a_val;")
        L.append("        }")
        L.append("    }")
        L.append("    #pragma unroll")
        L.append("    for (uint r = 0; r < RPS; r++) {")
        L.append("        float s = acc[r];")
        L.append("        s += simd_shuffle_xor(s, 8u);")
        L.append("        s += simd_shuffle_xor(s, 4u);")
        L.append("        s += simd_shuffle_xor(s, 2u);")
        L.append("        s += simd_shuffle_xor(s, 1u);")
        L.append("        if (hl == 0u && r0 + r < m_rows) y[(ulong)slot * m_rows + r0 + r] = s * (float)scales[r0 + r];")
        L.append("    }")
        L.append("}")

        let kern = MLXFast.metalKernel(
            name: "hw_lm_k\(k)_n\(n)",
            inputNames: ["x", "codes", "scales", "levels", "meta"],
            outputNames: ["y"],
            source: L.joined(separator: "\n"),
            header: header
        )
        lmCache.withLock { $0[key] = kern }
        return kern
    }

    private static func makeHalfwarpLMDenseBtKernel(k: Int, n: Int, tBlk: Int, sg: Int = 16) -> MLXFast.MLXFastKernel {
        let key = LMKey(k: k, n: n, tBlk: tBlk)
        if let hit = lmCache.withLock({ $0[key] }) { return hit }
        precondition((k == 6 || k == 8) && n % 64 == 0)
        let ch = n % 256 == 0 ? 16 : 8
        let iters = n / (16 * ch)
        let bpr = (n * k) / 8
        let nLevels = 1 << k

        let header = "#define SG \(sg)u\n#define TBLK \(tBlk)u\n"
        var L: [String] = []
        L.append("const uint tg = threadgroup_position_in_grid.x;")
        L.append("const uint simd = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;")
        L.append("const uint hw = lane >> 4, hl = lane & 15u;")
        L.append("const uint tid = simd * 32u + lane;")
        L.append("const uint iters = \(iters)u;")
        L.append("const uint bpr = \(bpr)u;")
        L.append("const uint m_rows = meta[0];")
        L.append("const uint ntg = meta[1];")
        L.append("threadgroup float tg_lut[\(nLevels)];")
        L.append("for (uint idx = tid; idx < \(nLevels)u; idx += \(sg * 32)u) tg_lut[idx] = levels[idx];")
        L.append("threadgroup_barrier(mem_flags::mem_threadgroup);")
        L.append("const uint rows_per_tg = SG * 2u;")
        L.append("for (uint rb = tg; rb * rows_per_tg < m_rows; rb += ntg) {")
        L.append("    const uint row = rb * rows_per_tg + simd * 2u + hw;")
        L.append("    if (row >= m_rows) continue;")
        L.append("    float acc[TBLK];")
        L.append("    #pragma unroll")
        L.append("    for (uint t = 0; t < TBLK; t++) acc[t] = 0.0f;")
        L.append("    const device uchar* row_codes = codes + (ulong)row * bpr;")
        L.append("    for (uint it = 0; it < iters; it++) {")
        L.append("        const uint c = hl + 16u * it;")
        L.append("        const uint col0 = c * \(ch)u;")
        L.append("        const device uchar* p = row_codes + ((c * \(ch)u * \(k)u) >> 3);")
        if k == 8 {
            for i in stride(from: 0, to: ch, by: 4) {
                L.append("        { const float w0 = tg_lut[p[\(i)]], w1 = tg_lut[p[\(i + 1)]], w2 = tg_lut[p[\(i + 2)]], w3 = tg_lut[p[\(i + 3)]];")
                L.append("          #pragma unroll")
                L.append("          for (uint t = 0; t < TBLK; t++) { const device float* xt = x + (ulong)t * \(n)u + col0 + \(i)u; acc[t] += w0 * xt[0] + w1 * xt[1] + w2 * xt[2] + w3 * xt[3]; } }")
            }
        } else {
            for g4 in stride(from: 0, to: ch, by: 4) {
                let bo = (g4 / 4) * 3
                L.append("        { const uint v = (uint)p[\(bo)] | ((uint)p[\(bo + 1)] << 8) | ((uint)p[\(bo + 2)] << 16);")
                L.append("          const float w0 = tg_lut[v & 63u], w1 = tg_lut[(v >> 6) & 63u], w2 = tg_lut[(v >> 12) & 63u], w3 = tg_lut[(v >> 18) & 63u];")
                L.append("          #pragma unroll")
                L.append("          for (uint t = 0; t < TBLK; t++) { const device float* xt = x + (ulong)t * \(n)u + col0 + \(g4)u; acc[t] += w0 * xt[0] + w1 * xt[1] + w2 * xt[2] + w3 * xt[3]; } }")
            }
        }
        L.append("    }")
        L.append("    const float sc = (float)scales[row];")
        L.append("    #pragma unroll")
        L.append("    for (uint t = 0; t < TBLK; t++) {")
        L.append("        float s = acc[t];")
        L.append("        s += simd_shuffle_xor(s, 8u);")
        L.append("        s += simd_shuffle_xor(s, 4u);")
        L.append("        s += simd_shuffle_xor(s, 2u);")
        L.append("        s += simd_shuffle_xor(s, 1u);")
        L.append("        if (hl == 0u) y[(ulong)t * m_rows + row] = s * sc;")
        L.append("    }")
        L.append("}")

        let kern = MLXFast.metalKernel(
            name: "hw_lm_bt\(tBlk)_k\(k)_n\(n)",
            inputNames: ["x", "codes", "scales", "levels", "meta"],
            outputNames: ["y"],
            source: L.joined(separator: "\n"),
            header: header
        )
        lmCache.withLock { $0[key] = kern }
        return kern
    }

    static func lmMatvec(
        xRot: MLXArray, codesU8: MLXArray, scalesF16: MLXArray, levelsF32: MLXArray,
        m: Int, n: Int, k: Int, tgCount: Int = 64
    ) -> MLXArray {
        let x2 = xRot.reshaped(-1, n)
        let nSlots = x2.dim(0)
        let blocksPerSlot = (m + 3) / 4
        let totalBlocks = nSlots * blocksPerSlot
        let ntg = max(1, min(tgCount, (totalBlocks + 31) / 32))
        let kern = makeHalfwarpLMKernel(k: k, n: n)
        let meta = metaU32([UInt32(m), UInt32(nSlots), UInt32(ntg)])
        let out = kern(
            [x2.reshaped(-1), codesU8.reshaped(-1), scalesF16.reshaped(-1), levelsF32.reshaped(-1), meta],
            grid: (ntg * 16 * 32, 1, 1),
            threadGroup: (16 * 32, 1, 1),
            outputShapes: [[nSlots * m]],
            outputDTypes: [.float32]
        )[0]
        return out.reshaped(nSlots, m)
    }

    static func lmDenseMatmul(
        xRot: MLXArray, codesU8: MLXArray, scalesF16: MLXArray, levelsF32: MLXArray,
        m: Int, n: Int, k: Int, tgCount: Int = 64
    ) -> MLXArray {
        let x2 = xRot.reshaped(-1, n)
        let T = x2.dim(0)
        if T == 1 {
            return lmMatvec(xRot: x2, codesU8: codesU8, scalesF16: scalesF16, levelsF32: levelsF32, m: m, n: n, k: k, tgCount: tgCount)
        }
        var parts: [MLXArray] = []
        let cFlat = codesU8.reshaped(-1)
        let sFlat = scalesF16.reshaped(-1)
        let lFlat = levelsF32.reshaped(-1)
        let ntg = max(1, min(tgCount, (m + 31) / 32))
        let meta = metaU32([UInt32(m), UInt32(ntg)])
        var t0 = 0
        while t0 < T {
            let tb = min(8, T - t0)
            if tb == 1 {
                parts.append(lmMatvec(
                    xRot: x2[t0 ..< (t0 + 1)], codesU8: codesU8, scalesF16: scalesF16, levelsF32: levelsF32,
                    m: m, n: n, k: k, tgCount: tgCount
                ))
            } else {
                let kern = makeHalfwarpLMDenseBtKernel(k: k, n: n, tBlk: tb)
                let out = kern(
                    [x2[t0 ..< (t0 + tb)].reshaped(-1), cFlat, sFlat, lFlat, meta],
                    grid: (ntg * 16 * 32, 1, 1),
                    threadGroup: (16 * 32, 1, 1),
                    outputShapes: [[tb * m]],
                    outputDTypes: [.float32]
                )[0]
                parts.append(out.reshaped(tb, m))
            }
            t0 += 8
        }
        return parts.count == 1 ? parts[0] : concatenated(parts, axis: 0)
    }

    // MARK: - Half-Warp Native NVFP4 MoE Kernel (4-bit E2M1 codes, an E4M3 scale per 16 weights, a float32 scale per expert)

    private static let nvfp4Cache = OSAllocatedUnfairLock(initialState: [Int: MLXFast.MLXFastKernel]())

    /// The Mac runtime's `make_halfwarp_nvfp4_kernel` (runtime_mlx/inkling/kernels.py). It reads the unrotated input.
    private static func makeHalfwarpNvfp4Kernel(n: Int, sg: Int = 16, rps: Int = 4) -> MLXFast.MLXFastKernel {
        if let hit = nvfp4Cache.withLock({ $0[n] }) { return hit }
        precondition(n % 128 == 0)
        let iters = n / 128
        let wpr = n / 8    // uint32 words a row, eight 4-bit codes a word
        let spr = n / 16   // E4M3 block scales a row

        let header = "#define RPS \(rps)u\n#define SG \(sg)u\n"
        var L: [String] = []
        L.append("const uint tg = threadgroup_position_in_grid.x;")
        L.append("const uint simd = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;")
        L.append("const uint hw = lane >> 4, hl = lane & 15u;")
        L.append("const uint tid = simd * 32u + lane;")
        L.append("const uint m_rows = meta[0];")
        L.append("const uint n_slots = meta[1];")
        L.append("const uint x_div = meta[2];")
        L.append("const uint ntg = meta[3];")
        L.append("if (n_slots == 0u) return;")
        L.append("threadgroup float tg_e2m1[16];")
        L.append("threadgroup float tg_e4m3[256];")
        L.append("if (tid < 16u) tg_e2m1[tid] = e2m1_lut[tid];")
        L.append("for (uint idx = tid; idx < 256u; idx += \(sg * 32)u) tg_e4m3[idx] = e4m3_lut[idx];")
        L.append("threadgroup_barrier(mem_flags::mem_threadgroup);")
        L.append("const uint blocks_per_slot = (m_rows + RPS - 1u) / RPS;")
        L.append("const uint total_blocks = n_slots * blocks_per_slot;")
        L.append("const uint blocks_per_tg = SG * 2u;")
        L.append("const ulong expert_code_stride = (ulong)m_rows * \(wpr)u;")
        L.append("const ulong expert_scale_stride = (ulong)m_rows * \(spr)u;")
        L.append("for (uint rb = tg; rb * blocks_per_tg < total_blocks; rb += ntg) {")
        L.append("    const uint gb = rb * blocks_per_tg + simd * 2u + hw;")
        L.append("    if (gb >= total_blocks) continue;")
        L.append("    const uint slot = gb / blocks_per_slot;")
        L.append("    const uint r0 = (gb - slot * blocks_per_slot) * RPS;")
        L.append("    const uint eid = expert_ids[slot];")
        L.append("    if (eid == 0xFFFFFFFFu) {")
        L.append("        if (hl == 0u) {")
        L.append("            #pragma unroll")
        L.append("            for (uint r = 0; r < RPS; r++) {")
        L.append("                if (r0 + r < m_rows) y[(ulong)slot * m_rows + r0 + r] = 0.0f;")
        L.append("            }")
        L.append("        }")
        L.append("        continue;")
        L.append("    }")
        L.append("    const uint x_row = (x_div == 1u) ? slot : (slot / x_div);")
        L.append("    const device float* xs = x + (ulong)x_row * \(n)u;")
        L.append("    const device uint* ecodes = codes + (ulong)eid * expert_code_stride;")
        L.append("    const device uchar* escales = scales + (ulong)eid * expert_scale_stride;")
        L.append("    const float eouter = outer[eid];")
        L.append("    float acc[RPS];")
        L.append("    for (uint r = 0; r < RPS; r++) acc[r] = 0.0f;")
        L.append("    for (uint it = 0; it < \(iters)u; it++) {")
        L.append("        const uint c = hl + 16u * it;")
        L.append("        const uint sc_idx = c >> 1;")
        L.append("        float xr[8];")
        for j in 0 ..< 8 { L.append("        xr[\(j)] = xs[c * 8u + \(j)u];") }
        L.append("        #pragma unroll")
        L.append("        for (uint r = 0; r < RPS; r++) {")
        L.append("            const uint row = min(r0 + r, m_rows - 1u);")
        L.append("            const uint pk = ecodes[(ulong)row * \(wpr)u + c];")
        L.append("            const float bsc = tg_e4m3[escales[(ulong)row * \(spr)u + sc_idx]];")
        let terms = (0 ..< 8).map { "tg_e2m1[(pk >> \(4 * $0)u) & 15u] * xr[\($0)]" }.joined(separator: " + ")
        L.append("            acc[r] += (\(terms)) * bsc;")
        L.append("        }")
        L.append("    }")
        L.append("    #pragma unroll")
        L.append("    for (uint r = 0; r < RPS; r++) {")
        L.append("        float s = acc[r];")
        L.append("        s += simd_shuffle_xor(s, 8u);")
        L.append("        s += simd_shuffle_xor(s, 4u);")
        L.append("        s += simd_shuffle_xor(s, 2u);")
        L.append("        s += simd_shuffle_xor(s, 1u);")
        L.append("        if (hl == 0u && r0 + r < m_rows) y[(ulong)slot * m_rows + r0 + r] = s * eouter;")
        L.append("    }")
        L.append("}")

        let kern = MLXFast.metalKernel(
            name: "hw_nvfp4_n\(n)",
            inputNames: ["x", "codes", "scales", "outer", "e2m1_lut", "e4m3_lut", "expert_ids", "meta"],
            outputNames: ["y"],
            source: L.joined(separator: "\n"),
            header: header
        )
        nvfp4Cache.withLock { $0[n] = kern }
        return kern
    }

    /// Native NVFP4 expert matvec on unrotated `x`; returns float32 `[nSlots, m]`. A slot whose id is `UInt32.max` is zero.
    static func nvfp4Matvec(
        x: MLXArray, codesU32: MLXArray, scalesU8: MLXArray, outerF32: MLXArray, e2m1F32: MLXArray, e4m3F32: MLXArray,
        expertIds: MLXArray, m: Int, n: Int, xDiv: Int = 1, tgCount: Int = 64
    ) -> MLXArray {
        let nSlots = expertIds.dim(0)
        let totalBlocks = nSlots * ((m + 3) / 4)
        let ntg = max(1, min(tgCount, (totalBlocks + 31) / 32))
        let kern = makeHalfwarpNvfp4Kernel(n: n)
        let meta = metaU32([UInt32(m), UInt32(nSlots), UInt32(xDiv), UInt32(ntg)])
        let out = kern(
            [x.asType(.float32).reshaped(-1), codesU32.reshaped(-1), scalesU8.reshaped(-1), outerF32.reshaped(-1),
             e2m1F32.reshaped(-1), e4m3F32.reshaped(-1), expertIds, meta],
            grid: (ntg * 16 * 32, 1, 1),
            threadGroup: (16 * 32, 1, 1),
            outputShapes: [[nSlots * m]],
            outputDTypes: [.float32]
        )[0]
        return out.reshaped(nSlots, m)
    }
}
