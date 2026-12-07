"""SpecEvolve-optimized Apple Silicon Metal 4 / MPP kernels for Inkling-2-Mini.

Evolved on Apple M5 Max (`applegpu_g17s`, Metal 4 `mpp::tensor_ops::matmul2d`) using
`SpecEvolve` with a parallel shared population pool (`gpt-6.2-astra` + `gemini-4-neon`):
  1. `dense_stage_matmul_evolved`: Matrix-aligned unified 8 KB TG-SRAM LUT union +
     adaptive Split-K Metal 4 MPP + vectorized decode/unpack (`1.09x` T=1 LM head,
     `1.42x–2.55x` T=9..24, `1.23x–1.47x` multi-matrix prefill without FP16 W materialization).
  2. `plan_unified_moe_evolved` & `unified_moe_forward_evolved`: Single-launch 128-thread
     bucket-129 parallel planner (sentinel-safe, zero output memset) + nibble-pair NVFP4
     SRAM LUT + `uint4` paired loads + `rtr4` TG-SRAM staging + single-barrier ping-pong
     double-buffered Metal 4 MPP prefill (`1.08x–1.14x` T=1, `1.11x–1.27x` verify, `1.37x–1.45x`
     5.4GB prefill, `1.07x` 12.8GB prefill).
  3. `swiglu_rht_1152_evolved`: Register-only WHT-16 (zero SRAM round-trip) + 3-way column-split
     decode + direct FP16 `simdgroup_store` + Metal 4 MPP (`K=80` padded, `uint4` coalesced writes;
     `1.10x–1.25x` across all slot counts `n_slots=8..4096`).
  4. `rht_out_3072_fast`, `rht_out_384_fast`, `rht_out_2304_1d_fast`: Single-launch coalesced
     inverse RHT kernels (`7e-7` accuracy vs FP64, `1.4x–2.6x` faster than unfused `rht_apply_out`).
"""

from __future__ import annotations

from functools import lru_cache

import mlx.core as mx

from .kernels import hadamard_factors_mx

# =============================================================================
# 1. Evolved DenseStage (Campaign 1 Winner: g04_02_neon, crossing g03_00_astra)
# =============================================================================

_DS_LUT = {
    0: "ht1",
    1: "ht2",
    2: "ht3",
    3: "rtr1_g3",
    4: "rtr2_g2",
    5: "rtr3_g2",
    6: "rtr4",
}
_DS_SIZE = {0: 2048, 1: 2048, 2: 2048, 6: 4096, 10: 64, 11: 256}


@lru_cache(maxsize=128)
def _ds_meta(width: int, nm: int, tokens: int) -> mx.array:
    return mx.array([width, nm, tokens], dtype=mx.uint32)


def _ds_decode(f: int, n: int) -> str:
    src = [
        f"""
    inline Chunk unpack{f}(device const uint *p, uint c,
                           threadgroup const half *tab,
                           device const half *pairtab) {{
        Chunk v;
    """
    ]
    if f == 11:
        src.append("uint4 a=uint4(*(device const packed_uint4*)(p+4*c));")
        for q in range(4):
            terms = [f"tab[(a[{q}]>>{8 * i})&255u]" for i in range(4)]
            src.append(f"v.q[{q}]=half4({','.join(terms)});")
    else:
        if f == 10:
            src.append("uint a0=p[3*c],a1=p[3*c+1],a2=p[3*c+2];")
        else:
            k = f + 1 if f < 3 else f - 2
            src.append(f"uint b=({n}u-16u*(c+1u))*{k}u,h=b>>5;")
            bits = 16 * k + 12 - k
            nw = (bits + (16 if k & 1 else 0) + 31) // 32
            for j in range(nw):
                read = f"p[h+{j}u]"
                if 32 * (j + 1) > 16 * k:
                    read = f"h+{j}u<{n * k // 32}u?{read}:0u"
                src.append(f"uint w{j}={read};")
            for j in range((bits + 31) // 32):
                value = f"w{j}"
                if k & 1:
                    shifted = f"(w{j}>>16)"
                    if j + 1 < nw:
                        shifted += f"|(w{j + 1}<<16)"
                    value = f"(b&16u)?({shifted}):w{j}"
                src.append(f"uint a{j}={value};")

        def field(off: int, size: int) -> str:
            j, s = divmod(off, 32)
            expr = f"(a{j}>>{s})"
            if s + size > 32:
                expr = f"({expr}|(a{j + 1}<<{32 - s}))"
            return f"({expr}&{(1 << size) - 1}u)"

        if f == 3:
            vals = []
            for i in range(0, 16, 3):
                g = min(3, 16 - i)
                ix = field(16 - i - g, 11 + g)
                src.append(f"half4 h{i}=((device const half4*)pairtab)[{ix}];")
                vals.extend(f"h{i}[{3 - g + t}]" for t in range(g))
            for q in range(4):
                src.append(f"v.q[{q}]=half4({','.join(vals[4 * q : 4 * q + 4])});")
        else:
            for q in range(4):
                i = q * 4
                if f < 2:
                    ix = field((12 - i) * k, 12)
                    value = f"((threadgroup const half4*)tab)[({ix}*0x9E3779B1u)>>23]"
                elif f < 6:
                    values = []
                    for j in (i, i + 2):
                        if f == 2:
                            ix = field((14 - j) * k, 12)
                            values.append(
                                f"((threadgroup const half2*)tab)[({ix}*0x9E3779B1u)>>22]"
                            )
                        else:
                            ix = field((14 - j) * k, 12 + k)
                            values.append(f"((device const half2*)pairtab)[{ix}]")
                    value = "half4(" + ",".join(values) + ")"
                else:
                    fields = [
                        field(j * 6, 6) if f == 10 else field((15 - j) * 4, 12)
                        for j in range(i, i + 4)
                    ]
                    value = "half4(" + ",".join(f"tab[{a}]" for a in fields) + ")"
                src.append(f"v.q[{q}]={value};")
    return "\n".join(src + ["return v;", "}"])


def _ds_vector(f: int, n: int, t: int, m: int, lanes: int, rps: int) -> str:
    lut = f"lut{f}" if 3 <= f <= 5 else "levels"
    red = "\n".join(
        f"v+=simd_shuffle_xor(v,{1 << i}u);"
        for i in range(lanes.bit_length() - 2, -1, -1)
    )
    return f"""
    for(uint rb=block;rb<nb;rb+=workers) {{
        uint row0=rb*{m}u+(tid/{lanes}u)*{rps}u;
        uint sub=tid%{lanes}u;
        float4 acc[{rps}][{t}]={{}};
        for(uint c=sub;c<{n // 16}u;c+={lanes}u) {{
            float4 xx[{t}][4];
            #pragma unroll
            for(uint u=0;u<{t}u;++u) {{
                device const half4* xp=(device const half4*)(xin+u*{n}u+16*c);
                #pragma unroll
                for(uint j=0;j<4;++j) xx[u][j]=float4(xp[j]);
            }}
            #pragma unroll
            for(uint r=0;r<{rps}u;++r) {{
                uint row=min(row0+r,rows-1u);
                Chunk w=unpack{f}(code+ulong(row)*wpr,c,tab,{lut});
                #pragma unroll
                for(uint j=0;j<4;++j) {{
                    float4 ww=float4(w.q[j]);
                    #pragma unroll
                    for(uint u=0;u<{t}u;++u)
                        acc[r][u]=fma(ww,xx[u][j],acc[r][u]);
                }}
            }}
        }}
        #pragma unroll
        for(uint r=0;r<{rps}u;++r) {{
            #pragma unroll
            for(uint u=0;u<{t}u;++u) {{
                float4 a=acc[r][u];
                float v=(a.x+a.y)+(a.z+a.w);
                {red}
                if(sub==0 && row0+r<rows)
                    y[ulong(u)*width+out0+row0+r]=v*float(scale[row0+r]);
            }}
        }}
    }}
    """


def _ds_unpack_body(f: int, n: int) -> str:
    lut = f"lut{f}" if 3 <= f <= 5 else "levels"
    return f"""
    uint row=block*16u+(tid>>4);
    if(row<rows) {{
        half s=scale[row];
        for(uint c=tid&15u;c<{n // 16}u;c+=16u) {{
            Chunk w=unpack{f}(code+ulong(row)*wpr,c,tab,{lut});
            device half4* dst=(device half4*)(y+ulong(row)*{n}u+c*16u);
            #pragma unroll
            for(uint q=0;q<4;++q) dst[q]=w.q[q]*s;
        }}
    }}
    """


def _ds_tiles(m: int, t: int, k: int, sg: int) -> str:
    return f"""
    threadgroup half4 ws[{m * k // 4}],xs[{t * k // 4}];
    constexpr auto desc=matmul2d_descriptor({m},{t},{k},false,true,false,
                            matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc,execution_simdgroups<{sg}>> op;
    using EW=metal::extents<int,{k},{m}>;
    using EX=metal::extents<int,{k},{t}>;
    auto wt=metal::tensor<threadgroup half,EW,metal::tensor_inline>(
        (threadgroup half*)ws,EW());
    auto xt=metal::tensor<threadgroup half,EX,metal::tensor_inline>(
        (threadgroup half*)xs,EX());
    auto dst=op.get_destination_cooperative_tensor<decltype(wt),decltype(xt),float>();
    #pragma unroll
    for(uint16_t i=0;i<dst.get_capacity();++i)
        if(dst.is_valid_element(i)) dst[i]=0.f;
    uint t0=threadgroup_position_in_grid.y*{t}u,base=block*{m}u;
    """


def _ds_matrix(f: int, n: int, m: int, t: int, k: int, sg: int, splits: int) -> str:
    lut = f"lut{f}" if 3 <= f <= 5 else "levels"
    steps = n // k
    return f"""
    for(uint s=part*{steps}u/{splits}u;s<(part+1u)*{steps}u/{splits}u;++s) {{
        #pragma unroll
        for(uint j=tid;j<{m * k // 16}u;j+={32 * sg}u) {{
            uint row=min(base+j/{k // 16}u,rows-1u);
            Chunk w=unpack{f}(code+ulong(row)*wpr,s*{k // 16}u+j%{k // 16}u,tab,{lut});
            #pragma unroll
            for(uint q=0;q<4;++q) ws[4*j+q]=w.q[q];
        }}
        #pragma unroll
        for(uint j=tid;j<{t * k // 4}u;j+={32 * sg}u) {{
            uint u=t0+j/{k // 4}u;
            xs[j]=u<tokens ? *(device const half4*)(xin+ulong(u)*{n}u+
                     s*{k}u+4*(j%{k // 4}u)) : half4(0.0h);
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(wt,xt,dst);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}
    """


@lru_cache(maxsize=96)
def _ds_kernel(
    mode: str,
    n: int,
    fs: tuple[int, ...],
    m: int,
    t: int,
    k: int,
    sg: int,
    lanes: int,
    rps: int,
    limit: int,
    splits: int,
):
    cap = max(4, max(_DS_SIZE.get(f, 0) for f in fs))
    assert 2 * (cap + (m + t) * k) <= 32768
    header = ""
    if mode == "mpp":
        header = (
            "#include <metal_tensor>\n"
            "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n"
            "using namespace mpp::tensor_ops;\n"
        )
    header += "struct Chunk { half4 q[4]; };\n"
    header += "\n".join(_ds_decode(f, n) for f in fs)
    worker = f"min(nb,{limit}u)" if limit else "nb"
    src = f"""
    uint tid=thread_position_in_threadgroup.x,block=threadgroup_position_in_grid.x;
    uint part=threadgroup_position_in_grid.z;
    uint width=meta[0],nm=meta[1],tokens=meta[2];
    uint mi=0,nb=0,workers=0;
    for(;mi<nm;++mi) {{
        nb=(dims[8*mi+1]+{m - 1}u)/{m}u;
        workers={worker};
        if(block<workers) break;
        block-=workers;
    }}
    if(mi==nm) return;
    device const uint *d=dims+8*mi,*code=codes+d[3];
    device const half *scale=scales+d[4],*xin=x+ulong(d[7])*tokens*{n}u;
    uint fid=d[0],rows=d[1],wpr=d[2],out0=d[6];
    threadgroup half4 table4[{cap // 4}];
    threadgroup half *tab=(threadgroup half*)table4;
    """
    staged = [f for f in fs if f in _DS_SIZE]
    if staged:
        src += "switch(fid){\n"
        for f in staged:
            if f < 7:
                copy = (
                    f"for(uint j=tid;j<{_DS_SIZE[f] // 4}u;j+={32 * sg}u)"
                    f" table4[j]=((device const half4*)lut{f})[j];"
                )
            else:
                copy = (
                    f"for(uint j=tid;j<{_DS_SIZE[f]}u;j+={32 * sg}u)"
                    " tab[j]=levels[d[5]+j];"
                )
            src += f"case {f}: {copy} break;\n"
        src += "}\nthreadgroup_barrier(mem_flags::mem_threadgroup);\n"
    if mode == "mpp":
        src += _ds_tiles(m, t, k, sg)
    src += "switch(fid){\n"
    for f in fs:
        if mode == "mpp":
            body = _ds_matrix(f, n, m, t, k, sg, splits)
        elif mode == "unpack":
            body = _ds_unpack_body(f, n)
        else:
            body = _ds_vector(f, n, t, m, lanes, rps)
        src += f"case {f}: {{\n{body}\nbreak; }}\n"
    src += "}\n"
    if mode == "mpp":
        src += """
        #pragma unroll
        for(uint16_t i=0;i<dst.get_capacity();++i) {
            if(dst.is_valid_element(i)) {
                auto p=dst.get_multidimensional_index(i);
                uint u=t0+uint(p[0]),r=base+uint(p[1]);
                if(u<tokens && r<rows)
                    y[(ulong(part)*tokens+u)*width+out0+r]=dst[i]*float(scale[r]);
            }
        }
        """
    tag = "_".join(map(str, fs))
    return mx.fast.metal_kernel(
        name=(
            f"ink_se_ds_{mode}_n{n}_f{tag}_m{m}_t{t}_k{k}_s{sg}"
            f"_l{lanes}_r{rps}_p{limit}_z{splits}"
        ),
        input_names=["x", "codes", "scales", "levels", "dims", "meta"]
        + [f"lut{f}" for f in fs if f < 7],
        output_names=["y"],
        source=src,
        header=header,
    )


def dense_stage_matmul_evolved(
    x_rot_f16: mx.array,
    codes: mx.array,
    scales: mx.array,
    levels: mx.array,
    dims: mx.array,
    slices: tuple[tuple[int, int], ...],
    fids: tuple[int, ...],
    n: int,
    total_out: int,
    T: int,
    fast_luts: dict[str, mx.array],
) -> mx.array:
    """SpecEvolve M5 Metal 4 DenseStage matmul (`T==1`, `T>=9`, and large LM head `T>=5`)."""
    fs = tuple(sorted(set(fids)))
    if T == 0 or total_out == 0:
        return mx.zeros((T, total_out), dtype=mx.float32)

    large = total_out >= 32768
    limit = 0
    splits = 1
    cap = max(4, max(_DS_SIZE.get(f, 0) for f in fs))

    if (
        T >= 128
        and len(slices) == 1
        and slices[0] == (0, total_out)
        and total_out <= 16384
    ):
        mode = "unpack"
        sg, m, t, k, lanes, rps = 8, 16, 1, 0, 0, 0
    elif T <= 4:
        mode = "dot"
        sg = 4 if large else 2
        lanes = 8 if large and T == 1 else 16
        rps = 4 if large and T == 1 else (2 if T == 1 or large else 1)
        m, t, k = sg * 32 // lanes * rps, T, 0
        if large:
            limit = 640
    else:
        mode = "mpp"
        lanes = rps = 0
        t = 8 if T <= 8 else 16 if T <= 16 else 32 if T <= 64 else 64
        m = 128 if T >= 128 else 64
        sg = 8 if m == 128 else 4
        if m == 128:
            k = 64 if 2 * (cap + (m + t) * 64) <= 32768 else 32
        else:
            k = 64 if 2 * (cap + (m + t) * 64) <= 16384 else 32

    counts = [(hi - lo + m - 1) // m for lo, hi in slices]
    blocks = sum(min(c, limit) if limit else c for c in counts)
    ty = (T + t - 1) // t if mode == "mpp" else 1
    if mode == "mpp" and not large:
        groups = blocks * ty
        bound = 8 if T <= 16 else 4
        while (
            splits < bound
            and groups * splits < 240
            and total_out * T * (2 * splits) <= 4 * 1024 * 1024
            and (n // k) % (splits * 2) == 0
        ):
            splits *= 2

    run = _ds_kernel(mode, n, fs, m, t, k, sg, lanes, rps, limit, splits)
    if mode == "unpack":
        shape = (total_out, n)
        dtype = mx.float16
    else:
        shape = (T, total_out) if splits == 1 else (splits, T, total_out)
        dtype = mx.float32

    y = run(
        inputs=[
            x_rot_f16.reshape(-1),
            codes,
            scales,
            levels,
            dims,
            _ds_meta(total_out, len(slices), T),
        ]
        + [fast_luts[_DS_LUT[f]] for f in fs if f < 7],
        grid=(blocks * 32 * sg, ty, splits),
        threadgroup=(32 * sg, 1, 1),
        output_shapes=[shape],
        output_dtypes=[dtype],
    )[0]
    if mode == "unpack":
        return (x_rot_f16.reshape(T, n) @ y.T).astype(mx.float32)
    return y if splits == 1 else mx.sum(y, axis=0)


# =============================================================================
# 2. Evolved UnifiedMoESide (Campaign 2 Synthesis: g06_01_astra + g06_00_neon)
# =============================================================================

_MOE_BITS = (1, 2, 3, 1, 2, 3, 4, 4)
_MOE_GROUP = ("ht1", "ht2", "ht3", "rtr1_g3", "rtr2_g2", "rtr3_g2", "rtr4")
_MOE_BASE = ("ht1", "ht2", "ht3", "rtr1", "rtr2", "rtr3", "rtr4")
_MOE_MPP = """
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
"""
_MOE_NV_HELPER = """
inline half4 nvbyte4(uint a,threadgroup const half2* p){
    return half4(p[a&255u],p[(a>>8)&255u]);
}
"""


@lru_cache(maxsize=128)
def _moe_size(n: int) -> mx.array:
    return mx.array([n], dtype=mx.uint32)


@lru_cache(maxsize=8)
def _moe_plan_kernel(v: int):
    """Single-launch 128-thread parallel bucket-129 planner (bucket 128 owns sentinel slots -> zero output memset)."""
    src = f"""
    uint i=thread_position_in_threadgroup.x;
    uint sg=simdgroup_index_in_threadgroup, lane=thread_index_in_simdgroup;
    threadgroup atomic_uint h[129];
    threadgroup uint sums[4], starts[129];
    atomic_store_explicit(h+i,0u,memory_order_relaxed);
    if(!i) atomic_store_explicit(h+128,0u,memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint s=i;s<num[0];s+=128u)
        atomic_fetch_add_explicit(h+min(ids[s],128u),1u,memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint c=atomic_load_explicit(h+i,memory_order_relaxed);
    uint u=(c+{v - 1}u)/{v}u;
    uint b=simd_prefix_exclusive_sum(u), z=simd_sum(u);
    if(!lane) sums[sg]=z;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint j=0;j<sg;++j) b+=sums[j];
    starts[i]=b*{v}u;
    atomic_store_explicit(h+i,0u,memory_order_relaxed);
    for(uint j=0;j<u;++j)
        desc[1u+b+j]=i|(min(c-j*{v}u,{v}u)<<8);
    if(i==127u){{
        uint tail=b+u;
        uint bad=atomic_load_explicit(h+128,memory_order_relaxed);
        uint nu=(bad+{v - 1}u)/{v}u;
        desc[0]=tail+nu;
        starts[128]=tail*{v}u;
        atomic_store_explicit(h+128,0u,memory_order_relaxed);
        for(uint j=0;j<nu;++j)
            desc[1u+tail+j]=128u|(min(bad-j*{v}u,{v}u)<<8);
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint s=i;s<num[0];s+=128u){{
        uint e=min(ids[s],128u);
        uint p=atomic_fetch_add_explicit(h+e,1u,memory_order_relaxed);
        order[starts[e]+p]=s;
    }}
    """
    return mx.fast.metal_kernel(
        name=f"ink_se_moe_plan129_v{v}",
        input_names=["ids", "num"],
        output_names=["desc", "order"],
        source=src,
    )


def plan_unified_moe_evolved(
    eids_flat: mx.array,
) -> tuple[mx.array, mx.array, int, int] | None:
    """Build a format-agnostic MoE work plan `(desc, order, cap, v)` reusable across BOTH `gu` and `dn`."""
    ns = int(eids_flat.size)
    if ns <= 8:
        return None
    v = 4 if ns <= 256 else 32
    cap = min(ns, (ns + 129 * (v - 1)) // v)
    eids_u32 = (
        eids_flat if eids_flat.dtype == mx.uint32 else eids_flat.astype(mx.uint32)
    )
    desc, order = _moe_plan_kernel(v)(
        inputs=[eids_u32.reshape(-1), _moe_size(ns)],
        grid=(128, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(cap + 1,), (cap * v,)],
        output_dtypes=[mx.uint32, mx.uint32],
    )
    return desc, order, cap, v


def unified_moe_can_use_evolved(
    m_rows: int, n_cols: int, n_rg: int, x_div: int, n_slots: int
) -> bool:
    if (
        n_slots <= 0
        or m_rows <= 0
        or n_cols <= 0
        or (n_cols % 32) != 0
        or (m_rows % n_rg) != 0
    ):
        return False
    v = 1 if n_slots <= 8 else (4 if n_slots <= 256 else 32)
    nt = 256 if (n_rg > 1 and v != 32 and (v == 1 or x_div == 8)) else 128
    lpr = 16 if (v == 1 and n_cols == 2304) else 8
    mt = 64 if v == 32 else (nt // lpr) * 4
    return ((m_rows // n_rg) % mt) == 0


def _moe_decoder(f: int, n: int, staged: bool) -> str:
    sig = (
        f"inline void unpack{f}(device const uint* row,uint c,"
        "device const half* dt,threadgroup const half* lt,"
        "thread half4* w){\n"
    )
    if f == 7:
        return (
            _MOE_NV_HELPER
            + sig
            + """
        uint2 ab=((device const uint2*)row)[c];
        threadgroup const half2* p=(threadgroup const half2*)lt;
        w[0]=nvbyte4(ab.x,p); w[1]=nvbyte4(ab.x>>16,p);
        w[2]=nvbyte4(ab.y,p); w[3]=nvbyte4(ab.y>>16,p);
        }
        """
        )
    k = _MOE_BITS[f]
    nw = n * k // 32
    g = 1 if staged and f >= 3 else (4, 4, 2, 3, 2, 2, 1)[f]
    addr, table = ("threadgroup", "lt") if staged else ("device", "dt")
    s = [sig, f"uint bit=({n // 16 - 1}u-c)*{16 * k}u, j=bit>>5;"]
    top = (15 * k + 11 + (16 if k & 1 else 0)) // 32
    for i in range(top + 1):
        expr = "row[j]" if not i else f"(j+{i}u<{nw}u?row[j+{i}u]:0u)"
        s.append(f"uint a{i}={expr};")
    if k & 1:
        s.append("if(bit&16u){")
        for i in range(top + 1):
            high = f"|(a{i + 1}<<16)" if i < top else ""
            s.append(f"a{i}=(a{i}>>16){high};")
        s.append("}")
    vals = []
    for i in range(0, 16, g):
        take = min(g, 16 - i)
        a, sh = divmod((16 - i - take) * k, 32)
        width = 12 if f < 3 else 12 + (take - 1) * k
        ix = f"(a{a}>>{sh})"
        if sh + width > 32:
            ix = f"({ix}|(a{a + 1}<<{32 - sh}))"
        ix = f"({ix}&{(1 << width) - 1}u)"
        if f < 3:
            ix = f"(({ix}*0x9E3779B1u)>>{22 if f == 2 else 23})"
        if g == 1:
            vals.append(f"{table}[{ix}]")
        else:
            ty = f"half{4 if g == 3 else g}"
            s.append(f"{ty} p{i}=(({addr} const {ty}*){table})[{ix}];")
            vals.extend(f"p{i}[{j}]" for j in range(g - take, g))
    for q in range(4):
        s.append(f"w[{q}]=half4({','.join(vals[q * 4 : q * 4 + 4])});")
    return "\n".join(s + ["}"])


def _moe_small_t1_astra(f: int, n: int, lpr: int) -> str:
    """Campaign 2 g06_01_astra direct T=1 kernel (1.08x holdout, 1.14x dn_12p8_t1, 1.11x NVFP4)."""
    xp = "raw" if f == 7 else "x"
    sc = "outer[oi]" if f == 7 else "float(rs[r0+j])"
    terms = "+".join(f"float(dot(w[{q}],xx[{q}]))" for q in range(4))
    bscale = f"*float(lt[512u+bsrc[r*{n // 16}u+c]])" if f == 7 else ""
    return f"""
    uint h=tid%{lpr}u, r0=rb+(tid/{lpr}u)*4u;
    float acc[4]={{}};
    #pragma clang loop unroll(disable)
    for(uint c=h;c<{n // 16}u;c+={lpr}u){{
        half4 xx[4];
        device const half4* p=((device const half4*){xp})+xr[0]*{n // 4}u+4u*c;
        #pragma unroll
        for(uint q=0;q<4u;++q) xx[q]=p[q];
        #pragma unroll
        for(uint j=0;j<4u;++j){{
            uint r=r0+j;
            half4 w[4];
            unpack{f}(ec+r*{n * _MOE_BITS[f] // 32}u,c,d{f},lt,w);
            acc[j]+=({terms}){bscale};
        }}
    }}
    #pragma unroll
    for(uint j=0;j<4u;++j){{
        float v=acc[j];
        #pragma unroll
        for(uint d={lpr // 2}u;d;d>>=1) v+=simd_shuffle_xor(v,d);
        if(!h) y[os[0]*M+rg*R+r0+j]=v*{sc};
    }}
    """


def _moe_small_grouped_neon(f: int, n: int, b: int, lpr: int, passes: int) -> str:
    """Campaign 2 g06_00_neon grouped verify kernel (`uint4` paired NVFP4 + vectorized `half4` FMA)."""
    nv = f == 7
    lp = lpr // 2 if nv else lpr
    rows = 2 if nv else 4
    groups = 2 if nv else 1
    xp = "raw" if nv else "x"
    scale = "outer[oi]" if nv else "float(rs[r0+j])"
    if nv:
        load = f"""
        uint4 ab=((device const uint4*)ec)[r*{n // 32}u+c];
        uchar2 sb=((device const uchar2*)bsrc)[r*{n // 32}u+c];
        threadgroup const half2* p=(threadgroup const half2*)lt;
        """
        decode = """
        uint a=ab[2u*k], z=ab[2u*k+1u];
        w[0]=nvbyte4(a,p); w[1]=nvbyte4(a>>16,p);
        w[2]=nvbyte4(z,p); w[3]=nvbyte4(z>>16,p);
        float bs=float(lt[512u+sb[k]]);
        """
        acc_stmt = "acc[t][j]+=float(s2.x+s2.y)*bs;"
    else:
        load = ""
        decode = f"unpack{f}(ec+r*{n * _MOE_BITS[f] // 32}u,c,d{f},lt,w);"
        acc_stmt = "acc[t][j]+=float(s2.x+s2.y);"
    return f"""
    for(uint pass=0;pass<{passes}u;++pass){{
        uint h=tid%{lp}u,r0=rb+pass*(MT/{passes}u)+(tid/{lp}u)*{rows}u;
        float acc[{b}][{rows}]={{}};
        #pragma clang loop unroll(disable)
        for(uint c=h;c<{n // (16 * groups)}u;c+={lp}u){{
            half4 xx[{b}][{4 * groups}];
            #pragma unroll
            for(uint t=0;t<{b}u;++t){{
                device const half4* p=((device const half4*){xp})+
                                       xr[t]*{n // 4}u+{4 * groups}u*c;
                #pragma unroll
                for(uint q=0;q<{4 * groups}u;++q) xx[t][q]=p[q];
            }}
            #pragma unroll
            for(uint j=0;j<{rows}u;++j){{
                uint r=r0+j;
                {load}
                #pragma unroll
                for(uint k=0;k<{groups}u;++k){{
                    half4 w[4];
                    {decode}
                    #pragma unroll
                    for(uint t=0;t<{b}u;++t){{
                        half4 s=w[0]*xx[t][4u*k];
                        s=fma(w[1],xx[t][4u*k+1u],s);
                        s=fma(w[2],xx[t][4u*k+2u],s);
                        s=fma(w[3],xx[t][4u*k+3u],s);
                        half2 s2=s.xy+s.zw;
                        {acc_stmt}
                    }}
                }}
            }}
        }}
        #pragma unroll
        for(uint t=0;t<{b}u;++t){{
            #pragma unroll
            for(uint j=0;j<{rows}u;++j){{
                float v=acc[t][j];
                #pragma unroll
                for(uint d={lp // 2}u;d;d>>=1) v+=simd_shuffle_xor(v,d);
                if(!h && t<cnt) y[os[t]*M+rg*R+r0+j]=v*{scale};
            }}
        }}
    }}
    """


def _moe_large_mpp(f: int, n: int, b: int) -> str:
    """Single-barrier ping-pong double-buffered Metal 4 MPP prefill kernel."""
    xp = "raw" if f == 7 else "x"
    sc = "outer[oi]" if f == 7 else "float(rs[r])"
    bs_decl = f"half bs=lt[512u+bsrc[r*{n // 16}u+c]];" if f == 7 else ""
    bs_mul = "*bs" if f == 7 else ""
    pre, copy = [], []
    for j in range(b * 8 // 128):
        pre.append(f"uint a{j}=xr[(tid+{128 * j}u)/8u]*{n // 4}u+(tid&7u);")
        copy.append(f"xp[tid+{128 * j}u]=((device const half4*){xp})[a{j}+step*8u];")
    return f"""
    constexpr auto md=matmul2d_descriptor(64,{b},32,false,true,false,
                           matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<md,execution_simdgroups<4>> op;
    using WE=metal::extents<int,32,64>;
    using XE=metal::extents<int,32,{b}>;
    using W=metal::tensor<threadgroup half,WE,metal::tensor_inline>;
    using X=metal::tensor<threadgroup half,XE,metal::tensor_inline>;
    auto ct=op.get_destination_cooperative_tensor<W,X,float>();
    #pragma unroll
    for(ushort i=0;i<ct.get_capacity();++i)
        if(ct.is_valid_element(i)) ct[i]=0.0f;
    {"".join(pre)}
    uint r=rb+(tid>>1), c0=tid&1u;
    device const uint* erow=ec+r*{n * _MOE_BITS[f] // 32}u;
    #pragma clang loop unroll(disable)
    for(uint step=0;step<{n // 32}u;++step){{
        uint bank=step&1u;
        threadgroup half4* wp=wstore+bank*512u;
        threadgroup half4* xp=xstore+bank*256u;
        uint c=step*2u+c0;
        half4 w[4];
        unpack{f}(erow,c,d{f},lt,w);
        {bs_decl}
        #pragma unroll
        for(uint q=0;q<4;++q) wp[4u*tid+q]=w[q]{bs_mul};
        {"".join(copy)}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        W tw((threadgroup half*)wp,WE{{}});
        X tx((threadgroup half*)xp,XE{{}});
        op.run(tw,tx,ct);
    }}
    #pragma unroll
    for(ushort i=0;i<ct.get_capacity();++i) if(ct.is_valid_element(i)){{
        auto ij=ct.get_multidimensional_index(i);
        uint t=uint(ij[0]),r=rb+uint(ij[1]);
        if(t<cnt) y[os[t]*M+rg*R+r]=ct[i]*{sc};
    }}
    """


@lru_cache(maxsize=96)
def _moe_kernel(
    n: int,
    m: int,
    div: int,
    groups: int,
    fs: tuple[int, ...],
    v: int,
    go: bool,
    gout: bool,
):
    large = v == 32
    direct = v == 1
    nt = 256 if groups > 1 and not large and (direct or div == 8) else 128
    lpr = 16 if direct and n == 2304 else 8
    mt = 64 if large else nt // lpr * 4
    # In T=1 direct decode, keep rtr4 in L1 (g06_01_astra); in verify/prefill, stage rtr4 in 8KB SRAM (g06_00_neon)
    staged = {f: (f < 3 or (not direct and f == 6) or (large and f != 7)) for f in fs}
    halves = max(
        (768 if f == 7 else ((2048 if f < 3 else 4096) if staged[f] else 4)) for f in fs
    )
    names = ["x", "codes", "scales", "kf", "co", "so"]
    names.extend(f"d{f}" for f in fs if f < 7)
    if 7 in fs:
        names += ["raw", "nv", "noff", "outer", "d7", "e4"]
    names += ["ids"] if direct else ["desc", "order"]

    s = [
        f"""
    constexpr uint M={m}u,R={m // groups}u,MT={mt}u;
    uint tid=thread_position_in_threadgroup.x;
    uint block=threadgroup_position_in_grid.x, unit=threadgroup_position_in_grid.y;
    uint rg=block*MT/R,rb=block*MT%R;
    """
    ]
    if direct:
        s.append(f"""
        uint e=ids[unit];
        if(e>=128u){{if(tid<MT) y[unit*M+block*MT+tid]=0.0f; return;}}
        uint os[1]={{unit}},xr[1]={{unit/{div}u}};
        """)
    else:
        s.append(f"""
        if(unit>=desc[0]) return;
        uint pk=desc[1u+unit], e=pk&255u, cnt=pk>>8;
        if(e==128u){{
            for(uint i=tid;i<cnt*MT;i+={nt}u){{
                uint slot=order[unit*{v}u+i/MT];
                y[slot*M+block*MT+i%MT]=0.0f;
            }}
            return;
        }}
        threadgroup uint os[{v}],xr[{v}];
        if(tid<{v}u){{
            uint slot=order[unit*{v}u+min(tid,cnt-1u)];
            os[tid]=slot; xr[tid]=slot/{div}u;
        }}
        """)
    s.append(f"""
    uint idx=e*{groups}u+rg, fid=kf[idx];
    device const uint* ec=codes+co[idx];
    threadgroup half4 store[{halves // 4}];
    threadgroup half* lt=(threadgroup half*)store;
    """)
    if large:
        s.append("threadgroup half4 wstore[1024], xstore[512];")
    s.append("switch(fid){")
    for f in fs:
        s.append(f"case {f}u: {{")
        if f == 7:
            off = "noff[idx]" if go else f"noff[e]+rg*R*{n // 16}u"
            s.append(f"""
            device const uchar* bsrc=nv+({off});
            uint oi={"idx" if gout else "e"};
            for(uint j=tid;j<256u;j+={nt}u){{
                ((threadgroup half2*)lt)[j]=half2(d7[j&15u],d7[j>>4]);
                lt[512u+j]=e4[j];
            }}
            """)
        else:
            s.append("device const half* rs=scales+so[idx];")
            if staged[f]:
                s.append(f"""
                for(uint j=tid;j<{512 if f < 3 else 1024}u;j+={nt}u)
                    store[j]=((device const half4*)d{f})[j];
                """)
        if not direct or f == 7 or staged[f]:
            s.append("threadgroup_barrier(mem_flags::mem_threadgroup);")
        if large:
            s.append(
                "if(cnt<=16u){"
                + _moe_large_mpp(f, n, 16)
                + "}else{"
                + _moe_large_mpp(f, n, 32)
                + "}"
            )
        elif direct:
            s.append(_moe_small_t1_astra(f, n, lpr))
        else:
            lp1 = 16 if n == 2304 else 8
            s.append(
                "if(cnt==1u){"
                + _moe_small_grouped_neon(f, n, 1, lp1, lp1 // 8)
                + "}else if(cnt==2u){"
                + _moe_small_grouped_neon(f, n, 2, 8, 1)
                + "}else{"
                + _moe_small_grouped_neon(f, n, 4, 8, 1)
                + "}"
            )
        s.append("break;}")
    s.append("}")
    tag = "".join(map(str, fs))
    name = f"ink_se_moe_m{m}_n{n}_d{div}_rg{groups}_f{tag}_v{v}_nt{nt}_mt{mt}_go{int(go)}_out{int(gout)}"
    header = (
        (_MOE_MPP if large else "")
        + "\n".join(_moe_decoder(f, n, staged[f]) for f in fs)
        + "\n"
    )
    return (
        mx.fast.metal_kernel(
            name=name,
            input_names=names,
            output_names=["y"],
            header=header,
            source="\n".join(s),
        ),
        nt,
        mt,
    )


def unified_moe_forward_evolved(
    x_rot_f16: mx.array,
    x_raw_f16: mx.array | None,
    eids_flat: mx.array,
    codes: mx.array,
    scales: mx.array,
    kern_fid: mx.array,
    exp_code_off: mx.array,
    exp_scale_off: mx.array,
    nv_args: tuple,
    m_rows: int,
    n_cols: int,
    x_div: int,
    n_rg: int,
    fids: tuple[int, ...],
    fast_luts: dict[str, mx.array],
    evolved_plan: tuple[mx.array, mx.array, int, int] | None = None,
) -> mx.array:
    ns = int(eids_flat.size)
    if not ns:
        return mx.zeros((0, m_rows), dtype=mx.float32)
    v = 1 if ns <= 8 else (4 if ns <= 256 else 32)
    fs = tuple(fids)
    keys = _MOE_BASE if v == 32 else _MOE_GROUP
    args = [x_rot_f16.reshape(-1), codes, scales, kern_fid, exp_code_off, exp_scale_off]
    args.extend(fast_luts[keys[f]].reshape(-1) for f in fs if f < 7)
    go = gout = False
    if 7 in fs:
        nv, off, outer, e2, e4 = nv_args
        go = n_rg > 1 and off.size == 128 * n_rg
        gout = n_rg > 1 and outer.size == 128 * n_rg
        raw = x_rot_f16 if x_raw_f16 is None else x_raw_f16
        args.extend([raw.reshape(-1), nv, off, outer, e2, e4])
    if v == 1:
        cap = ns
        eids_u32 = (
            eids_flat if eids_flat.dtype == mx.uint32 else eids_flat.astype(mx.uint32)
        )
        args.append(eids_u32.reshape(-1))
    else:
        if evolved_plan is not None and evolved_plan[3] == v:
            desc, order, cap, _ = evolved_plan
        else:
            p = plan_unified_moe_evolved(eids_flat)
            assert p is not None
            desc, order, cap, _ = p
        args.extend([desc, order])
    ker, nt, mt = _moe_kernel(n_cols, m_rows, x_div, n_rg, fs, v, go, gout)
    return ker(
        inputs=args,
        grid=(m_rows // mt * nt, cap, 1),
        threadgroup=(nt, 1, 1),
        output_shapes=[(ns, m_rows)],
        output_dtypes=[mx.float32],
    )[0]


# =============================================================================
# 3. Evolved SwiGLU + RHT-1152 (Campaign 3 Winner: g04_02_neon, crossing g03_00_astra)
# =============================================================================


@lru_cache(maxsize=32)
def _sw_caps(g: float, u: float) -> mx.array:
    return mx.array([g, 1.0 / g, u, 1.0 / u], dtype=mx.float32)


@lru_cache(maxsize=128)
def _sw_kernel(
    mpp: bool,
    batch: int,
    parts: int,
    sg: int,
    raw: bool,
    masked: bool,
    pad: bool,
    tail: bool,
    fixed: bool,
):
    rows = 16 * batch
    cols = 72 // parts
    nt = 32 * sg
    if mpp:
        assert 2 * ((rows + cols) * 80 + rows * cols) <= 32768
    else:
        assert sg == 9 or cols == 8 * sg
        assert 2 * (1152 + cols * 72) <= 32768

    inputs = ["y_gu", "signs", "B"]
    if masked:
        inputs.append("eid")
    if not fixed:
        inputs.append("caps")

    setup = (
        "constexpr float gc=4.f, gi=0.25f, uc=25.f, ui=0.04f;"
        if fixed
        else "const float gc=caps[0], gi=caps[1], uc=caps[2], ui=caps[3];"
    )

    src = f"""
    const uint n = uint(y_gu_shape[0]);
    const uint gid = threadgroup_position_in_grid.y;
    const uint part = gid % {parts}u;
    const uint base = (gid / {parts}u) * {batch}u;
    const uint col0 = part * {cols}u;
    const uint sid = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint tid = 32u * sid + lane;
    const uint row = lane >> 1;
    {setup}
    """

    if not mpp:
        header = "#include <metal_simdgroup_matrix>\n"
        stop = f"min(n, base + {batch}u)" if tail else f"base + {batch}u"
        raw_cond = f"if (pair / {cols // 8}u == part) " if parts > 1 else ""
        raw_store = (
            f"{raw_cond}((device half4*)raw_out)[ulong(slot)*288u + idx] = half4(a);"
            if raw
            else ""
        )
        skip_code = ""
        if masked:
            raw_zero = ""
            if raw:
                if sg == 9:
                    raw_zero = f"{raw_cond}((device half4*)raw_out)[ulong(slot)*288u + idx] = half4(0);"
                else:
                    raw_zero = (
                        f"for (uint pair = sid; pair < 9u; pair += {sg}u) {{ "
                        f"uint idx = row * 18u + 2u * pair + (lane & 1u); "
                        f"{raw_cond}((device half4*)raw_out)[ulong(slot)*288u + idx] = half4(0); }}"
                    )
            skip_code = f"""
            if (eid[slot] == 0xffffffffu) {{
                {raw_zero}
                for (uint j = tid; j < {4 * cols}u; j += {nt}u) {{
                    ((device half4*)out)[ulong(slot)*288u + (j / {cols // 4}u)*18u
                                         + {cols // 4}u*part + (j % {cols // 4}u)] = half4(0);
                }}
                continue;
            }}
            """

        if sg == 9:
            hoist_sign = """
            const uint pair = sid;
            const uint idx = row * 18u + 2u * pair + (lane & 1u);
            const float4 sign = ((const device float4*)signs)[idx];
            """
            act_loop = f"""
            const device float4* p = ((const device float4*)y_gu) + ulong(slot)*576u + idx;
            const float4 g = p[0], u = p[288];
            float4 a = (metal::fast::tanh(g * gi) * gc)
                       * (1.f / (1.f + metal::fast::exp(-g)))
                       * (metal::fast::tanh(u * ui) * uc);
            {raw_store}
            a *= sign;
            #pragma unroll
            for (ushort bit = 2; bit <= 16; bit *= 2) {{
                float4 b = simd_shuffle_xor(a, bit);
                a = (lane & bit) ? b - a : a + b;
            }}
            ((threadgroup half4*)Adata)[idx] = half4(a * 0.02946278254943948f);
            """
        else:
            hoist_sign = ""
            act_loop = f"""
            for (uint pair = sid; pair < 9u; pair += {sg}u) {{
                const uint idx = row * 18u + 2u * pair + (lane & 1u);
                const device float4* p = ((const device float4*)y_gu) + ulong(slot)*576u + idx;
                const float4 g = p[0], u = p[288];
                float4 a = (metal::fast::tanh(g * gi) * gc)
                           * (1.f / (1.f + metal::fast::exp(-g)))
                           * (metal::fast::tanh(u * ui) * uc);
                {raw_store}
                a *= ((const device float4*)signs)[idx];
                #pragma unroll
                for (ushort bit = 2; bit <= 16; bit *= 2) {{
                    float4 b = simd_shuffle_xor(a, bit);
                    a = (lane & bit) ? b - a : a + b;
                }}
                ((threadgroup half4*)Adata)[idx] = half4(a * 0.02946278254943948f);
            }}
            """

        mma_guard = f"if (sid < {cols // 8}u)" if sg > cols // 8 else ""
        tail_barrier = (
            "threadgroup_barrier(mem_flags::mem_threadgroup);" if batch > 1 else ""
        )

        src += f"""
        alignas(16) threadgroup half Adata[1152];
        alignas(16) threadgroup half Wdata[{cols * 72}];
        for (uint j = tid; j < {18 * cols}u; j += {nt}u) {{
            ((threadgroup half4*)Wdata)[j] = half4(((const device float4*)B)[18u * col0 + j]);
        }}
        {hoist_sign}
        for (uint slot = base; slot < {stop}; ++slot) {{
            {skip_code}
            {act_loop}
            threadgroup_barrier(mem_flags::mem_threadgroup);
            {mma_guard} {{
                simdgroup_float8x8 c0 = make_filled_simdgroup_matrix<float,8,8>(0.f);
                simdgroup_float8x8 c1 = make_filled_simdgroup_matrix<float,8,8>(0.f);
                #pragma unroll
                for (ushort k = 0; k < 72; k += 8) {{
                    simdgroup_half8x8 a0, a1, b;
                    simdgroup_load(b, Wdata + sid * 576u + k, 72, ulong2(0), true);
                    simdgroup_load(a0, Adata + k, 72);
                    simdgroup_load(a1, Adata + 576u + k, 72);
                    simdgroup_multiply_accumulate(c0, a0, b, c0);
                    simdgroup_multiply_accumulate(c1, a1, b, c1);
                }}
                simdgroup_half8x8 h0, h1;
                #pragma unroll
                for (ushort i = 0; i < 2; ++i) {{
                    h0.thread_elements()[i] = half(c0.thread_elements()[i]);
                    h1.thread_elements()[i] = half(c1.thread_elements()[i]);
                }}
                device half* dst = out + ulong(slot) * 1152u + col0 + 8u * sid;
                simdgroup_store(h0, dst, 72);
                simdgroup_store(h1, dst + 576u, 72);
            }}
            {tail_barrier}
        }}
        """
    else:
        header = (
            "#include <metal_tensor>\n"
            "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n"
            "using namespace mpp::tensor_ops;\n"
        )
        live = (
            " && ".join(
                (["slot < n"] if tail else [])
                + (["eid[slot] != 0xffffffffu"] if masked else [])
            )
            or "true"
        )
        raw_conds = (["slot < n"] if tail else []) + (
            [f"pair / {cols // 8}u == part"] if parts > 1 else []
        )
        raw_code = ""
        if raw:
            guard = ("if (" + " && ".join(raw_conds) + ") ") if raw_conds else ""
            raw_code = (
                f"{guard}((device half4*)raw_out)[ulong(slot)*288u + idx] = half4(a);"
            )

        limit = (
            f"min(n - base, {batch}u) * {2 * cols}u" if tail else f"{rows * cols // 8}u"
        )
        offset = (
            "j"
            if parts == 1
            else f"(j / {cols // 8}u) * 9u + part * {cols // 8}u + (j % {cols // 8}u)"
        )

        src += f"""
        alignas(16) threadgroup half Adata[{rows * 80}];
        alignas(16) threadgroup half Wdata[{cols * 80}];
        alignas(16) threadgroup half Cdata[{rows * cols}];
        for (uint j = tid; j < {18 * cols}u; j += {nt}u) {{
            ((threadgroup half4*)Wdata)[j + 2u * (j / 18u)] =
                half4(((const device float4*)B)[18u * col0 + j]);
        }}
        for (uint j = tid; j < {rows + cols}u; j += {nt}u) {{
            if (j < {cols}u)
                ((threadgroup uint4*)Wdata)[10u * j + 9u] = uint4(0);
            else
                ((threadgroup uint4*)Adata)[10u * (j - {cols}u) + 9u] = uint4(0);
        }}
        for (uint t = sid; t < {9 * batch}u; t += {sg}u) {{
            const uint s = t / 9u, pair = t % 9u, slot = base + s;
            const uint c = 2u * pair + (lane & 1u);
            const uint idx = row * 18u + c;
            float4 a = float4(0);
            if ({live}) {{
                const device float4* p = ((const device float4*)y_gu) + ulong(slot)*576u + idx;
                const float4 g = p[0], u = p[288];
                a = (metal::fast::tanh(g * gi) * gc)
                    * (1.f / (1.f + metal::fast::exp(-g)))
                    * (metal::fast::tanh(u * ui) * uc);
            }}
            {raw_code}
            a *= ((const device float4*)signs)[idx];
            #pragma unroll
            for (ushort bit = 2; bit <= 16; bit *= 2) {{
                float4 b = simd_shuffle_xor(a, bit);
                a = (lane & bit) ? b - a : a + b;
            }}
            ((threadgroup half4*)Adata)[(16u * s + row) * 20u + c] =
                half4(a * 0.02946278254943948f);
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        using AE = metal::extents<int, 80, {rows}>;
        using BE = metal::extents<int, 80, {cols}>;
        auto A = metal::tensor<threadgroup half, AE, metal::tensor_inline>(Adata, AE());
        auto W = metal::tensor<threadgroup half, BE, metal::tensor_inline>(Wdata, BE());
        constexpr auto d = matmul2d_descriptor(
            {rows}, {cols}, 80, false, true, false,
            matmul2d_descriptor::mode::multiply);
        matmul2d<d, execution_simdgroups<{sg}>> mm;
        auto ct = mm.get_destination_cooperative_tensor<decltype(A), decltype(W), float>();
        mm.run(A, W, ct);
        #pragma unroll
        for (uint16_t i = 0; i < ct.get_capacity(); ++i) {{
            if (ct.is_valid_element(i)) {{
                auto xy = ct.get_multidimensional_index(i);
                Cdata[{cols}u * uint(xy[1]) + uint(xy[0])] = half(ct[i]);
            }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = tid; j < {limit}; j += {nt}u)
            ((device uint4*)out)[ulong(base) * 144u + {offset}] = ((threadgroup uint4*)Cdata)[j];
        """

    if pad:
        raw_zero = "((device uint4*)raw_out)[i] = uint4(0);" if raw else ""
        src += f"""
        if (gid == 0u) {{
            for (uint j = tid; j < 144u; j += {nt}u) {{
                ulong i = ulong(n) * 144u + j;
                ((device uint4*)out)[i] = uint4(0);
                {raw_zero}
            }}
        }}
        """

    return mx.fast.metal_kernel(
        name=(
            f"ink_se_sw_m{int(mpp)}_b{batch}_p{parts}_s{sg}_r{int(raw)}"
            f"_e{int(masked)}_z{int(pad)}_t{int(tail)}_f{int(fixed)}"
        ),
        input_names=inputs,
        output_names=["out", "raw_out"] if raw else ["out"],
        header=header,
        source=src,
    )


def swiglu_rht_1152_evolved(
    y_gu: mx.array,
    signs: mx.array,
    B_flat: mx.array,
    gate_cap: float = 4.0,
    up_cap: float = 25.0,
    also_raw: bool = False,
    eids_flat: mx.array | None = None,
    pad_zero_row: bool = False,
) -> mx.array | tuple[mx.array, mx.array]:
    n = int(y_gu.shape[0])
    shape = (n + int(pad_zero_row), 1152)
    if n == 0:
        z = mx.zeros(shape, dtype=mx.float16)
        return (z, z) if also_raw else z

    if n <= 16:
        if also_raw:
            mpp, batch, parts, sg = False, 1, 3, 9
        else:
            mpp, batch, parts, sg = True, 1, 3, 4
    elif n <= 47:
        if also_raw:
            mpp, batch, parts, sg = False, 1, 1, 9
        else:
            mpp, batch, parts, sg = True, 1, 1, 8
    elif n <= 80:
        mpp, batch, parts, sg = False, 1, 1, 9
    elif n <= 160:
        if also_raw:
            mpp, batch, parts, sg = True, 1, 1, 8
        else:
            mpp, batch, parts, sg = False, 1, 1, 9
    elif n <= 256:
        if also_raw:
            mpp, batch, parts, sg = False, 1, 1, 9
        else:
            mpp, batch, parts, sg = True, 2, 1, 8
    elif n <= 512:
        mpp, batch, parts, sg = True, 2, 1, 8
    elif also_raw and 768 <= n <= 1024:
        mpp, batch, parts, sg = False, 2, 1, 9
    else:
        mpp, batch, parts, sg = True, 4, 1, 8

    fixed = gate_cap == 4.0 and up_cap == 25.0
    args = [y_gu.reshape(n, 2304), signs.reshape(-1), B_flat.reshape(-1)]
    if eids_flat is not None:
        args.append(eids_flat.astype(mx.uint32).reshape(-1))
    if not fixed:
        args.append(_sw_caps(float(gate_cap), float(up_cap)))

    kernel = _sw_kernel(
        mpp,
        batch,
        parts,
        sg,
        also_raw,
        eids_flat is not None,
        pad_zero_row,
        bool(n % batch),
        fixed,
    )
    num_out = 1 + int(also_raw)
    result = kernel(
        inputs=args,
        grid=(sg * 32, ((n + batch - 1) // batch) * parts, 1),
        threadgroup=(sg * 32, 1, 1),
        output_shapes=[shape] * num_out,
        output_dtypes=[mx.float16] * num_out,
    )
    return (result[0], result[1]) if also_raw else result[0]


# =============================================================================
# 4. Single-Launch Inverse RHT-Out Kernels (m = 3072, 2304, 384)
# =============================================================================


@lru_cache(maxsize=8)
def _bt_flat(m: int) -> mx.array:
    _, _, _, Bt, _ = hadamard_factors_mx(m)
    out = Bt.reshape(-1).astype(mx.float32)
    mx.eval(out)
    return out


@lru_cache(maxsize=2)
def _make_rht384_out_kernel():
    src = """
    const uint t = threadgroup_position_in_grid.y;
    const uint simd = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint tid = simd * 32u + lane;
    const device float4* yp4 = (const device float4*)(y + (ulong)t * 384u);
    device float4* op4 = (device float4*)(out + (ulong)t * 384u);
    const device float4* sp4 = (const device float4*)signs;

    threadgroup float tg_y[32 * 13];
    threadgroup float tg_Bt[12 * 12];

    if (tid < 36u) {
        ((threadgroup float4*)tg_Bt)[tid] = ((const device float4*)Bt)[tid];
    }
    if (tid < 96u) {
        const float4 v4 = yp4[tid];
        const uint a = tid / 3u;
        const uint c0 = (tid - a * 3u) * 4u;
        threadgroup float* d = tg_y + a * 13u + c0;
        d[0] = v4.x; d[1] = v4.y; d[2] = v4.z; d[3] = v4.w;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const bool h1 = lane & 1u, h2 = lane & 2u, h4 = lane & 4u, h8 = lane & 8u, h16 = lane & 16u;
    #pragma unroll
    for (uint j = 0u; j < 3u; j++) {
        const uint c = simd * 3u + j;
        float v = tg_y[lane * 13u + c], o;
        o = simd_shuffle_xor(v, 1u);  v = h1  ? (o - v) : (v + o);
        o = simd_shuffle_xor(v, 2u);  v = h2  ? (o - v) : (v + o);
        o = simd_shuffle_xor(v, 4u);  v = h4  ? (o - v) : (v + o);
        o = simd_shuffle_xor(v, 8u);  v = h8  ? (o - v) : (v + o);
        o = simd_shuffle_xor(v, 16u); v = h16 ? (o - v) : (v + o);
        tg_y[lane * 13u + c] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr float INV_S = 0.051031036307982884f;
    if (tid < 96u) {
        const uint a = tid / 3u;
        const uint c0 = (tid - a * 3u) * 4u;
        const threadgroup float* zr = tg_y + a * 13u;
        float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
        const threadgroup float* b0 = tg_Bt + (c0 + 0u) * 12u;
        const threadgroup float* b1 = tg_Bt + (c0 + 1u) * 12u;
        const threadgroup float* b2 = tg_Bt + (c0 + 2u) * 12u;
        const threadgroup float* b3 = tg_Bt + (c0 + 3u) * 12u;
        #pragma unroll
        for (uint k = 0u; k < 12u; k++) {
            const float zv = zr[k];
            r0 += zv * b0[k];
            r1 += zv * b1[k];
            r2 += zv * b2[k];
            r3 += zv * b3[k];
        }
        op4[tid] = float4(r0, r1, r2, r3) * (sp4[tid] * INV_S);
    }
    """
    return mx.fast.metal_kernel(
        name="ink_rht384_out_f",
        input_names=["y", "signs", "Bt"],
        output_names=["out"],
        source=src,
    )


@lru_cache(maxsize=2)
def _make_rht3072_out_kernel():
    src = """
    const uint t = threadgroup_position_in_grid.y;
    const uint simd = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint tid = simd * 32u + lane;
    const device float4* yp4 = (const device float4*)(y + (ulong)t * 3072u);
    device float4* op4 = (device float4*)(out + (ulong)t * 3072u);
    const device float4* sp4 = (const device float4*)signs;

    threadgroup float tg_y[256 * 12];
    threadgroup float tg_Bt[12 * 12];

    if (tid < 36u) {
        ((threadgroup float4*)tg_Bt)[tid] = ((const device float4*)Bt)[tid];
    }
    ((threadgroup float4*)tg_y)[tid]        = yp4[tid];
    ((threadgroup float4*)tg_y)[tid + 256u] = yp4[tid + 256u];
    ((threadgroup float4*)tg_y)[tid + 512u] = yp4[tid + 512u];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const bool h1 = lane & 1u, h2 = lane & 2u, h4 = lane & 4u, h8 = lane & 8u, h16 = lane & 16u;
    threadgroup float* row1 = tg_y + tid * 12u;
    #pragma unroll
    for (uint c = 0u; c < 12u; c++) {
        float v = row1[c], o;
        o = simd_shuffle_xor(v, 1u);  v = h1  ? (o - v) : (v + o);
        o = simd_shuffle_xor(v, 2u);  v = h2  ? (o - v) : (v + o);
        o = simd_shuffle_xor(v, 4u);  v = h4  ? (o - v) : (v + o);
        o = simd_shuffle_xor(v, 8u);  v = h8  ? (o - v) : (v + o);
        o = simd_shuffle_xor(v, 16u); v = h16 ? (o - v) : (v + o);
        row1[c] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint hi = lane & 7u;
    const uint lo = simd * 4u + (lane >> 3);
    const uint a = hi * 32u + lo;
    const threadgroup float* row2 = tg_y + a * 12u;
    float w[12];
    #pragma unroll
    for (uint c = 0u; c < 12u; c++) {
        float v = row2[c], o;
        o = simd_shuffle_xor(v, 1u); v = h1 ? (o - v) : (v + o);
        o = simd_shuffle_xor(v, 2u); v = h2 ? (o - v) : (v + o);
        o = simd_shuffle_xor(v, 4u); v = h4 ? (o - v) : (v + o);
        w[c] = v;
    }

    constexpr float INV_S = 0.018042195912175808f;
    #pragma unroll
    for (uint g = 0u; g < 3u; g++) {
        const uint c0 = g * 4u;
        float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
        const threadgroup float* b0 = tg_Bt + (c0 + 0u) * 12u;
        const threadgroup float* b1 = tg_Bt + (c0 + 1u) * 12u;
        const threadgroup float* b2 = tg_Bt + (c0 + 2u) * 12u;
        const threadgroup float* b3 = tg_Bt + (c0 + 3u) * 12u;
        #pragma unroll
        for (uint k = 0u; k < 12u; k++) {
            const float wv = w[k];
            r0 += wv * b0[k];
            r1 += wv * b1[k];
            r2 += wv * b2[k];
            r3 += wv * b3[k];
        }
        const uint o4_idx = a * 3u + g;
        op4[o4_idx] = float4(r0, r1, r2, r3) * (sp4[o4_idx] * INV_S);
    }
    """
    return mx.fast.metal_kernel(
        name="ink_rht3072_out_f",
        input_names=["y", "signs", "Bt"],
        output_names=["out"],
        source=src,
    )


@lru_cache(maxsize=2)
def _make_rht2304_out_1d_kernel():
    """Single-launch coalesced 32x72 Sylvester+Paley inverse RHT-2304 (9 simdgroups = 288 threads, simdgroup_float8x8)."""
    src = """
    const uint t = threadgroup_position_in_grid.y;
    const uint simd = simdgroup_index_in_threadgroup; // 0..8
    const uint lane = thread_index_in_simdgroup;      // 0..31
    const uint tid = simd * 32u + lane;               // 0..287
    const device float4* yp4 = (const device float4*)(y + (ulong)t * 2304u);
    device float4* op4 = (device float4*)(out + (ulong)t * 2304u);
    const device float4* sp4 = (const device float4*)signs;

    threadgroup float tg_z[32 * 73];
    // Load 576 float4s (2 per thread), stride-73 layout for bank-conflict-free WHT-32
    #pragma unroll
    for (uint pass = 0u; pass < 2u; pass++) {
        const uint idx4 = tid + pass * 288u;
        const float4 v4 = yp4[idx4];
        const uint a = idx4 / 18u;
        const uint c0 = (idx4 - a * 18u) * 4u;
        threadgroup float* d = tg_z + a * 73u + c0;
        d[0] = v4.x; d[1] = v4.y; d[2] = v4.z; d[3] = v4.w;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 32-pt Sylvester WHT along axis 0: 9 simdgroups x 8 cols = 72 cols
    const bool h1 = lane & 1u, h2 = lane & 2u, h4 = lane & 4u, h8 = lane & 8u, h16 = lane & 16u;
    const uint c0 = simd * 8u;
    #pragma unroll
    for (uint j = 0u; j < 8u; j++) {
        const uint c = c0 + j;
        float v = tg_z[lane * 73u + c], o;
        o = simd_shuffle_xor(v, 1u);  v = h1  ? (o - v) : (v + o);
        o = simd_shuffle_xor(v, 2u);  v = h2  ? (o - v) : (v + o);
        o = simd_shuffle_xor(v, 4u);  v = h4  ? (o - v) : (v + o);
        o = simd_shuffle_xor(v, 8u);  v = h8  ? (o - v) : (v + o);
        o = simd_shuffle_xor(v, 16u); v = h16 ? (o - v) : (v + o);
        tg_z[lane * 73u + c] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 32x72 @ 72x72 (Bt^T = B) via simdgroup_float8x8: 4 row-tiles of 8 per simdgroup
    simdgroup_float8x8 Acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 Acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 Acc2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 Acc3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    #pragma unroll
    for (uint kb = 0u; kb < 9u; kb++) {
        simdgroup_float8x8 Bm, Z0, Z1, Z2, Z3;
        simdgroup_load(Bm, Bt + c0 * 72u + kb * 8u, 72u, ulong2(0, 0), true);
        simdgroup_load(Z0, tg_z + 0u  * 73u + kb * 8u, 73u, ulong2(0, 0), false);
        simdgroup_load(Z1, tg_z + 8u  * 73u + kb * 8u, 73u, ulong2(0, 0), false);
        simdgroup_load(Z2, tg_z + 16u * 73u + kb * 8u, 73u, ulong2(0, 0), false);
        simdgroup_load(Z3, tg_z + 24u * 73u + kb * 8u, 73u, ulong2(0, 0), false);
        simdgroup_multiply_accumulate(Acc0, Z0, Bm, Acc0);
        simdgroup_multiply_accumulate(Acc1, Z1, Bm, Acc1);
        simdgroup_multiply_accumulate(Acc2, Z2, Bm, Acc2);
        simdgroup_multiply_accumulate(Acc3, Z3, Bm, Acc3);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_store(Acc0, tg_z + 0u  * 72u + c0, 72u);
    simdgroup_store(Acc1, tg_z + 8u  * 72u + c0, 72u);
    simdgroup_store(Acc2, tg_z + 16u * 72u + c0, 72u);
    simdgroup_store(Acc3, tg_z + 24u * 72u + c0, 72u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr float INV_S = 1.0f / 48.0f;
    const threadgroup float4* tz4 = (const threadgroup float4*)tg_z;
    op4[tid]        = tz4[tid]        * (sp4[tid]        * INV_S);
    op4[tid + 288u] = tz4[tid + 288u] * (sp4[tid + 288u] * INV_S);
    """
    return mx.fast.metal_kernel(
        name="ink_rht2304_out_1d_sg8_f",
        input_names=["y", "signs", "Bt"],
        output_names=["out"],
        header="#include <metal_simdgroup_matrix>\n",
        source=src,
    )


def rht_out_384_fast(y: mx.array, signs_out: mx.array) -> mx.array:
    orig = y.shape
    T = int(y.size) // 384
    yf = y if y.dtype == mx.float32 else y.astype(mx.float32)
    sf = signs_out if signs_out.dtype == mx.float32 else signs_out.astype(mx.float32)
    out = _make_rht384_out_kernel()(
        inputs=[yf.reshape(-1), sf.reshape(-1), _bt_flat(384)],
        grid=(128, T, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(T, 384)],
        output_dtypes=[mx.float32],
    )[0]
    return out.reshape(orig)


def rht_out_3072_fast(y: mx.array, signs_out: mx.array) -> mx.array:
    orig = y.shape
    T = int(y.size) // 3072
    yf = y if y.dtype == mx.float32 else y.astype(mx.float32)
    sf = signs_out if signs_out.dtype == mx.float32 else signs_out.astype(mx.float32)
    out = _make_rht3072_out_kernel()(
        inputs=[yf.reshape(-1), sf.reshape(-1), _bt_flat(3072)],
        grid=(256, T, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(T, 3072)],
        output_dtypes=[mx.float32],
    )[0]
    return out.reshape(orig)


def rht_out_2304_1d_fast(y: mx.array, signs_out: mx.array) -> mx.array:
    orig = y.shape
    T = int(y.size) // 2304
    yf = y if y.dtype == mx.float32 else y.astype(mx.float32)
    sf = signs_out if signs_out.dtype == mx.float32 else signs_out.astype(mx.float32)
    out = _make_rht2304_out_1d_kernel()(
        inputs=[yf.reshape(-1), sf.reshape(-1), _bt_flat(2304)],
        grid=(288, T, 1),
        threadgroup=(288, 1, 1),
        output_shapes=[(T, 2304)],
        output_dtypes=[mx.float32],
    )[0]
    return out.reshape(orig)
