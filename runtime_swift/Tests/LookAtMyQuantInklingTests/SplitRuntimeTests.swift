import Foundation
import XCTest
import LookAtMyQuantInkling

final class SplitRuntimeTests: XCTestCase {
    func testConfigDecoding() throws {
        let json = """
        {
          "text_config": {
            "hidden_size": 2304,
            "num_hidden_layers": 24,
            "vocab_size": 200064,
            "unpadded_vocab_size": 200058,
            "num_attention_heads": 18,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "d_rel": 64,
            "rel_extent": 4096,
            "log_scaling_n_floor": 128,
            "log_scaling_alpha": 0.1,
            "rms_norm_eps": 1e-6,
            "qk_l2_clip_threshold": 100.0,
            "rel_l2_clip_threshold": 100.0,
            "local_layer_ids": [0, 1, 2],
            "sconv_kernel_size": 4,
            "final_logit_softcapping": 30.0,
            "sliding_window_size": 4096,
            "n_layers_per_attn_res_block": 3,
            "n_routed_experts": 128,
            "num_experts_per_tok": 8,
            "intermediate_size": 768,
            "mlp_gate_softcap": 30.0,
            "mlp_up_softcap": 30.0,
            "route_scale": 1.0,
            "loop_config": {
              "core_start": 6,
              "core_end": 18,
              "num_passes": 3,
              "gate_rank": 64
            }
          }
        }
        """
        let cfg = try JSONDecoder().decode(Inkling2Config.self, from: Data(json.utf8))
        XCTAssertEqual(cfg.hiddenSize, 2304)
        XCTAssertEqual(cfg.numHiddenLayers, 24)
        XCTAssertEqual(cfg.totalVisits, 48)
        XCTAssertEqual(cfg.unpaddedVocabSize, 200058)
        XCTAssertEqual(cfg.loopStart, 6)
        XCTAssertEqual(cfg.loopEnd, 18)
        XCTAssertEqual(cfg.loopPasses, 3)
    }

    func testSplitManifestV2Decoding() throws {
        let json = """
        {
          "format": "inkling2-split-v2",
          "cache_bytes": 256000000,
          "kept_experts": 1059,
          "kept_bytes": 2599000000,
          "cold_experts": 2013,
          "cold_bytes": 5353000000,
          "page": 16384,
          "embed": {
            "file": "embed_int8.bin",
            "rows": 200058,
            "dim": 2304,
            "scales_offset": 460933632
          },
          "l18": {
            "layer_idx": 18,
            "flash_file": "l18_memory_flash.bin",
            "ram_file": "l18_memory_ram.safetensors",
            "special_ids": [199998, 200000, 200001],
            "pkm": {
              "sub_k": 1024,
              "n_heads": 4,
              "key_dim": 64,
              "top_k": 16,
              "emb_dim": 256,
              "silence_margin": 0.15,
              "offset": 0,
              "packed_bytes": 134217728,
              "scale_bytes": 2097152,
              "num_rows": 1048576
            },
            "tree": {
              "rank": 16,
              "route_dim": 64,
              "silence_margin": 0.12,
              "trees": [
                {
                  "num_nodes": 4545,
                  "num_leaves": 2273,
                  "max_depth": 20,
                  "offset": 136314880,
                  "packed_bytes": 86419456,
                  "scale_bytes": 149988
                }
              ]
            }
          },
          "layers": [
            {
              "cold_file": "layer_00_cold.bin",
              "experts": [
                {
                  "kept": true,
                  "gu": { "fid": 1, "loc": 0 },
                  "dn": { "fid": 2, "loc": 0 }
                },
                {
                  "kept": false,
                  "gu": { "fid": 1, "codes": 1024, "scales": 64 },
                  "dn": { "fid": 2, "codes": 1024, "scales": 64 },
                  "off": 0,
                  "len": 2176
                }
              ]
            }
          ]
        }
        """
        let m = try JSONDecoder().decode(InklingSplitManifest.self, from: Data(json.utf8))
        XCTAssertEqual(m.kept_experts, 1059)
        XCTAssertEqual(m.cold_experts, 2013)
        XCTAssertEqual(m.page, 16384)
        XCTAssertEqual(m.l18?.layer_idx, 18)
        XCTAssertEqual(m.l18?.pkm.num_rows, 1_048_576)
        XCTAssertEqual(m.l18?.tree.trees.first?.num_leaves, 2273)
        XCTAssertEqual(m.layers.count, 1)
        XCTAssertTrue(m.layers[0].experts[0].kept)
        XCTAssertFalse(m.layers[0].experts[1].kept)
        XCTAssertNil(m.dual_routers)
    }

    func testDualRoutersManifestAndModeDetection() throws {
        let drJSON = """
        {
          "effort0_file": "routers_effort0.safetensors",
          "he_file": "steering.safetensors",
          "effort0_marker_ids": [200002, 200004, 34182, 279, 154554, 150628, 25, 220, 15, 200010],
          "bypass_l18_on_effort0": true
        }
        """
        let dr = try JSONDecoder().decode(InklingSplitManifest.DualRouters.self, from: Data(drJSON.utf8))
        XCTAssertEqual(dr.effort0_file, "routers_effort0.safetensors")
        XCTAssertEqual(dr.he_file, "steering.safetensors")
        XCTAssertEqual(dr.bypass_l18_on_effort0, true)

        let m = InklingSplitStore.defaultEffort0MarkerIds
        let pEffort0 = m + [200000, 200004, 42, 200010]
        let pSysEffort0 = [200002, 200004, 99, 200010] + m + [200000, 200004, 42, 200010]
        let pHigh = Array(m.dropLast()) + [13, 24, 200010, 200000, 200004, 42, 200010]
        let pSpoof = Array(m.dropLast()) + [13, 24, 200010, 200000, 200004] + m + [200010]

        XCTAssertEqual(InklingSplitStore.detectRouterMode(promptIds: pEffort0, dualRouters: dr), .effort0)
        XCTAssertEqual(InklingSplitStore.detectRouterMode(promptIds: pSysEffort0, dualRouters: dr), .effort0)
        XCTAssertEqual(InklingSplitStore.detectRouterMode(promptIds: pHigh, dualRouters: dr), .highEffort)
        XCTAssertEqual(InklingSplitStore.detectRouterMode(promptIds: pSpoof, dualRouters: dr), .highEffort)
        XCTAssertEqual(InklingSplitStore.detectRouterMode(promptIds: pEffort0, dualRouters: dr, override: .highEffort), .highEffort)
        XCTAssertEqual(InklingSplitStore.detectRouterMode(promptIds: pHigh, dualRouters: dr, override: .effort0), .effort0)
        XCTAssertEqual(InklingSplitStore.detectRouterMode(promptIds: pEffort0, dualRouters: nil), .highEffort)
    }

    func testStatsSubtractionAndMemoryHelper() {
        let a = InklingSplitStore.Stats(calls: 100, kept: 90, cached: 5, reads: 5, bytesRead: 10_000, readSeconds: 0.5, moeCalls: 48, l18Calls: 10, l18BytesRead: 8000, l18Seconds: 0.02)
        let b = InklingSplitStore.Stats(calls: 40, kept: 35, cached: 2, reads: 3, bytesRead: 6_000, readSeconds: 0.3, moeCalls: 16, l18Calls: 4, l18BytesRead: 3200, l18Seconds: 0.01)
        let d = a - b
        XCTAssertEqual(d.calls, 60)
        XCTAssertEqual(d.kept, 55)
        XCTAssertEqual(d.cached, 3)
        XCTAssertEqual(d.reads, 2)
        XCTAssertEqual(d.bytesRead, 4_000)
        XCTAssertEqual(d.l18Calls, 6)
        let mem = InklingMemoryInfo.footprintGB()
        XCTAssertGreaterThan(mem.current, 0)
        XCTAssertGreaterThanOrEqual(mem.peak, mem.current)
    }
}
