import Foundation
import MLX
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

    func testUnifiedCrossLayerCacheAndAllColdExecution() throws {
        let dir = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let h = 256, page = 4096
        let codeBytes = h * h * 2 / 8
        let size = 3 * (codeBytes + h * 2)
        var layers = [[String: Any]]()
        for layer in 0 ..< 2 {
            var data = Data()
            var experts = [[String: Any]]()
            for eid in 0 ..< 3 {
                data.append(Data(count: (page - data.count % page) % page))
                let off = data.count
                func writeSide(_ rows: Int) -> [String: Int] {
                    let count = rows * h * 2 / 8
                    data.append(Data(repeating: UInt8(1 + layer * 3 + eid), count: count))
                    let scales = [Float16](repeating: 1.0 / 32, count: rows)
                    scales.withUnsafeBytes { data.append(contentsOf: $0) }
                    return ["fid": 4, "codes": count, "scales": rows * 2]
                }
                let gu = writeSide(2 * h)
                let dn = writeSide(h)
                experts.append(["kept": false, "off": off, "len": size, "gu": gu, "dn": dn])
            }
            let name = "layer_0\(layer)_cold.bin"
            try data.write(to: dir.appending(path: name))
            layers.append(["cold_file": name, "experts": experts, "kept": []])
        }
        let doc: [String: Any] = [
            "format": "inkling2-split-v2", "page": page, "hot_k": 0, "unified_lru": true,
            "kept_experts": 0, "kept_bytes": 0, "cold_experts": 6, "cold_bytes": size * 6,
            "cache_bytes": size * 2, "layers": layers,
            "embed": ["file": "embed_int8.bin", "rows": 1, "dim": h, "scales_offset": h],
        ]
        try JSONSerialization.data(withJSONObject: doc).write(to: dir.appending(path: "split.json"))
        let store = try InklingSplitStore(directory: dir)
        XCTAssertEqual(store.manifest.hot_k, 0)
        XCTAssertEqual(store.manifest.unified_lru, true)
        let first = store.fetch(layer: 0, eid: 0, pinned: []).0
        weak var victim: InklingSplitStore.Entry?
        victim = store.fetch(layer: 1, eid: 0, pinned: []).0
        XCTAssertNotNil(victim)
        XCTAssertTrue(store.lookupCached(layer: 0, eid: 0) === first)
        _ = store.fetch(layer: 1, eid: 1, pinned: [])
        XCTAssertNil(victim)
        XCTAssertNil(store.lookupCached(layer: 1, eid: 0))
        XCTAssertEqual(first.gu.codes.asArray(UInt32.self).first, 0x01010101)
        _ = store.fetch(layer: 0, eid: 1, pinned: [0])
        XCTAssertNil(store.lookupCached(layer: 1, eid: 1))
        _ = store.fetch(layer: 0, eid: 2, pinned: [0, 1])
        XCTAssertNil(store.lookupCached(layer: 0, eid: 2))
        XCTAssertTrue(store.lookupCached(layer: 0, eid: 0) === first)
        XCTAssertNotNil(store.lookupCached(layer: 0, eid: 1))
        XCTAssertEqual(store.cachePeakBytes, size * 2)
        store.clearCache()
        store.resetStats()
        XCTAssertEqual(store.cacheBytes, 0)

        let config = """
        {
          "hidden_size": 256, "intermediate_size": 256, "num_hidden_layers": 2, "vocab_size": 1,
          "num_attention_heads": 4, "num_key_value_heads": 4, "head_dim": 64,
          "d_rel": 16, "rel_extent": 32, "log_scaling_n_floor": 4, "log_scaling_alpha": 0.1,
          "rms_norm_eps": 1e-6, "qk_l2_clip_threshold": 22.6, "rel_l2_clip_threshold": 8,
          "local_layer_ids": [0], "final_logit_softcapping": 30, "sliding_window_size": 8,
          "n_layers_per_attn_res_block": 2, "n_routed_experts": 3, "num_experts_per_tok": 2,
          "mlp_gate_softcap": 4, "mlp_up_softcap": 25, "route_scale": 1
        }
        """
        let cfg = try JSONDecoder().decode(Inkling2Config.self, from: Data(config.utf8))
        let signs = MLXArray.ones([h])
        let moe = InklingSplitMoE(
            layer: 0, arrays: ["gu_signs_in": signs, "dn_signs_in": signs],
            luts: ["rtr2": MLXArray.ones([4096]).asType(.float16)],
            routerW: MLXArray.zeros([3, h]), routerBias: MLXArray([Float(1), 0, -1]),
            cfg: cfg, store: store
        )
        let input = MLXArray.ones([1, 1, h])
        let cold = moe(input).asArray(Float.self)
        let warm = moe(input).asArray(Float.self)
        XCTAssertEqual(cold.count, h)
        XCTAssertTrue(cold.allSatisfy { $0.isFinite && $0 != 0 })
        XCTAssertEqual(cold, warm)
        XCTAssertEqual(store.stats.reads, 2)
        XCTAssertEqual(store.stats.bytesRead, size * 2)
        XCTAssertEqual(store.stats.cached, 2)
        XCTAssertEqual(store.stats.kept, 0)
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
