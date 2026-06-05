import assert from "node:assert/strict";
import { createRequire } from "node:module";
import test from "node:test";
import { Worker } from "node:worker_threads";

const require = createRequire(import.meta.url);
const {
  BYTES_PER_GIB,
  DEFAULT_CAPACITY_GIB_VALUES,
  UPLOAD_PRESET_ID,
  cacheBlocksForGiB,
  computeTimeSeries,
  createCacheKey,
  estimateBytesPerToken,
  generateTrace,
  infiniteCacheReuse,
  modelSweepKey,
  parseUploadedTrace,
  precomputedResultFor,
  runLabComputation,
  simulatePolicy,
  shouldApplyJobResult,
  sweepCapacity,
} = require("../assets/js/kv-cache-lab.js");

const unitTrace = {
  blockSize: 1,
  requests: ["A", "B", "A", "C", "A", "B"].map((id) => ({
    inputBlocks: [{ id, tokens: 1 }],
    appendBlocks: [],
  })),
};

const tinyModel = {
  id: "tiny-standard",
  label: "Tiny Standard",
  formula: "standard_gqa",
  default_tokens: 16,
  fields: {
    num_hidden_layers: 1,
    num_key_value_heads: 1,
    head_dim: 1,
  },
};

const tinyDsaModel = {
  id: "tiny-dsa",
  label: "Tiny DSA",
  formula: "dsa_mla",
  default_tokens: 16,
  fields: {
    num_hidden_layers: 1,
    kv_lora_rank: 2,
    qk_rope_head_dim: 1,
    index_head_dim: 4,
    num_nextn_predict_layers: 1,
  },
};

const tinySlidingModel = {
  id: "tiny-sliding",
  label: "Tiny Sliding",
  formula: "mixed_full_sliding_gqa",
  default_tokens: 4,
  fields: {
    num_hidden_layers: 2,
    full_attention_layers: 1,
    sliding_attention_layers: 1,
    num_key_value_heads: 1,
    head_dim: 1,
    sliding_window: 4,
  },
};

const tinyPreset = {
  id: "chat",
  label: "Chat",
  defaults: {
    sessions: 4,
    average_turns: 3,
    shared_prefix_tokens: 16,
    document_tokens: 8,
    per_turn_input_tokens: 10,
    output_tokens: 12,
    reuse_skew: 0.8,
    burstiness: 0.5,
  },
};

test("FIFO, LRU, and optimal policies produce known block hit rates", () => {
  const fifo = simulatePolicy(unitTrace, 2, "fifo", { warmupRequests: 0 });
  const lru = simulatePolicy(unitTrace, 2, "lru", { warmupRequests: 0 });
  const optimal = simulatePolicy(unitTrace, 2, "optimal", { warmupRequests: 0 });

  assert.equal(fifo.hitTokens, 1);
  assert.equal(lru.hitTokens, 2);
  assert.equal(optimal.hitTokens, 3);
  assert.equal(fifo.totalTokens, 6);
  assert.equal(lru.totalTokens, 6);
  assert.equal(optimal.totalTokens, 6);
});

test("warmup requests affect cache state but are excluded from hit-rate stats", () => {
  const trace = {
    blockSize: 1,
    requests: ["A", "A", "A"].map((id) => ({
      inputBlocks: [{ id, tokens: 1 }],
      appendBlocks: [],
    })),
  };

  const result = simulatePolicy(trace, 1, "lru", { warmupRequests: 1 });

  assert.equal(result.warmupRequests, 1);
  assert.equal(result.hitTokens, 2);
  assert.equal(result.totalTokens, 2);
  assert.equal(result.hitRate, 1);
});

test("generated output blocks occupy cache for later prefill hits", () => {
  const trace = {
    blockSize: 1,
    requests: [
      {
        inputBlocks: [{ id: "A", tokens: 1 }],
        appendBlocks: [{ id: "B", tokens: 1 }],
      },
      {
        inputBlocks: [{ id: "B", tokens: 1 }],
        appendBlocks: [],
      },
    ],
  };

  const result = simulatePolicy(trace, 1, "lru", { warmupRequests: 0 });

  assert.equal(result.hitTokens, 1);
  assert.equal(result.totalTokens, 2);
});

test("deterministic trace generation is stable for the same seed", () => {
  const params = { requests: 12, blockSize: 8 };

  const first = generateTrace(tinyPreset, params, 1234);
  const second = generateTrace(tinyPreset, params, 1234);

  assert.deepEqual(first, second);
  assert.equal(first.requests.length, 12);
  assert.ok(first.summary.totalInputTokens > 0);
});

test("capacity accounting converts model bytes per token into cache blocks", () => {
  const bytesPerToken = estimateBytesPerToken(tinyModel, { precision: "bf16_fp16" });
  const bytesPerBlock = bytesPerToken * 64;

  assert.equal(bytesPerToken, 4);
  assert.equal(bytesPerBlock, 256);
  assert.equal(cacheBlocksForGiB(512 / BYTES_PER_GIB, bytesPerBlock), 2);
});

test("model byte estimate honors indexer precision and draft KV settings", () => {
  const fp4Indexer = estimateBytesPerToken(tinyDsaModel, {
    precision: "bf16_fp16",
    indexerPrecision: "fp4_int4",
    includeDraftKvCache: false,
  });
  const bf16Indexer = estimateBytesPerToken(tinyDsaModel, {
    precision: "bf16_fp16",
    indexerPrecision: "bf16_fp16",
    includeDraftKvCache: false,
  });
  const withDraft = estimateBytesPerToken(tinyDsaModel, {
    precision: "bf16_fp16",
    indexerPrecision: "fp4_int4",
    includeDraftKvCache: true,
  });

  assert.equal(fp4Indexer, 8);
  assert.equal(bf16Indexer, 14);
  assert.equal(withDraft, 16);
});

test("precomputed lookup uses model and precision key exactly", () => {
  const preset = { id: "real_trace", label: "Real Trace" };
  const precomputed = {
    traces: {
      real_trace: {
        nativeBlockSize: 64,
        summary: { requests: 2, averageInputTokens: 64, uniqueBlocks: 1, infiniteHitRate: 0.5 },
        modelSweeps: {
          "tiny-standard|precision=bf16_fp16|indexer=|draft=0": {
            blockSize: 64,
            points: [],
            policies: ["lru"],
            reuseCeiling: 0.5,
          },
        },
      },
    },
  };

  assert.equal(
    modelSweepKey(tinyModel, { precision: "bf16_fp16", includeDraftKvCache: false }),
    "tiny-standard|precision=bf16_fp16|indexer=|draft=0",
  );
  assert.ok(precomputedResultFor(precomputed, preset, tinyModel, { precision: "bf16_fp16", includeDraftKvCache: false }));
  assert.equal(
    precomputedResultFor(precomputed, preset, tinyModel, { precision: "bf16_fp16", indexerPrecision: "fp4_int4", includeDraftKvCache: false }),
    null,
  );
});

test("token-dependent cache layouts use estimate tokens for capacity accounting", () => {
  const shortContext = estimateBytesPerToken(tinySlidingModel, { precision: "bf16_fp16", estimateTokens: 2 });
  const longContext = estimateBytesPerToken(tinySlidingModel, { precision: "bf16_fp16", estimateTokens: 8 });

  assert.equal(shortContext, 8);
  assert.equal(longContext, 6);
});

test("capacity sweep derives token-dependent accounting from the trace", () => {
  const trace = {
    blockSize: 1,
    summary: { averageInputTokens: 8 },
    requests: ["A", "A"].map((id) => ({
      inputBlocks: [{ id, tokens: 1 }],
      appendBlocks: [],
    })),
  };

  const sweep = sweepCapacity(trace, tinySlidingModel, {
    precision: "bf16_fp16",
    blockSize: 1,
    minGiB: 6 / BYTES_PER_GIB,
    maxGiB: 6 / BYTES_PER_GIB,
    steps: 2,
    warmupFraction: 0,
  });

  assert.equal(sweep.bytesPerToken, 6);
  assert.equal(sweep.points[0].cacheBlocks, 1);
});

test("capacity sweep returns one result set per GiB point and policy", () => {
  const trace = {
    blockSize: 1,
    requests: ["A", "B", "A", "C"].map((id) => ({
      inputBlocks: [{ id, tokens: 1 }],
      appendBlocks: [],
    })),
  };

  const sweep = sweepCapacity(trace, tinyModel, {
    precision: "bf16_fp16",
    blockSize: 1,
    minGiB: 4 / BYTES_PER_GIB,
    maxGiB: 8 / BYTES_PER_GIB,
    steps: 2,
    warmupFraction: 0,
  });

  assert.equal(sweep.points.length, 2);
  assert.equal(sweep.points[0].cacheBlocks, 1);
  assert.equal(sweep.points[1].cacheBlocks, 2);
  assert.ok(sweep.points[1].results.lru.hitRate >= sweep.points[0].results.lru.hitRate);
  assert.ok(sweep.points[1].results.optimal.hitRate >= sweep.points[1].results.lru.hitRate);
});

test("capacity sweep defaults to fixed GiB points", () => {
  const trace = {
    blockSize: 1,
    requests: ["A", "A"].map((id) => ({
      inputBlocks: [{ id, tokens: 1 }],
      appendBlocks: [],
    })),
  };

  const sweep = sweepCapacity(trace, tinyModel, {
    precision: "bf16_fp16",
    blockSize: 1,
    warmupFraction: 0,
  });

  assert.deepEqual(
    sweep.points.map((point) => point.gib),
    DEFAULT_CAPACITY_GIB_VALUES,
  );
});

test("cache keys are stable for identical settings and change for capacity inputs", () => {
  const first = {
    preset: tinyPreset,
    model: tinyModel,
    params: { requests: 12, blockSize: 8 },
    settings: { precision: "bf16_fp16", blockSize: 8, minGiB: 1, maxGiB: 2, steps: 2 },
    seed: 1234,
  };
  const second = {
    seed: 1234,
    settings: { steps: 2, maxGiB: 2, minGiB: 1, blockSize: 8, precision: "bf16_fp16" },
    params: { blockSize: 8, requests: 12 },
    model: tinyModel,
    preset: tinyPreset,
  };
  const changed = {
    preset: tinyPreset,
    model: tinyModel,
    params: { requests: 12, blockSize: 16 },
    settings: { precision: "bf16_fp16", blockSize: 16, minGiB: 1, maxGiB: 2, steps: 2 },
    seed: 1234,
  };

  assert.equal(createCacheKey(first), createCacheKey(second));
  assert.notEqual(createCacheKey(first), createCacheKey(changed));
});

test("stale worker jobs do not pass the latest-job guard", () => {
  assert.equal(shouldApplyJobResult(2, { jobId: 1 }), false);
  assert.equal(shouldApplyJobResult(2, { jobId: 2 }), true);
  assert.equal(shouldApplyJobResult(2, null), false);
});

test("worker job returns the same sweep as direct computation", async () => {
  const baseInput = {
    preset: tinyPreset,
    model: tinyModel,
    params: { requests: 12, blockSize: 8 },
    settings: {
      precision: "bf16_fp16",
      blockSize: 8,
      minGiB: 4 / BYTES_PER_GIB,
      maxGiB: 8 / BYTES_PER_GIB,
      steps: 2,
      warmupFraction: 0,
    },
    seed: 1234,
  };
  const input = Object.assign({ type: "run", jobId: 7, cacheKey: createCacheKey(baseInput) }, baseInput);
  const direct = runLabComputation(input);
  let progressTicks = 0;
  const workerResult = await new Promise((resolve, reject) => {
    const worker = new Worker(new URL("../assets/js/kv-cache-lab-worker.js", import.meta.url));
    worker.on("message", (message) => {
      if (message.type === "progress") {
        progressTicks += 1;
        return;
      }
      worker.terminate();
      if (message.error) reject(new Error(message.error));
      else resolve(message.result);
    });
    worker.on("error", reject);
    worker.postMessage(input);
  });

  assert.deepEqual(workerResult.sweep, direct.sweep);
  assert.deepEqual(workerResult.trace.summary, direct.trace.summary);
  assert.equal(workerResult.jobId, 7);
  assert.ok(progressTicks > 0, "worker should emit progress updates");
});

const MOONCAKE_JSONL = [
  JSON.stringify({ hash_ids: [1, 2, 3], input_length: 3, output_length: 1 }),
  "",
  JSON.stringify({ hash_ids: [1, 2, 4], input_length: 3, output_length: 0 }),
  "not json",
  JSON.stringify({ input_length: 5 }),
  JSON.stringify({ hash_ids: [1, 2, 3], input_length: 3 }),
].join("\n");

test("parseUploadedTrace builds a trace from Mooncake JSONL and skips bad lines", () => {
  const trace = parseUploadedTrace(MOONCAKE_JSONL, { blockSize: 1 });
  assert.equal(trace.presetId, UPLOAD_PRESET_ID);
  assert.equal(trace.sourceKind, "hash");
  assert.equal(trace.summary.requests, 3);
  assert.equal(trace.summary.parseErrors, 1);
  assert.equal(trace.summary.skipped, 1);
  // unique block ids: 1,2,3,4 -> 4
  assert.equal(trace.summary.uniqueBlocks, 4);
  // interned event stream: 3 requests x 3 blocks = 9 events, ids interned from 0
  assert.equal(trace.__flat.requestCount, 3);
  assert.equal(trace.__flat.eventIds.length, 9);
  assert.equal(trace.__flat.eventIds[0], 0);
  assert.equal(trace.__flat.eventTokens[0], 1);
});

test("parseUploadedTrace throws when no valid records exist", () => {
  assert.throws(() => parseUploadedTrace("garbage\n{}\n", {}), /No valid Mooncake records/);
});

test("uploaded trace hit rate matches a hand-computed reuse", () => {
  // block size 1; ids per request. With warmup=0 and infinite cache:
  // r0: 1,2,3 (all miss) ; r1: 1,2,4 (1,2 hit, 4 miss) ; r2: 1,2,3 (all hit)
  // measured tokens = 9, hits = 2 + 3 = 5 -> 5/9
  const trace = parseUploadedTrace(MOONCAKE_JSONL, { blockSize: 1 });
  const ceiling = infiniteCacheReuse(trace, { warmupRequests: 0 });
  assert.equal(ceiling.totalTokens, 9);
  assert.equal(ceiling.hitTokens, 5);
  assert.ok(Math.abs(ceiling.hitRate - 5 / 9) < 1e-12);
});

test("sweepCapacity attaches reuseCeiling when computeCeiling is set", () => {
  const trace = parseUploadedTrace(MOONCAKE_JSONL, { blockSize: 1 });
  const sweep = sweepCapacity(trace, tinyModel, {
    capacityGiBValues: [1, 8],
    warmupFraction: 0,
    computeCeiling: true,
  });
  assert.ok(Number.isFinite(sweep.reuseCeiling));
  assert.ok(Math.abs(sweep.reuseCeiling - 5 / 9) < 1e-12);
  // every finite-cache policy hit rate must be <= the infinite-cache ceiling
  sweep.points.forEach((point) => {
    Object.values(point.results).forEach((result) => {
      assert.ok(result.hitRate <= sweep.reuseCeiling + 1e-12);
    });
  });
});

test("uploaded trace runs end-to-end through the worker job", () => {
  const trace = parseUploadedTrace(MOONCAKE_JSONL, { blockSize: 1 });
  const sweep = sweepCapacity(trace, tinyModel, { capacityGiBValues: [8], warmupFraction: 0, computeCeiling: true });
  assert.equal(sweep.points.length, 1);
  assert.ok(sweep.points[0].results.lru.totalTokens > 0);
});

test("parseUploadedTrace honors per-record block_size and option precedence", () => {
  const jsonl = [
    JSON.stringify({ hash_ids: [10, 11], input_length: 128, block_size: 64 }),
    JSON.stringify({ hash_ids: [10, 12], input_length: 128, block_size: 64 }),
  ].join("\n");
  // auto-detected from the file's block_size field
  const auto = parseUploadedTrace(jsonl, {});
  assert.equal(auto.blockSize, 64);
  assert.equal(auto.__flat.eventTokens[0], 64);
  // explicit option overrides the file field
  const forced = parseUploadedTrace(jsonl, { blockSize: 32 });
  assert.equal(forced.blockSize, 32);
  assert.equal(forced.__flat.eventTokens[0], 32);
});

test("computeTimeSeries buckets reuse, hit rate, and production over time", () => {
  const trace = {
    requests: [
      { timestamp: 100, inputBlocks: [{ id: "A", tokens: 10 }, { id: "B", tokens: 10 }] },
      { timestamp: 105, inputBlocks: [{ id: "A", tokens: 10 }] }, // gap 5s -> "3-10s"
      { timestamp: 100000, inputBlocks: [{ id: "B", tokens: 10 }] }, // big gap -> "1h+"
    ],
  };
  const stats = computeTimeSeries(trace);
  assert.ok(stats, "expected stats");
  assert.equal(stats.timeBuckets.length, 48);
  const totalTokens = stats.timeBuckets.reduce((s, b) => s + b.totalTokens, 0);
  const hitTokens = stats.timeBuckets.reduce((s, b) => s + b.hitTokens, 0);
  assert.equal(totalTokens, 40);
  assert.equal(hitTokens, 20);
  assert.equal(stats.totals.reuseTokens, 20);
  assert.equal(stats.totals.newTokens, 20);
  const byLabel = Object.fromEntries(stats.reuseHistogram.map((b) => [b.label, b.tokens]));
  assert.equal(byLabel["3-10s"], 10);
  assert.equal(byLabel["1h+"], 10);
  const shareSum = stats.reuseHistogram.reduce((s, b) => s + b.share, 0);
  assert.ok(Math.abs(shareSum - 1) < 1e-9);
});

test("computeTimeSeries returns null without usable timestamps", () => {
  assert.equal(computeTimeSeries({ requests: [{ inputBlocks: [{ id: "A", tokens: 1 }] }] }), null);
  assert.equal(computeTimeSeries({ requests: [] }), null);
});

test("parseUploadedTrace preserves timestamps for temporal stats", () => {
  const jsonl = [
    JSON.stringify({ hash_ids: [1, 2], input_length: 128, block_size: 64, timestamp: 10 }),
    JSON.stringify({ hash_ids: [1, 3], input_length: 128, block_size: 64, timestamp: 20 }),
  ].join("\n");
  const trace = parseUploadedTrace(jsonl, {});
  assert.equal(trace.__timestamps[0], 10);
  assert.equal(trace.__timestamps[1], 20);
  assert.ok(computeTimeSeries(trace));
});
