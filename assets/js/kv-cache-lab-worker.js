(function (root) {
  "use strict";

  function labModule() {
    if (root.KVCacheLab) return root.KVCacheLab;
    if (typeof require === "function") return require("./kv-cache-lab.js");
    throw new Error("KVCacheLab is not loaded");
  }

  function ensureBrowserScripts(message) {
    if (root.KVCacheLab) return;
    if (typeof importScripts !== "function") return;
    if (!message.calculatorScriptUrl || !message.labScriptUrl) {
      throw new Error("Worker script URLs are missing");
    }
    importScripts(message.calculatorScriptUrl, message.labScriptUrl);
  }

  function slimTrace(trace) {
    // The UI only needs summary-level fields; shipping the full requests array
    // (hundreds of thousands of block objects for a real trace) back across the
    // worker boundary is needless structured-clone and memory cost.
    return {
      presetId: trace.presetId,
      presetLabel: trace.presetLabel,
      sourceKind: trace.sourceKind,
      blockSize: trace.blockSize,
      sourceBlockSizeNote: trace.sourceBlockSizeNote,
      summary: trace.summary || {},
      requestCount: Array.isArray(trace.requests) ? trace.requests.length : (trace.summary && trace.summary.requests) || 0,
    };
  }

  // Turn a job message into a trace. A File is stream-parsed (gzip-decompressed
  // on the fly) so multi-GB / .gz uploads never materialize as one string;
  // legacy uploadText and synthetic presets stay supported.
  async function parseTraceFromMessage(lab, message, onParseProgress) {
    if (message.uploadFile) {
      let onBytes = null;
      if (onParseProgress) {
        let seen = 0;
        onBytes = (n) => {
          seen += n;
          onParseProgress(seen, message.fileSize || 0);
        };
      }
      const stream = lab.createTraceTextStream(message.uploadFile, !!message.gzip, onBytes);
      const opts = Object.assign({}, message.uploadOptions || {});
      if (message.maxEvents) opts.maxEvents = message.maxEvents;
      return lab.parseUploadedTraceStreaming(stream, opts);
    }
    if (message.uploadText != null) {
      return lab.parseUploadedTrace(message.uploadText, message.uploadOptions || {});
    }
    return lab.generateTrace(message.preset, message.params, message.seed);
  }

  async function runWorkerJob(message, onProgress) {
    ensureBrowserScripts(message || {});
    const lab = labModule();
    let trace;
    try {
      trace = await parseTraceFromMessage(lab, message);
    } catch (error) {
      throw new Error(`parse: ${(error && error.message) || error}`);
    }
    let sweep;
    try {
      sweep = lab.sweepCapacity(trace, message.model, message.settings || {}, onProgress);
    } catch (error) {
      throw new Error(`sweep: ${(error && error.message) || error}`);
    }
    let timeStats = null;
    try {
      timeStats = typeof lab.computeTimeSeries === "function" ? lab.computeTimeSeries(trace) : null;
    } catch (error) {
      timeStats = null;
    }
    return {
      jobId: message.jobId,
      cacheKey: message.cacheKey,
      preset: message.preset || { id: trace.presetId, label: trace.presetLabel },
      trace: slimTrace(trace),
      sweep,
      timeStats,
    };
  }

  // Per-worker plan cache for the pool protocol: the plan is shipped once per
  // trace key, then reused across every simulate task that worker is given.
  let cachedPlan = null;
  let cachedTraceKey = null;

  async function handleMessage(message, postResult) {
    if (!message) return;
    try {
      ensureBrowserScripts(message);
      const lab = labModule();
      if (message.type === "run") {
        const onProgress = (completed, total) =>
          postResult({ type: "progress", jobId: message.jobId, completed, total });
        postResult({ type: "result", jobId: message.jobId, result: await runWorkerJob(message, onProgress) });
        return;
      }
      if (message.type === "analyze") {
        const onParseProgress = (bytes, total) =>
          postResult({ type: "progress", jobId: message.jobId, phase: "parse", bytes, total });
        const trace = await parseTraceFromMessage(lab, message, onParseProgress);
        const analysis = lab.analyzeTrace(trace, { warmupFraction: message.warmupFraction });
        cachedPlan = analysis.plan;
        cachedTraceKey = message.traceKey;
        postResult({
          type: "analyzed",
          jobId: message.jobId,
          traceKey: message.traceKey,
          planBuffers: analysis.planBuffers,
          meta: analysis.meta,
          ceiling: analysis.ceiling,
          timeStats: analysis.timeStats,
        });
        return;
      }
      if (message.type === "simulate") {
        if (message.plan) {
          cachedPlan = lab.planFromBuffers(message.plan);
          cachedTraceKey = message.traceKey;
        }
        if (!cachedPlan || cachedTraceKey !== message.traceKey) {
          postResult({ type: "error", jobId: message.jobId, error: "plan-miss" });
          return;
        }
        postResult({
          type: "simulated",
          jobId: message.jobId,
          result: lab.simulatePlanPolicy(cachedPlan, message.cacheBlocks, message.policy),
        });
        return;
      }
    } catch (error) {
      postResult({
        type: "error",
        jobId: message.jobId,
        error: (error && error.message) || String(error),
        stack: (error && error.stack) || null,
      });
    }
  }

  if (typeof self !== "undefined" && typeof self.addEventListener === "function") {
    self.addEventListener("message", (event) => {
      handleMessage(event.data, (payload) => self.postMessage(payload));
    });
  }

  if (typeof module === "object" && module.exports) {
    module.exports = { runWorkerJob };
    try {
      const workerThreads = require("node:worker_threads");
      if (!workerThreads.isMainThread && workerThreads.parentPort) {
        workerThreads.parentPort.on("message", (message) => {
          handleMessage(message, (payload) => workerThreads.parentPort.postMessage(payload));
        });
      }
    } catch (error) {
      // Browser builds and plain CommonJS imports do not need worker_threads.
    }
  }
})(typeof globalThis !== "undefined" ? globalThis : this);
