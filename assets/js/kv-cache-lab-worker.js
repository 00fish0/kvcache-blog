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

  function runWorkerJob(message, onProgress) {
    ensureBrowserScripts(message || {});
    const lab = labModule();
    let trace;
    try {
      trace =
        message.uploadText != null
          ? lab.parseUploadedTrace(message.uploadText, message.uploadOptions || {})
          : lab.generateTrace(message.preset, message.params, message.seed);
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

  function handleMessage(message, postResult) {
    if (!message || message.type !== "run") return;
    try {
      const onProgress = (completed, total) =>
        postResult({ type: "progress", jobId: message.jobId, completed, total });
      postResult({ type: "result", jobId: message.jobId, result: runWorkerJob(message, onProgress) });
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
