const IDLE_TIMEOUT_MS = 15_000;
const TRANSFER_TIMEOUT_MS = 180_000;

// Protect both the response headers and body. A slow link can keep making
// progress past the idle limit, while even a continuous trickle is bounded.
export async function downloadAsset(url, format, {
  onProgress, idleMs = IDLE_TIMEOUT_MS, maxMs = TRANSFER_TIMEOUT_MS,
} = {}) {
  const abort = new AbortController();
  let lastByte = performance.now();
  let idle = setTimeout(checkIdle, idleMs);
  const deadline = setTimeout(() => abort.abort(new Error("The download took too long.")), maxMs);

  function checkIdle() {
    const remaining = idleMs - (performance.now() - lastByte);
    if (remaining > 0) idle = setTimeout(checkIdle, remaining);
    else abort.abort(new Error("The download stopped responding."));
  }

  try {
    const response = await fetch(url, { signal: abort.signal });
    if (!response.ok) throw new Error(`Download failed (HTTP ${response.status}).`);
    if (!response.body) throw new Error("The download was empty.");
    let received = 0;
    const stream = response.body.pipeThrough(new TransformStream({
      transform(chunk, output) {
        if (chunk.byteLength) {
          lastByte = performance.now();
          received += chunk.byteLength;
          onProgress?.(received);
        }
        output.enqueue(chunk);
      },
    }));
    const payload = new Response(stream, { headers: response.headers });
    return format === "blob" ? await payload.blob() : await payload.arrayBuffer();
  } catch (error) {
    abort.abort(error);
    throw abort.signal.reason;
  } finally {
    clearTimeout(idle);
    clearTimeout(deadline);
  }
}
