const canvas = new OffscreenCanvas(1, 1);
const context = canvas.getContext("2d", { alpha: false });
self.postMessage({ ready: Boolean(context) });

self.onmessage = async ({ data: bitmap }) => {
  try {
    if (canvas.width !== bitmap.width || canvas.height !== bitmap.height) {
      canvas.width = bitmap.width;
      canvas.height = bitmap.height;
    }
    const start = performance.now();
    context.drawImage(bitmap, 0, 0);
    const encodedAt = performance.now();
    const blob = await canvas.convertToBlob({ type: "image/jpeg", quality: 0.78 });
    self.postMessage({ blob, worker_draw_ms: encodedAt - start, jpeg_ms: performance.now() - encodedAt });
  } catch {
    self.postMessage({ error: "worker_encode_failed" });
  } finally {
    bitmap.close();
  }
};
