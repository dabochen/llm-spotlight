/** WebGPU device initialization with capability checks.
 *
 * Live mode requires:
 *   - navigator.gpu present (Chrome/Edge/Firefox-Nightly; Safari Tech Preview)
 *   - An adapter that returns a device
 *   - f32 storage buffer support (default — no special feature flags needed)
 *
 * `getGPU()` is idempotent: subsequent calls return the cached device.
 */

export interface GPUContext {
  device: GPUDevice;
  adapter: GPUAdapter;
}

export interface GPUInitError {
  reason: string;
  detail?: string;
}

let _ctx: GPUContext | null = null;
let _initPromise: Promise<GPUContext> | null = null;

export function isGPUSupported(): boolean {
  return typeof navigator !== "undefined" && !!navigator.gpu;
}

export async function getGPU(): Promise<GPUContext> {
  if (_ctx) return _ctx;
  if (_initPromise) return _initPromise;

  _initPromise = (async () => {
    if (!navigator.gpu) {
      throw { reason: "WebGPU not available", detail: "navigator.gpu is undefined. Try a recent Chrome, Edge, or Firefox Nightly. Safari requires Technology Preview." } as GPUInitError;
    }
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
    if (!adapter) {
      throw { reason: "No WebGPU adapter", detail: "navigator.gpu.requestAdapter() returned null. Your GPU or driver may not be supported." } as GPUInitError;
    }
    // Default maxStorageBufferBindingSize is 128 MB. GPT-2 small's wte is
    // 50257*768*4 = 147 MB, so the default fails to bind it. Request the
    // adapter's max for both limits — most modern GPUs support 1-4 GB.
    const aLim = adapter.limits;
    const requiredLimits: Record<string, number> = {};
    if (aLim.maxStorageBufferBindingSize > 134217728) {
      requiredLimits.maxStorageBufferBindingSize = aLim.maxStorageBufferBindingSize;
    }
    if ((aLim as any).maxBufferSize > 268435456) {
      requiredLimits.maxBufferSize = (aLim as any).maxBufferSize;
    }
    const device = await adapter.requestDevice({ requiredLimits });
    device.lost.then((info) => {
      console.error("[GPU] device lost:", info.message, info.reason);
      _ctx = null;
      _initPromise = null;
    });
    _ctx = { device, adapter };
    return _ctx;
  })();
  return _initPromise;
}

export function gpuInfo(ctx: GPUContext): { name: string; description: string } {
  // adapter.requestAdapterInfo is the spec way; not all browsers ship it yet.
  // Fall back to limits as a rough capability summary.
  const lim = ctx.device.limits;
  return {
    name: "WebGPU",
    description: `maxStorageBufferBindingSize=${lim.maxStorageBufferBindingSize}, maxBufferSize=${(lim as any).maxBufferSize ?? "?"}, maxComputeWorkgroupSizeX=${lim.maxComputeWorkgroupSizeX}`,
  };
}
