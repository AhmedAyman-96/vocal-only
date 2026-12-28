// Runs the SCNet vocal model on one segment: stereo samples in, vocal samples out.
export const N = 4096, HOP = 1024, T = 120, F = 2049, SEG = (T - 1) * HOP;

const cos = new Float64Array(N / 2), sin = new Float64Array(N / 2), rev = new Uint16Array(N);
for (let i = 0; i < N / 2; i++) { cos[i] = Math.cos(2 * Math.PI * i / N); sin[i] = -Math.sin(2 * Math.PI * i / N); }
for (let i = 0; i < N; i++) { let r = 0; for (let b = 0; b < 12; b++) r |= (i >> b & 1) << (11 - b); rev[i] = r; }

// In-place radix-2 FFT. Swapping re and im gives the inverse.
function fft(re, im) {
  for (let i = 0; i < N; i++) { const j = rev[i]; if (j > i) { let t = re[i]; re[i] = re[j]; re[j] = t; t = im[i]; im[i] = im[j]; im[j] = t; } }
  for (let size = 2; size <= N; size <<= 1) {
    const half = size >> 1, step = N / size;
    for (let i = 0; i < N; i += size) for (let j = 0, k = 0; j < half; j++, k += step) {
      const a = i + j, b = a + half, c = cos[k], s = sin[k];
      const x = re[b] * c - im[b] * s, y = re[b] * s + im[b] * c;
      re[b] = re[a] - x; im[b] = im[a] - y; re[a] += x; im[a] += y;
    }
  }
}

const re = new Float64Array(N), im = new Float64Array(N), P = N / 2;
const at = i => i < 0 ? -i : i >= SEG ? 2 * SEG - 2 - i : i;   // reflect at both ends

// Left and right travel as the real and imaginary part of one FFT.
export function forward(L, R) {
  const out = new Float32Array(4 * F * T), g = 1 / 64 / 2;      // 1/sqrt(N), halved for the split
  for (let t = 0; t < T; t++) {
    const o = t * HOP - P;
    for (let i = 0; i < N; i++) { const j = at(o + i); re[i] = L[j]; im[i] = R[j]; }
    fft(re, im);
    for (let f = 0; f < F; f++) {
      const m = (N - f) % N, p = f * T + t;
      out[p] = (re[f] + re[m]) * g;
      out[F * T + p] = (im[f] - im[m]) * g;
      out[2 * F * T + p] = (im[f] + im[m]) * g;
      out[3 * F * T + p] = (re[m] - re[f]) * g;
    }
  }
  return out;
}

export function inverse(S) {
  const L = new Float32Array(SEG), R = new Float32Array(SEG), cnt = new Uint8Array(SEG), q = F * T;
  for (let t = 0; t < T; t++) {
    for (let f = 0; f < F; f++) {
      const p = f * T + t, edge = f === 0 || f === N / 2;
      const a = S[p], b = edge ? 0 : S[q + p], c = S[2 * q + p], d = edge ? 0 : S[3 * q + p];
      re[f] = a - d; im[f] = b + c;
      if (!edge) { re[N - f] = a + d; im[N - f] = c - b; }
    }
    fft(im, re);
    const o = t * HOP - P;
    for (let i = Math.max(0, -o), e = Math.min(N, SEG - o); i < e; i++) { L[o + i] += re[i] / 64; R[o + i] += im[i] / 64; cnt[o + i]++; }
  }
  for (let i = 0; i < SEG; i++) { L[i] /= cnt[i]; R[i] /= cnt[i]; }
  return [L, R];
}

export async function load(ort, wasm, model, threads = 1) {
  ort.env.wasm.wasmBinary = wasm;
  ort.env.wasm.numThreads = threads;
  ort.env.logLevel = 'error';
  const s = await ort.InferenceSession.create(model, { executionProviders: ['wasm'], graphOptimizationLevel: 'all', enableCpuMemArena: false, enableMemPattern: false });
  return async (L, R) => {
    const x = new ort.Tensor('float32', forward(L, R), [1, 4, F, T]);
    const { v } = await s.run({ mix_spec: x });
    return inverse(v.data);
  };
}
