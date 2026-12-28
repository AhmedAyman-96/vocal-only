import * as ort from './ort.js';
import { load } from './engine.js';
let run;
onmessage = async ({ data: d }) => {
  try {
    if (d.model) { run = await load(ort, d.wasm, new Uint8Array(d.model)); postMessage({ ready: 1 }); return; }
    const [L, R] = await run(d.L, d.R);
    postMessage({ i: d.i, L, R }, [L.buffer, R.buffer]);
  } catch (e) { postMessage({ error: String(e && e.message || e).slice(0, 200) }); }
};
