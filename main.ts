// png-squeeze entry v2: lossless PNG re-encoder with an optimal-parse deflate.
// Reads each screenshot (stored RGBA PNG) and re-encodes it in the smallest form found by a
// deterministic pipeline: colour-type reduction (palette / grey / RGB / tRNS key), per-row
// filter candidates screened with zlib level 6, finalists finished with zlib level 9 trials,
// and the winner's filtered data also compressed by a built-in optimal-parse deflate
// (greedy parse for statistics, then iterated shortest-path parsing against the symbol costs,
// emitted with per-block dynamic or fixed Huffman codes, whichever is smaller per block).
// The smaller of the zlib and optimal-parse streams is written. Only Node built-ins;
// no clock, no randomness: two runs write identical bytes.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { constants, deflateSync, inflateSync } from 'node:zlib';

// ---------- PNG primitives ----------
const CRC_TABLE = (() => {
  const t = new Int32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    t[n] = c;
  }
  return t;
})();
function crc32(bytes, start = 0, end = bytes.length) {
  let c = -1;
  for (let i = start; i < end; i++) c = CRC_TABLE[(c ^ bytes[i]) & 0xff] ^ (c >>> 8);
  return (c ^ -1) >>> 0;
}
const ascii = (s) => Uint8Array.from(s, (ch) => ch.charCodeAt(0));
export function pngOf(chunks) {
  let size = 8;
  for (const [, data] of chunks) size += 12 + data.length;
  const out = new Uint8Array(size);
  out.set([137, 80, 78, 71, 13, 10, 26, 10], 0);
  const dv = new DataView(out.buffer);
  let p = 8;
  for (const [type, data] of chunks) {
    dv.setUint32(p, data.length);
    out.set(ascii(type), p + 4);
    out.set(data, p + 8);
    dv.setUint32(p + 8 + data.length, crc32(out, p + 4, p + 8 + data.length));
    p += 12 + data.length;
  }
  return out;
}
function ihdrOf(width, height, colourType) {
  const b = new Uint8Array(13);
  const dv = new DataView(b.buffer);
  dv.setUint32(0, width);
  dv.setUint32(4, height);
  b[8] = 8; // bit depth
  b[9] = colourType;
  return b;
}
export function paeth(a, b, c) {
  const p = a + b - c;
  const pa = Math.abs(p - a), pb = Math.abs(p - b), pc = Math.abs(p - c);
  if (pa <= pb && pa <= pc) return a;
  if (pb <= pc) return b;
  return c;
}
export function filterRow(type, cur, prev, bpp, out) {
  for (let i = 0; i < cur.length; i++) {
    const left = i >= bpp ? cur[i - bpp] : 0;
    const up = prev ? prev[i] : 0;
    const upLeft = prev && i >= bpp ? prev[i - bpp] : 0;
    let v;
    switch (type) {
      case 0: v = cur[i]; break;
      case 1: v = cur[i] - left; break;
      case 2: v = cur[i] - up; break;
      case 3: v = cur[i] - ((left + up) >> 1); break;
      default: v = cur[i] - paeth(left, up, upLeft);
    }
    out[i] = v & 0xff;
  }
}
function unfilterRow(type, row, prev, bpp) {
  for (let i = 0; i < row.length; i++) {
    const left = i >= bpp ? row[i - bpp] : 0;
    const up = prev ? prev[i] : 0;
    const upLeft = prev && i >= bpp ? prev[i - bpp] : 0;
    let add;
    switch (type) {
      case 0: add = 0; break;
      case 1: add = left; break;
      case 2: add = up; break;
      case 3: add = (left + up) >> 1; break;
      default: add = paeth(left, up, upLeft);
    }
    row[i] = (row[i] + add) & 0xff;
  }
}

// ---------- Decoder: any PNG the contest reads (8-bit, non-interlaced, ct 0/2/3/4/6) -> RGBA ----------
export function decodePng(bytes) {
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  let p = 8, width = 0, height = 0, colourType = 6, plte = null, trns = null;
  const idat = [];
  while (p + 8 <= bytes.length) {
    const len = dv.getUint32(p);
    const type = String.fromCharCode(bytes[p + 4], bytes[p + 5], bytes[p + 6], bytes[p + 7]);
    const data = bytes.subarray(p + 8, p + 8 + len);
    if (type === 'IHDR') { width = dv.getUint32(p + 8); height = dv.getUint32(p + 12); colourType = data[9]; }
    else if (type === 'PLTE') plte = data;
    else if (type === 'tRNS') trns = data;
    else if (type === 'IDAT') idat.push(data);
    else if (type === 'IEND') break;
    p += 12 + len;
  }
  const raw = inflateSync(Buffer.concat(idat.map((d) => Buffer.from(d))));
  const ch = { 0: 1, 2: 3, 3: 1, 4: 2, 6: 4 }[colourType];
  const stride = width * ch;
  const samples = new Uint8Array(height * stride);
  let rp = 0;
  for (let y = 0; y < height; y++) {
    const type = raw[rp++];
    const row = samples.subarray(y * stride, (y + 1) * stride);
    row.set(raw.subarray(rp, rp + stride));
    rp += stride;
    unfilterRow(type, row, y === 0 ? null : samples.subarray((y - 1) * stride, y * stride), ch);
  }
  const rgba = new Uint8Array(width * height * 4);
  for (let i = 0, s = 0, d = 0; i < width * height; i++, s += ch, d += 4) {
    if (colourType === 0) {
      const g = samples[s];
      rgba[d] = rgba[d + 1] = rgba[d + 2] = g;
      rgba[d + 3] = trns && ((trns[0] << 8) | trns[1]) === g ? 0 : 255;
    } else if (colourType === 2) {
      rgba[d] = samples[s]; rgba[d + 1] = samples[s + 1]; rgba[d + 2] = samples[s + 2];
      rgba[d + 3] = trns && ((trns[0] << 8) | trns[1]) === samples[s] && ((trns[2] << 8) | trns[3]) === samples[s + 1] && ((trns[4] << 8) | trns[5]) === samples[s + 2] ? 0 : 255;
    } else if (colourType === 3) {
      const idx = samples[s];
      rgba[d] = plte[idx * 3]; rgba[d + 1] = plte[idx * 3 + 1]; rgba[d + 2] = plte[idx * 3 + 2];
      rgba[d + 3] = trns && idx < trns.length ? trns[idx] : 255;
    } else if (colourType === 4) {
      rgba[d] = rgba[d + 1] = rgba[d + 2] = samples[s];
      rgba[d + 3] = samples[s + 1];
    } else {
      rgba[d] = samples[s]; rgba[d + 1] = samples[s + 1]; rgba[d + 2] = samples[s + 2]; rgba[d + 3] = samples[s + 3];
    }
  }
  return { rgba, width, height };
}

// ---------- Image analysis and forms ----------
function analyse(rgba) {
  const n = rgba.length >>> 2;
  let opaque = true, grey = true;
  const counts = new Map();
  let many = false;
  for (let i = 0, d = 0; i < n; i++, d += 4) {
    if (rgba[d + 3] !== 255) opaque = false;
    if (rgba[d] !== rgba[d + 1] || rgba[d] !== rgba[d + 2]) grey = false;
    if (!many) {
      const c = (rgba[d] << 24) | (rgba[d + 1] << 16) | (rgba[d + 2] << 8) | rgba[d + 3];
      const k = counts.get(c);
      if (k === undefined) { if (counts.size === 256) many = true; else counts.set(c, 1); }
      else counts.set(c, k + 1);
    }
  }
  const colours = many ? null : [...counts.entries()].map(([word, count]) => ({
    rgba: [(word >>> 24) & 255, (word >>> 16) & 255, (word >>> 8) & 255, word & 255], word, count,
  }));
  return { opaque, grey, colours };
}
function transparentKey(rgba, grey) {
  let key = -1;
  for (let d = 0; d < rgba.length; d += 4) {
    const a = rgba[d + 3];
    if (a === 255) continue;
    if (a !== 0) return null;
    const v = grey ? rgba[d] : (rgba[d] << 16) | (rgba[d + 1] << 8) | rgba[d + 2];
    if (key === -1) key = v; else if (key !== v) return null;
  }
  if (key === -1) return null;
  for (let d = 0; d < rgba.length; d += 4) {
    if (rgba[d + 3] !== 255) continue;
    const v = grey ? rgba[d] : (rgba[d] << 16) | (rgba[d + 1] << 8) | rgba[d + 2];
    if (v === key) return null;
  }
  return key;
}
function samplesOf(rgba, ct) {
  const n = rgba.length >>> 2;
  if (ct === 6) return rgba;
  const ch = ct === 0 ? 1 : ct === 4 ? 2 : 3;
  const out = new Uint8Array(n * ch);
  for (let i = 0, d = 0, s = 0; i < n; i++, d += 4, s += ch) {
    if (ct === 0) out[s] = rgba[d];
    else if (ct === 4) { out[s] = rgba[d]; out[s + 1] = rgba[d + 3]; }
    else { out[s] = rgba[d]; out[s + 1] = rgba[d + 1]; out[s + 2] = rgba[d + 2]; }
  }
  return out;
}
function paletteForm(rgba, colours, order) {
  const lum = (c) => 299 * c.rgba[0] + 587 * c.rgba[1] + 114 * c.rgba[2];
  const entries = [...colours].sort((x, y) => {
    const ta = x.rgba[3] === 255 ? 1 : 0, tb = y.rgba[3] === 255 ? 1 : 0;
    if (ta !== tb) return ta - tb;
    if (ta === 0 && x.rgba[3] !== y.rgba[3]) return x.rgba[3] - y.rgba[3];
    if (order === 'luminance') return lum(x) - lum(y) || x.word - y.word;
    return y.count - x.count || x.word - y.word;
  });
  const index = new Map(entries.map((c, i) => [c.word, i]));
  const plte = new Uint8Array(entries.length * 3);
  let transparent = 0;
  entries.forEach((c, i) => {
    plte[i * 3] = c.rgba[0]; plte[i * 3 + 1] = c.rgba[1]; plte[i * 3 + 2] = c.rgba[2];
    if (c.rgba[3] !== 255) transparent = i + 1;
  });
  const trns = transparent === 0 ? null : Uint8Array.from(entries.slice(0, transparent), (c) => c.rgba[3]);
  const n = rgba.length >>> 2;
  const indices = new Uint8Array(n);
  for (let i = 0, d = 0; i < n; i++, d += 4) {
    indices[i] = index.get((rgba[d] << 24) | (rgba[d + 1] << 16) | (rgba[d + 2] << 8) | rgba[d + 3]);
  }
  return { plte, trns, indices };
}
// Filter candidates per form, from practice-set evidence: filter 0 (None) carries the flat and
// transparent-background themes, Paeth/min-sum/pairs contest the rest, and the per-row brute-force
// choice (each row weighed by a real zlib run after the preceding 32 KiB) pays off on 1-byte samples.
function formsOf(rgba) {
  const { opaque, grey, colours } = analyse(rgba);
  const forms = [];
  if (colours !== null) {
    const byCount = paletteForm(rgba, colours, 'count');
    forms.push({ colourType: 3, bpp: 1, samples: byCount.indices, plte: byCount.plte, trns: byCount.trns, filters: [0] });
    const byLum = paletteForm(rgba, colours, 'luminance');
    forms.push({ colourType: 3, bpp: 1, samples: byLum.indices, plte: byLum.plte, trns: byLum.trns,
      filters: [0, 4, 'minsum', 'pairs', 'brute'] });
    if (!grey) return forms;
  }
  const key = opaque ? null : transparentKey(rgba, grey);
  let ct, trns = null;
  if (grey) {
    ct = opaque || key !== null ? 0 : 4;
    if (key !== null) trns = Uint8Array.of(0, key);
  } else {
    ct = opaque || key !== null ? 2 : 6;
    if (key !== null) trns = Uint8Array.of(0, key >>> 16, 0, (key >>> 8) & 0xff, 0, key & 0xff);
  }
  const bpp = { 0: 1, 2: 3, 4: 2, 6: 4 }[ct];
  const filters = bpp === 1 ? [0, 4, 'minsum', 'pairs', 'brute'] : [0, 4, 'minsum', 'pairs'];
  forms.push({ colourType: ct, bpp, samples: samplesOf(rgba, ct), plte: null, trns, filters });
  return forms;
}

// ---------- Filtering ----------
function signedSum(row) {
  let s = 0;
  for (let i = 0; i < row.length; i++) s += row[i] < 128 ? row[i] : 256 - row[i];
  return s;
}
const BRUTE_CONTEXT = 32768;
function filtered(samples, width, height, bpp, choice) {
  const stride = width * bpp;
  const raw = new Uint8Array(height * (stride + 1));
  const trial = Array.from({ length: 5 }, (_, t) => { const r = new Uint8Array(stride + 1); r[0] = t; return r; });
  const seen = new Uint32Array(65536);
  let stamp = 0;
  for (let y = 0; y < height; y++) {
    const cur = samples.subarray(y * stride, (y + 1) * stride);
    const prev = y === 0 ? null : samples.subarray((y - 1) * stride, y * stride);
    const at = y * (stride + 1);
    if (typeof choice === 'number') {
      raw[at] = choice;
      filterRow(choice, cur, prev, bpp, raw.subarray(at + 1, at + 1 + stride));
      continue;
    }
    let type = 0, best = Infinity;
    const before = raw.subarray(Math.max(0, at - BRUTE_CONTEXT), at);
    for (let t = 0; t < 5; t++) {
      filterRow(t, cur, prev, bpp, trial[t].subarray(1));
      let cost;
      if (choice === 'minsum') cost = signedSum(trial[t].subarray(1));
      else if (choice === 'pairs') {
        cost = 0; stamp++;
        const r = trial[t];
        for (let i = 2; i < r.length; i++) {
          const pair = (r[i - 1] << 8) | r[i];
          if (seen[pair] !== stamp) { seen[pair] = stamp; cost++; }
        }
      } else { // brute: actual zlib size of this row after the preceding 32 KiB
        cost = deflateSync(trial[t], before.length === 0 ? { level: 4, memLevel: 9 } : { level: 4, memLevel: 9, dictionary: before }).length;
      }
      if (cost < best) { best = cost; type = t; }
    }
    raw.set(trial[type], at);
  }
  return raw;
}

// ---------- Optimal-parse deflate (zopfli manner, built in) ----------
// A greedy LZ77 parse gathers symbol statistics; a shortest-path parse then re-parses the data
// against the costs those statistics imply, twice, each pass re-costed from the last parse. The
// token stream is emitted in blocks of a few hundred KiB of input; each block's exact size under
// dynamic and under fixed Huffman codes is counted first, and the smaller style is written.
const LEN_BASE = [3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258];
const LEN_EXTRA = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0];
const DIST_BASE = [1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577];
const DIST_EXTRA = [0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13];
function lenCode(len) { let c = 0; while (c < 28 && LEN_BASE[c + 1] <= len) c++; return c; }
function distCode(d) { let c = 0; while (c < 29 && DIST_BASE[c + 1] <= d) c++; return c; }

const HASH_BITS = 16, HASH_SIZE = 1 << HASH_BITS;
function hash3(d, i) { return ((d[i] << 16) ^ (d[i + 1] << 8) ^ d[i + 2]) * 0x9E3779B1 >>> (32 - HASH_BITS); }
function longestMatch(d, n, pos, head, prev, maxChain, goodLen) {
  let bestLen = 0, bestDist = 0;
  if (pos + 2 >= n) return [0, 0];
  const maxDist = Math.min(pos, 32768);
  let cand = head[hash3(d, pos)];
  let chain = maxChain;
  const maxLen = Math.min(258, n - pos);
  while (cand >= 0 && chain-- > 0) {
    const dist = pos - cand;
    if (dist > maxDist) break;
    if (bestLen < maxLen && d[cand + bestLen] === d[pos + bestLen]) {
      let l = 0;
      while (l < maxLen && d[cand + l] === d[pos + l]) l++;
      if (l > bestLen && l >= 3) {
        bestLen = l; bestDist = dist;
        if (l >= goodLen || l >= maxLen) break;
      }
    }
    cand = prev[cand];
  }
  return [bestLen >= 3 ? bestLen : 0, bestDist];
}
function greedyParse(d, maxChain) {
  const n = d.length;
  const head = new Int32Array(HASH_SIZE).fill(-1);
  const prev = new Int32Array(n);
  const tokens = [];
  const litFreq = new Float64Array(286), distFreq = new Float64Array(30);
  const insert = (p) => { if (p + 2 < n) { const h = hash3(d, p); prev[p] = head[h]; head[h] = p; } };
  let pos = 0;
  while (pos < n) {
    const [len, dist] = longestMatch(d, n, pos, head, prev, maxChain, 32);
    if (len >= 3) {
      insert(pos);
      const [len2] = pos + 1 < n ? longestMatch(d, n, pos + 1, head, prev, maxChain, 32) : [0];
      if (len2 > len) {
        tokens.push([0, d[pos]]); litFreq[d[pos]]++;
        pos++;
        continue;
      }
      tokens.push([1, len, dist]);
      litFreq[257 + lenCode(len)]++; distFreq[distCode(dist)]++;
      for (let p = pos + 1; p < pos + len; p++) insert(p);
      pos += len;
    } else {
      tokens.push([0, d[pos]]); litFreq[d[pos]]++;
      insert(pos);
      pos++;
    }
  }
  litFreq[256] = 1;
  return { tokens, litFreq, distFreq };
}
function symbolCosts(freq, size, total) {
  const c = new Float64Array(size);
  for (let i = 0; i < size; i++) c[i] = -Math.log2((freq[i] + 1) / (total + size));
  return c;
}
function optimalParse(d, litCost, distCost, maxChain) {
  const n = d.length;
  const head = new Int32Array(HASH_SIZE).fill(-1);
  const prev = new Int32Array(n);
  const mLen = new Uint16Array(n);
  const mDist = new Int32Array(n);
  for (let pos = 0; pos < n; pos++) {
    if (pos + 2 < n) {
      const [l, dd] = longestMatch(d, n, pos, head, prev, maxChain, 96);
      mLen[pos] = l; mDist[pos] = dd;
      const h = hash3(d, pos); prev[pos] = head[h]; head[h] = pos;
    }
  }
  const cost = new Float64Array(n + 1);
  const pickLen = new Int32Array(n + 1);
  const pickDist = new Int32Array(n + 1);
  for (let i = n - 1; i >= 0; i--) {
    let best = litCost[d[i]] + cost[i + 1];
    let bl = 1, bd = 0;
    const L = mLen[i];
    if (L >= 3) {
      const dci = distCode(mDist[i]);
      const dc = distCost[dci] + DIST_EXTRA[dci];
      for (let s = 0; s < 29; s++) {
        const len = LEN_BASE[s];
        if (len > L) break;
        const c = litCost[257 + s] + LEN_EXTRA[s] + dc + cost[i + len];
        if (c < best) { best = c; bl = len; bd = mDist[i]; }
      }
      if (L > 3) {
        const s = lenCode(L);
        const c = litCost[257 + s] + LEN_EXTRA[s] + dc + cost[i + L];
        if (c < best) { best = c; bl = L; bd = mDist[i]; }
        if (L - 1 >= 3 && LEN_BASE[s] !== L) {
          const c2 = litCost[257 + s] + LEN_EXTRA[s] + dc + cost[i + L - 1];
          if (c2 < best) { best = c2; bl = L - 1; bd = mDist[i]; }
        }
      }
    }
    cost[i] = best; pickLen[i] = bl; pickDist[i] = bd;
  }
  const tokens = [];
  const litFreq = new Float64Array(286), distFreq = new Float64Array(30);
  let i = 0;
  while (i < n) {
    const l = pickLen[i];
    if (l === 1) { tokens.push([0, d[i]]); litFreq[d[i]]++; i++; }
    else { tokens.push([1, l, pickDist[i]]); litFreq[257 + lenCode(l)]++; distFreq[distCode(pickDist[i])]++; i += l; }
  }
  litFreq[256] = 1;
  return { tokens, litFreq, distFreq };
}
// Length-limited Huffman code lengths by package-merge. An alphabet left with a single used
// symbol also gets a dummy second 1-bit code, so the code stays complete for strict inflaters.
function huffmanLengths(freq, maxLen, alphabet) {
  const lengths = new Int32Array(alphabet);
  const used = [];
  for (let i = 0; i < alphabet; i++) if (freq[i] > 0) used.push(i);
  if (used.length === 0) { lengths[0] = 1; return lengths; }
  if (used.length === 1) {
    lengths[used[0]] = 1;
    lengths[used[0] === 0 ? 1 : 0] = 1;
    return lengths;
  }
  const items = used.map((s) => ({ w: freq[s], syms: [s] })).sort((a, b) => a.w - b.w);
  let cur = items;
  for (let iter = 1; iter < maxLen; iter++) {
    const packaged = [];
    for (let j = 0; j + 1 < cur.length; j += 2) packaged.push({ w: cur[j].w + cur[j + 1].w, syms: cur[j].syms.concat(cur[j + 1].syms) });
    const merged = [];
    let a = 0, b = 0;
    while (a < items.length || b < packaged.length) {
      if (b >= packaged.length || (a < items.length && items[a].w <= packaged[b].w)) merged.push(items[a++]);
      else merged.push(packaged[b++]);
    }
    cur = merged;
  }
  const take = 2 * used.length - 2;
  for (let j = 0; j < take && j < cur.length; j++) for (const s of cur[j].syms) lengths[s]++;
  return lengths;
}
function canonicalCodes(lengths) {
  const maxLen = Math.max(...lengths);
  const blCount = new Int32Array(maxLen + 1);
  for (const l of lengths) if (l > 0) blCount[l]++;
  const next = new Int32Array(maxLen + 1);
  let code = 0;
  for (let b = 1; b <= maxLen; b++) { code = (code + blCount[b - 1]) << 1; next[b] = code; }
  const codes = new Int32Array(lengths.length);
  for (let s = 0; s < lengths.length; s++) if (lengths[s] > 0) codes[s] = next[lengths[s]]++;
  return codes;
}
const FIXED_LIT_LEN = (() => { const l = new Int32Array(288); for (let i = 0; i < 288; i++) l[i] = i < 144 ? 8 : i < 256 ? 9 : i < 280 ? 7 : 8; return l; })();
const FIXED_DIST_LEN = new Int32Array(30).fill(5);
const CL_ORDER = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];
function payloadBits(tokens, litLen, distLen) {
  let bits = litLen[256];
  for (const t of tokens) {
    if (t[0] === 0) bits += litLen[t[1]];
    else {
      const lc = lenCode(t[1]), dc = distCode(t[2]);
      bits += litLen[257 + lc] + LEN_EXTRA[lc] + distLen[dc] + DIST_EXTRA[dc];
    }
  }
  return bits;
}
// Plan one block under dynamic Huffman: its code lengths, its header's RLE items, its exact bits.
function dynamicPlan(tokens) {
  const lf = new Float64Array(286), df = new Float64Array(30);
  for (const t of tokens) {
    if (t[0] === 0) lf[t[1]]++;
    else { lf[257 + lenCode(t[1])]++; df[distCode(t[2])]++; }
  }
  lf[256] = 1;
  const litLen = huffmanLengths(lf, 15, 286), distLen = huffmanLengths(df, 15, 30);
  let hlit = 286; while (hlit > 257 && litLen[hlit - 1] === 0) hlit--;
  let hdist = 30; while (hdist > 1 && distLen[hdist - 1] === 0) hdist--;
  const seq = [];
  for (let i = 0; i < hlit; i++) seq.push(litLen[i]);
  for (let i = 0; i < hdist; i++) seq.push(distLen[i]);
  const rle = [];
  let i = 0;
  while (i < seq.length) {
    const v = seq[i];
    if (v === 0) {
      let run = 0; while (i < seq.length && seq[i] === 0) { run++; i++; }
      while (run >= 11) { const r = Math.min(run, 138); rle.push([18, r]); run -= r; }
      if (run >= 3) { rle.push([17, run]); run = 0; }
      while (run-- > 0) rle.push([0, 0]);
    } else {
      rle.push([v, 0]); i++;
      let run = 0; while (i < seq.length && seq[i] === v) { run++; i++; }
      while (run >= 3) { const r = Math.min(run, 6); rle.push([16, r]); run -= r; }
      while (run-- > 0) rle.push([v, 0]);
    }
  }
  const clFreq = new Float64Array(19);
  for (const [s] of rle) clFreq[s]++;
  const clLen = huffmanLengths(clFreq, 7, 19);
  let hclen = 19; while (hclen > 4 && clLen[CL_ORDER[hclen - 1]] === 0) hclen--;
  let bits = 3 + 5 + 5 + 4 + 3 * hclen;
  for (const [s, extra] of rle) bits += clLen[s] + (s === 16 ? 2 : s === 17 ? 3 : s === 18 ? 7 : 0);
  bits += payloadBits(tokens, litLen, distLen);
  return { litLen, distLen, clLen, rle, hclen, bits };
}
class BitWriter {
  constructor() { this.buf = new Uint8Array(1 << 20); this.len = 0; this.acc = 0; this.nbits = 0; }
  ensure(extra) { if (this.len + extra > this.buf.length) { const nb = new Uint8Array(Math.max(this.buf.length * 2, this.len + extra)); nb.set(this.buf); this.buf = nb; } }
  bits(value, count) {
    this.acc |= value << this.nbits; this.nbits += count;
    while (this.nbits >= 8) { this.ensure(1); this.buf[this.len++] = this.acc & 0xff; this.acc >>>= 8; this.nbits -= 8; }
  }
  huff(code, len) {
    let rev = 0; for (let i = 0; i < len; i++) rev = (rev << 1) | ((code >> i) & 1);
    this.bits(rev, len);
  }
  finish() { if (this.nbits > 0) { this.ensure(1); this.buf[this.len++] = this.acc & 0xff; this.acc = 0; this.nbits = 0; } return this.buf.subarray(0, this.len); }
}
function emitTokens(w, tokens, litCodes, litLen, distCodes, distLen) {
  for (const t of tokens) {
    if (t[0] === 0) w.huff(litCodes[t[1]], litLen[t[1]]);
    else {
      const lc = lenCode(t[1]);
      w.huff(litCodes[257 + lc], litLen[257 + lc]);
      if (LEN_EXTRA[lc]) w.bits(t[1] - LEN_BASE[lc], LEN_EXTRA[lc]);
      const dc = distCode(t[2]);
      w.huff(distCodes[dc], distLen[dc]);
      if (DIST_EXTRA[dc]) w.bits(t[2] - DIST_BASE[dc], DIST_EXTRA[dc]);
    }
  }
  w.huff(litCodes[256], litLen[256]);
}
function adler32Of(d) {
  let a = 1, b = 0;
  for (let i = 0; i < d.length;) { const end = Math.min(d.length, i + 5552); for (; i < end; i++) { a += d[i]; b += a; } a %= 65521; b %= 65521; }
  return ((b << 16) | a) >>> 0;
}
const OPT_CHAIN = 96, OPT_ITERS = 2;
function optDeflate(data) {
  let { tokens, litFreq, distFreq } = greedyParse(data, OPT_CHAIN);
  for (let it = 0; it < OPT_ITERS; it++) {
    const litCost = symbolCosts(litFreq, 286, tokens.length + 1);
    const distC = symbolCosts(distFreq, 30, tokens.length + 1);
    ({ tokens, litFreq, distFreq } = optimalParse(data, litCost, distC, OPT_CHAIN));
  }
  // Choose the block partition (by input bytes per block) with the least total counted bits;
  // each block independently takes its smaller of dynamic and fixed Huffman styles.
  let bestParts = null, bestBits = Infinity;
  for (const blockBytes of [262144, 393216, 1048576]) {
    const parts = [];
    let cur = [], curBytes = 0;
    for (const t of tokens) {
      const sz = t[0] === 0 ? 1 : t[1];
      if (curBytes + sz > blockBytes && cur.length) { parts.push(cur); cur = []; curBytes = 0; }
      cur.push(t); curBytes += sz;
    }
    if (cur.length) parts.push(cur);
    let total = 0;
    const planned = parts.map((bt) => {
      const dyn = dynamicPlan(bt);
      const fixBits = 3 + payloadBits(bt, FIXED_LIT_LEN, FIXED_DIST_LEN);
      total += Math.min(dyn.bits, fixBits);
      return { bt, dyn, dynamic: dyn.bits <= fixBits };
    });
    if (total < bestBits) { bestBits = total; bestParts = planned; }
  }
  const w = new BitWriter();
  w.bits(0x78, 8); w.bits(0x9c, 8);
  const fixedLitCodes = canonicalCodes(FIXED_LIT_LEN), fixedDistCodes = canonicalCodes(FIXED_DIST_LEN);
  bestParts.forEach((part, bi) => {
    const last = bi === bestParts.length - 1;
    w.bits(last ? 1 : 0, 1);
    if (part.dynamic) {
      const { litLen, distLen, clLen, rle, hclen } = part.dyn;
      w.bits(2, 2);
      let hlit = 286; while (hlit > 257 && litLen[hlit - 1] === 0) hlit--;
      let hdist = 30; while (hdist > 1 && distLen[hdist - 1] === 0) hdist--;
      w.bits(hlit - 257, 5); w.bits(hdist - 1, 5); w.bits(hclen - 4, 4);
      const clCodes = canonicalCodes(clLen);
      for (let k = 0; k < hclen; k++) w.bits(clLen[CL_ORDER[k]], 3);
      for (const [s, extra] of rle) {
        w.huff(clCodes[s], clLen[s]);
        if (s === 16) w.bits(extra - 3, 2);
        else if (s === 17) w.bits(extra - 3, 3);
        else if (s === 18) w.bits(extra - 11, 7);
      }
      emitTokens(w, part.bt, canonicalCodes(litLen), litLen, canonicalCodes(distLen), distLen);
    } else {
      w.bits(1, 2);
      emitTokens(w, part.bt, fixedLitCodes, FIXED_LIT_LEN, fixedDistCodes, FIXED_DIST_LEN);
    }
  });
  const body = w.finish();
  const out = new Uint8Array(body.length + 4);
  out.set(body);
  new DataView(out.buffer).setUint32(body.length, adler32Of(data));
  return out;
}

// ---------- Squeeze one image ----------
const SCREEN_OPTS = { level: 6, memLevel: 8, strategy: constants.Z_DEFAULT_STRATEGY };
function pngOfForm(width, height, form, idat) {
  const chunks = [['IHDR', ihdrOf(width, height, form.colourType)]];
  if (form.plte !== null) chunks.push(['PLTE', form.plte]);
  if (form.trns !== null) chunks.push(['tRNS', form.trns]);
  chunks.push(['IDAT', idat]);
  chunks.push(['IEND', new Uint8Array(0)]);
  return pngOf(chunks);
}
const chunkBytes = (form) => (form.plte === null ? 0 : 12 + form.plte.length) + (form.trns === null ? 0 : 12 + form.trns.length) + 57;

function squeeze(rgba, width, height) {
  const forms = formsOf(rgba);
  const screened = [];
  for (const form of forms) {
    for (const choice of form.filters) {
      const data = filtered(form.samples, width, height, form.bpp, choice);
      const z = deflateSync(data, SCREEN_OPTS);
      screened.push({ form, choice, data, bytes: z.length + chunkBytes(form) });
    }
  }
  screened.sort((a, b) => a.bytes - b.bytes);
  // Finalists: the three smallest screened, plus the best candidate of any other form,
  // so a form the level-6 screen under-rates still gets its level-9 trial.
  const finals = screened.slice(0, 3);
  for (const cand of screened) {
    if (finals.length >= 5) break;
    if (!finals.includes(cand) && !finals.some((f) => f.form === cand.form)) finals.push(cand);
  }
  let best = null;
  for (const cand of finals) {
    const z = new Uint8Array(deflateSync(cand.data, { level: 9, memLevel: 8, strategy: constants.Z_DEFAULT_STRATEGY }));
    const total = z.length + chunkBytes(cand.form);
    if (best === null || total < best.total) best = { form: cand.form, choice: cand.choice, data: cand.data, z, total };
  }
  for (const opts of [
    { level: 9, memLevel: 8, strategy: constants.Z_FILTERED },
    { level: 9, memLevel: 9, strategy: constants.Z_DEFAULT_STRATEGY },
  ]) {
    const z = new Uint8Array(deflateSync(best.data, opts));
    const total = z.length + chunkBytes(best.form);
    if (total < best.total) best = { form: best.form, choice: best.choice, data: best.data, z, total };
  }
  // The optimal-parse deflate re-compresses the winning filtered data; it wins on the
  // textured themes. Where unfiltered data won for a 1-byte form (flat and grey themes'
  // long exact repeats), and on a landslide filter-0 win whose zlib stream is already
  // under ~1.75% of the raw data (the transparent-background theme's long runs), zlib's
  // own parse matched or beat it everywhere measured, so the extra pass is skipped there.
  const skipOpt = typeof best.choice === 'number' && best.choice === 0 &&
    (best.form.bpp === 1 || best.z.length * 57 < best.data.length);
  if (!skipOpt) {
    const z = optDeflate(best.data);
    const total = z.length + chunkBytes(best.form);
    if (total < best.total) best = { form: best.form, choice: best.choice, data: best.data, z, total };
  }
  return pngOfForm(width, height, best.form, best.z);
}

// ---------- Main ----------
const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(I).sort()) {
  const image = decodePng(new Uint8Array(readFileSync(join(I, id, 'image.png'))));
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'image.png'), squeeze(image.rgba, image.width, image.height));
}
