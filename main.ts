// png-squeeze entry: re-encode every stored screenshot PNG as the smallest
// lossless PNG the contest checker accepts.
//
// Approach, per image:
//   1. Decode the stored PNG to RGBA pixels (all five row filters handled).
//   2. Analyse the pixels: opacity, greyness, and the colour histogram
//      (capped: we only need to know whether there are at most 256 colours).
//   3. Build the candidate encodings ("forms") that hold the image exactly:
//      a palette (colour type 3, two entry orderings) when the image has at
//      most 256 colours, and/or a channel form (grey 0, grey+alpha 4, RGB 2
//      or RGBA 6, with a tRNS key when one fully transparent value covers
//      every non-opaque pixel).
//   4. For each form, filter the rows several ways (fixed filters and
//      per-row choices by minimum signed sum, fewest distinct byte pairs,
//      and lowest byte entropy; palette forms with fewer choices) and
//      weigh every result with a level-6 deflate, counting PLTE/tRNS
//      chunk bytes in the weight.
//   5. For the channel form, also build two brute-force filterings: a
//      per-row one (every row tries all five filters and keeps the one
//      whose trial deflates smallest after the bytes written before
//      it; only for one-byte-per-pixel forms, where the trials are
//      cheap) and a block one (one filter per block of rows, chosen by
//      deflating the whole block the same way).
//   6. Deflate the best filtered streams again at level 9 (a few fixed
//      zlib settings) and keep the smallest stream overall.
//   7. Also deflate the winning raw stream with an optimal-parse
//      deflate of our own (hash-chain match finding keeping the
//      non-dominated matches per position, a dynamic-programming parse
//      priced by Huffman code lengths, then re-priced block by block
//      from its own result and parsed again — a third and fourth time
//      on smaller raws, while the gains pay for the passes — and
//      dynamic-Huffman blocks) and keep it when it is smaller. Large
//      raws that already compress below 1.25% skip this step: there
//      the parse gains least and the search is the entry's main cost.
// Everything is a fixed set of trials: no clock, no randomness, so two runs
// write identical bytes.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { constants, deflateSync, inflateSync } from 'node:zlib';

// ---------------------------------------------------------------------------
// CRC-32 (the PNG polynomial), table-driven.
// ---------------------------------------------------------------------------

const CRC_TABLE = (() => {
  const table = new Int32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    table[n] = c;
  }
  return table;
})();

function crc32(bytes, start, end) {
  let c = -1;
  for (let i = start; i < end; i++) c = CRC_TABLE[(c ^ bytes[i]) & 0xff] ^ (c >>> 8);
  return (c ^ -1) >>> 0;
}

// ---------------------------------------------------------------------------
// PNG writing: signature + chunks, each with length, type, data and CRC.
// ---------------------------------------------------------------------------

const SIGNATURE = Uint8Array.of(137, 80, 78, 71, 13, 10, 26, 10);

function makeChunk(type, data) {
  const out = new Uint8Array(12 + data.length);
  const view = new DataView(out.buffer);
  view.setUint32(0, data.length);
  for (let i = 0; i < 4; i++) out[4 + i] = type.charCodeAt(i);
  out.set(data, 8);
  view.setUint32(8 + data.length, crc32(out, 4, 8 + data.length));
  return out;
}

function ihdrData(width, height, colourType) {
  const d = new Uint8Array(13);
  const v = new DataView(d.buffer);
  v.setUint32(0, width);
  v.setUint32(4, height);
  d[8] = 8; // bit depth
  d[9] = colourType;
  // compression, filter method, interlace all stay 0.
  return d;
}

function assemblePng(width, height, form, idat) {
  const parts = [SIGNATURE, makeChunk('IHDR', ihdrData(width, height, form.colourType))];
  if (form.plte !== null) parts.push(makeChunk('PLTE', form.plte));
  if (form.trns !== null) parts.push(makeChunk('tRNS', form.trns));
  parts.push(makeChunk('IDAT', idat));
  parts.push(makeChunk('IEND', new Uint8Array(0)));
  let total = 0;
  for (const p of parts) total += p.length;
  const out = new Uint8Array(total);
  let at = 0;
  for (const p of parts) {
    out.set(p, at);
    at += p.length;
  }
  return out;
}

// ---------------------------------------------------------------------------
// PNG reading. The inputs are stored colour-type-6 PNGs, but every colour
// type the checker accepts is decoded here so the entry stays correct even
// if an input ever arrives in another accepted form.
// ---------------------------------------------------------------------------

const CHANNELS = { 0: 1, 2: 3, 3: 1, 4: 2, 6: 4 };

function paethPredictor(a, b, c) {
  const p = a + b - c;
  const pa = Math.abs(p - a);
  const pb = Math.abs(p - b);
  const pc = Math.abs(p - c);
  if (pa <= pb && pa <= pc) return a;
  return pb <= pc ? b : c;
}

function decodePng(bytes) {
  if (bytes.length < 8 || SIGNATURE.some((b, i) => bytes[i] !== b)) {
    throw new Error('input does not start with the PNG signature');
  }
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  let at = 8;
  let header = null;
  let palette = null;
  let trns = null;
  const idatParts = [];
  while (at + 12 <= bytes.length) {
    const len = view.getUint32(at);
    const type = String.fromCharCode(bytes[at + 4], bytes[at + 5], bytes[at + 6], bytes[at + 7]);
    const data = bytes.subarray(at + 8, at + 8 + len);
    at += 12 + len;
    if (type === 'IHDR') {
      const dv = new DataView(data.buffer, data.byteOffset, 13);
      header = { width: dv.getUint32(0), height: dv.getUint32(4), colourType: data[9] };
    } else if (type === 'PLTE') {
      palette = data;
    } else if (type === 'tRNS') {
      trns = data;
    } else if (type === 'IDAT') {
      idatParts.push(data);
    } else if (type === 'IEND') {
      break;
    }
  }
  if (header === null || idatParts.length === 0) throw new Error('input PNG is missing IHDR or IDAT');

  const { width, height, colourType } = header;
  const bpp = CHANNELS[colourType];
  const stride = width * bpp;
  const expected = height * (stride + 1);
  const joined = idatParts.length === 1 ? idatParts[0] : Buffer.concat(idatParts);
  const raw = inflateSync(joined, { maxOutputLength: expected + 1 });
  if (raw.length !== expected) throw new Error(`inflated ${raw.length} bytes, expected ${expected}`);

  // Undo the per-row filters in place into `samples`.
  const samples = new Uint8Array(height * stride);
  for (let y = 0; y < height; y++) {
    const filterType = raw[y * (stride + 1)];
    const src = y * (stride + 1) + 1;
    const dst = y * stride;
    const up = dst - stride;
    if (filterType === 0) {
      samples.set(raw.subarray(src, src + stride), dst);
    } else if (filterType === 1) {
      for (let i = 0; i < stride; i++) {
        samples[dst + i] = raw[src + i] + (i >= bpp ? samples[dst + i - bpp] : 0);
      }
    } else if (filterType === 2) {
      for (let i = 0; i < stride; i++) {
        samples[dst + i] = raw[src + i] + (y > 0 ? samples[up + i] : 0);
      }
    } else if (filterType === 3) {
      for (let i = 0; i < stride; i++) {
        const left = i >= bpp ? samples[dst + i - bpp] : 0;
        const above = y > 0 ? samples[up + i] : 0;
        samples[dst + i] = raw[src + i] + ((left + above) >> 1);
      }
    } else if (filterType === 4) {
      for (let i = 0; i < stride; i++) {
        const a = i >= bpp ? samples[dst + i - bpp] : 0;
        const b = y > 0 ? samples[up + i] : 0;
        const c = y > 0 && i >= bpp ? samples[up + i - bpp] : 0;
        samples[dst + i] = raw[src + i] + paethPredictor(a, b, c);
      }
    } else {
      throw new Error(`row ${y} has unknown filter type ${filterType}`);
    }
  }

  // Expand whatever colour type the input used to plain RGBA.
  const pixels = width * height;
  const rgba = new Uint8Array(pixels * 4);
  if (colourType === 6) {
    rgba.set(samples);
  } else if (colourType === 2) {
    const key = trns === null ? -1 : (trns[1] << 16) | (trns[3] << 8) | trns[5];
    for (let i = 0, s = 0, d = 0; i < pixels; i++, s += 3, d += 4) {
      rgba[d] = samples[s];
      rgba[d + 1] = samples[s + 1];
      rgba[d + 2] = samples[s + 2];
      rgba[d + 3] = ((samples[s] << 16) | (samples[s + 1] << 8) | samples[s + 2]) === key ? 0 : 255;
    }
  } else if (colourType === 0) {
    const key = trns === null ? -1 : trns[1];
    for (let i = 0, d = 0; i < pixels; i++, d += 4) {
      const g = samples[i];
      rgba[d] = g;
      rgba[d + 1] = g;
      rgba[d + 2] = g;
      rgba[d + 3] = g === key ? 0 : 255;
    }
  } else if (colourType === 4) {
    for (let i = 0, s = 0, d = 0; i < pixels; i++, s += 2, d += 4) {
      rgba[d] = samples[s];
      rgba[d + 1] = samples[s];
      rgba[d + 2] = samples[s];
      rgba[d + 3] = samples[s + 1];
    }
  } else {
    // Colour type 3: palette indices, alpha from tRNS when present.
    const entries = palette.length / 3;
    for (let i = 0, d = 0; i < pixels; i++, d += 4) {
      const e = samples[i];
      rgba[d] = palette[e * 3];
      rgba[d + 1] = palette[e * 3 + 1];
      rgba[d + 2] = palette[e * 3 + 2];
      rgba[d + 3] = trns !== null && e < trns.length ? trns[e] : 255;
    }
  }
  return { width, height, rgba };
}

// ---------------------------------------------------------------------------
// Pixel analysis.
// ---------------------------------------------------------------------------

// The pixels as 32-bit words (a copy if the bytes start off a word boundary).
function wordsOf(rgba) {
  const aligned = rgba.byteOffset % 4 === 0 ? rgba : rgba.slice();
  return new Uint32Array(aligned.buffer, aligned.byteOffset, aligned.length >>> 2);
}

// opaque: every alpha is 255. grey: R == G == B at every pixel.
// colours: the distinct RGBA colours with counts, or null past 256 of them.
function analyse(rgba) {
  const pixels = rgba.length >>> 2;
  const words = wordsOf(rgba);
  let opaque = true;
  let grey = true;
  const counts = new Map();
  let tooMany = false;
  for (let i = 0, d = 0; i < pixels; i++, d += 4) {
    if (rgba[d + 3] !== 255) opaque = false;
    if (rgba[d] !== rgba[d + 1] || rgba[d] !== rgba[d + 2]) grey = false;
    if (!tooMany) {
      const seen = counts.get(words[i]);
      if (seen === undefined) {
        if (counts.size === 256) tooMany = true;
        else counts.set(words[i], 1);
      } else {
        counts.set(words[i], seen + 1);
      }
    }
  }
  let colours = null;
  if (!tooMany) {
    colours = [];
    for (const [word, count] of counts) {
      const b = new Uint8Array(Uint32Array.of(word).buffer);
      colours.push({ word, count, r: b[0], g: b[1], b: b[2], a: b[3] });
    }
  }
  return { opaque, grey, colours };
}

// The single fully transparent value (grey sample or packed RGB) that can
// stand in for an alpha channel via tRNS: every non-opaque pixel is exactly
// that value at alpha 0, and no opaque pixel uses the same value. Returns
// -1 when there is no such value.
function transparentKey(rgba, grey) {
  let key = -1;
  for (let d = 0; d < rgba.length; d += 4) {
    const a = rgba[d + 3];
    if (a === 255) continue;
    if (a !== 0) return -1;
    const v = grey ? rgba[d] : (rgba[d] << 16) | (rgba[d + 1] << 8) | rgba[d + 2];
    if (key === -1) key = v;
    else if (key !== v) return -1;
  }
  if (key === -1) return -1;
  for (let d = 0; d < rgba.length; d += 4) {
    if (rgba[d + 3] !== 255) continue;
    const v = grey ? rgba[d] : (rgba[d] << 16) | (rgba[d + 1] << 8) | rgba[d + 2];
    if (v === key) return -1;
  }
  return key;
}

// ---------------------------------------------------------------------------
// Candidate forms. A form is { colourType, bpp, samples, plte, trns,
// kind }; `kind` names how it was built ('palette-count',
// 'palette-luminance' or 'channel') for the brute-force choice below.
// ---------------------------------------------------------------------------

// Palette form (type 3). Non-opaque entries come first (by alpha) so the
// tRNS chunk stays short; the rest follow `order`: 'count' (most used
// first) or 'luminance' (dark to bright, which makes Sub/Up residuals on
// the indices small).
function paletteForm(rgba, colours, order) {
  const luminance = (c) => 299 * c.r + 587 * c.g + 114 * c.b;
  const entries = [...colours].sort((x, y) => {
    const xClear = x.a === 255 ? 1 : 0;
    const yClear = y.a === 255 ? 1 : 0;
    if (xClear !== yClear) return xClear - yClear;
    if (xClear === 0 && x.a !== y.a) return x.a - y.a;
    if (order === 'luminance') return luminance(x) - luminance(y) || x.word - y.word;
    return y.count - x.count || x.word - y.word;
  });
  const indexOf = new Map(entries.map((c, i) => [c.word, i]));
  const plte = new Uint8Array(entries.length * 3);
  let clearCount = 0;
  entries.forEach((c, i) => {
    plte[i * 3] = c.r;
    plte[i * 3 + 1] = c.g;
    plte[i * 3 + 2] = c.b;
    if (c.a !== 255) clearCount = i + 1;
  });
  const trns =
    clearCount === 0 ? null : Uint8Array.from(entries.slice(0, clearCount), (c) => c.a);
  const words = wordsOf(rgba);
  const indices = new Uint8Array(words.length);
  for (let i = 0; i < words.length; i++) indices[i] = indexOf.get(words[i]);
  return { colourType: 3, bpp: 1, samples: indices, plte, trns, kind: order === 'count' ? 'palette-count' : 'palette-luminance' };
}

// Channel form: the narrowest of grey / grey+alpha / RGB / RGBA that holds
// the image, using a tRNS key instead of an alpha channel when one exists.
function channelForm(rgba, opaque, grey) {
  const key = opaque ? -1 : transparentKey(rgba, grey);
  let colourType;
  let trns = null;
  if (grey) {
    colourType = opaque || key !== -1 ? 0 : 4;
    if (key !== -1) trns = Uint8Array.of(0, key);
  } else {
    colourType = opaque || key !== -1 ? 2 : 6;
    if (key !== -1) trns = Uint8Array.of(0, key >>> 16, 0, (key >>> 8) & 0xff, 0, key & 0xff);
  }
  if (colourType === 6) {
    return { colourType, bpp: 4, samples: rgba, plte: null, trns, kind: 'channel' };
  }
  const channels = colourType === 0 ? 1 : colourType === 4 ? 2 : 3;
  const pixels = rgba.length >>> 2;
  const out = new Uint8Array(pixels * channels);
  for (let i = 0, d = 0, s = 0; i < pixels; i++, d += 4, s += channels) {
    if (colourType === 0) {
      out[s] = rgba[d];
    } else if (colourType === 4) {
      out[s] = rgba[d];
      out[s + 1] = rgba[d + 3];
    } else {
      out[s] = rgba[d];
      out[s + 1] = rgba[d + 1];
      out[s + 2] = rgba[d + 2];
    }
  }
  return { colourType, bpp: channels, samples: out, plte: null, trns, kind: 'channel' };
}

function formsFor(rgba) {
  const { opaque, grey, colours } = analyse(rgba);
  const forms = [];
  if (colours !== null) {
    forms.push(paletteForm(rgba, colours, 'count'));
    forms.push(paletteForm(rgba, colours, 'luminance'));
    // A non-grey palette image is one byte a pixel; its RGB/RGBA form
    // cannot realistically beat it, so only grey images also get the
    // channel form (also one or two bytes a pixel) tried alongside.
    if (!grey) return forms;
  }
  forms.push(channelForm(rgba, opaque, grey));
  return forms;
}

// ---------------------------------------------------------------------------
// Row filtering.
// ---------------------------------------------------------------------------

// Filter one row (stride samples, `prev` the row above or null) by `type`
// into out[0, stride).
function filterRow(type, cur, prev, bpp, out) {
  const n = cur.length;
  if (type === 0) {
    out.set(cur);
  } else if (type === 1) {
    for (let i = 0; i < n; i++) out[i] = cur[i] - (i >= bpp ? cur[i - bpp] : 0);
  } else if (type === 2) {
    for (let i = 0; i < n; i++) out[i] = cur[i] - (prev === null ? 0 : prev[i]);
  } else if (type === 3) {
    for (let i = 0; i < n; i++) {
      const left = i >= bpp ? cur[i - bpp] : 0;
      const above = prev === null ? 0 : prev[i];
      out[i] = cur[i] - ((left + above) >> 1);
    }
  } else {
    for (let i = 0; i < n; i++) {
      const a = i >= bpp ? cur[i - bpp] : 0;
      const b = prev === null ? 0 : prev[i];
      const c = prev !== null && i >= bpp ? prev[i - bpp] : 0;
      out[i] = cur[i] - paethPredictor(a, b, c);
    }
  }
}

// The minimum-sum heuristic's cost: filtered bytes read as signed values,
// summed by magnitude.
function signedSum(row) {
  let s = 0;
  for (let i = 0; i < row.length; i++) {
    const v = row[i];
    s += v < 128 ? v : 256 - v;
  }
  return s;
}

// The fewest-distinct-pairs heuristic's cost: how many distinct pairs of
// neighbouring bytes a filtered row holds. `seen` is a stamp array over all
// 65,536 pairs; `stamp` identifies this row's marks.
function distinctPairs(row, seen, stamp) {
  let n = 0;
  for (let i = 1; i < row.length; i++) {
    const pair = (row[i - 1] << 8) | row[i];
    if (seen[pair] !== stamp) {
      seen[pair] = stamp;
      n++;
    }
  }
  return n;
}

// The lowest-entropy heuristic's reward: for a row of fixed length, entropy
// falls as sum(count * log2(count)) over the byte histogram rises, so the
// filter with the largest such sum is the most predictable row.
function entropyReward(row, histogram) {
  histogram.fill(0);
  for (let i = 0; i < row.length; i++) histogram[row[i]]++;
  let reward = 0;
  for (let v = 0; v < 256; v++) {
    const c = histogram[v];
    if (c > 1) reward += c * Math.log2(c);
  }
  return reward;
}

// The brute-force choice's trial settings: a quick deflate of one row
// (filter byte included) after the bytes written before it, which stand
// in for the dictionary the real stream will have at that point. The
// trials run at level 9, the level the final stream uses: at level 6
// the proxy mis-ranks a few rows in a hundred, and those rows' filters
// cost real bytes in the level-9 stream.
// Trial deflates (per-row and block) run at memLevel 8: it ranks the
// filters the same as 9 and runs faster.
const BLOCK_SETTINGS = { level: 9, memLevel: 8 };
const BRUTE_CONTEXT = 32768;
// Rows per block in the block brute force below.
const BLOCK_ROWS = 16;

// The raw scanline data of a form: each row behind its filter byte.
// `choice` is a fixed filter type 0..4, or one of 'minsum', 'pairs',
// 'entropy', 'brute' (per-row brute force) or 'block' (one filter per
// block of rows, brute-forced). The lower filter type wins a tie.
function buildRaw(samples, width, height, bpp, choice) {
  const stride = width * bpp;
  const raw = new Uint8Array(height * (stride + 1));
  if (choice === 'block') {
    // Block brute force: one filter for a whole block of rows, chosen by
    // deflating the block's bytes (filter bytes included) with the raw
    // written before the block as the dictionary. A uniform filter over
    // a block keeps the stream's byte distribution and LZ matches
    // consistent in a way a per-row patchwork does not, and the block is
    // large enough that the trial's Huffman overhead is amortised the
    // way the real stream's is.
    const blockTrial = new Uint8Array(BLOCK_ROWS * (stride + 1));
    const blockBest = new Uint8Array(BLOCK_ROWS * (stride + 1));
    for (let y0 = 0; y0 < height; y0 += BLOCK_ROWS) {
      const rows = Math.min(BLOCK_ROWS, height - y0);
      const at = y0 * (stride + 1);
      const context = raw.subarray(Math.max(0, at - BRUTE_CONTEXT), at);
      let bestCost = Infinity;
      // Filter 3 (Average) is not tried for a whole block: it does not
      // win blocks, and its trial deflate is spent on the parse below.
      for (const t of [0, 1, 2, 4]) {
        for (let y = y0; y < y0 + rows; y++) {
          const cur = samples.subarray(y * stride, (y + 1) * stride);
          const prev = y === 0 ? null : samples.subarray((y - 1) * stride, y * stride);
          const o = (y - y0) * (stride + 1);
          blockTrial[o] = t;
          filterRow(t, cur, prev, bpp, blockTrial.subarray(o + 1, o + 1 + stride));
        }
        const trialBytes = blockTrial.subarray(0, rows * (stride + 1));
        const cost = deflateSync(
          trialBytes,
          context.length === 0 ? BLOCK_SETTINGS : { ...BLOCK_SETTINGS, dictionary: context },
        ).length;
        if (cost < bestCost) {
          bestCost = cost;
          blockBest.set(trialBytes);
        }
      }
      raw.set(blockBest.subarray(0, rows * (stride + 1)), at);
    }
    return raw;
  }
  const trials = Array.from({ length: 5 }, () => new Uint8Array(stride));
  const bruteTrial = new Uint8Array(stride + 1);
  const pairSeen = new Uint32Array(65536);
  const histogram = new Uint32Array(256);
  let stamp = 0;
  for (let y = 0; y < height; y++) {
    const cur = samples.subarray(y * stride, (y + 1) * stride);
    const prev = y === 0 ? null : samples.subarray((y - 1) * stride, y * stride);
    const at = y * (stride + 1);
    if (typeof choice === 'number') {
      raw[at] = choice;
      filterRow(choice, cur, prev, bpp, raw.subarray(at + 1, at + 1 + stride));
    } else if (choice === 'brute') {
      // Weigh each filter by deflating its row (filter byte first) with
      // the up-to-32 KiB already written as the dictionary.
      const context = raw.subarray(Math.max(0, at - BRUTE_CONTEXT), at);
      let bestType = 0;
      let bestCost = Infinity;
      for (let t = 0; t < 5; t++) {
        filterRow(t, cur, prev, bpp, trials[t]);
        bruteTrial[0] = t;
        bruteTrial.set(trials[t], 1);
        const cost = deflateSync(
          bruteTrial,
          context.length === 0 ? BLOCK_SETTINGS : { ...BLOCK_SETTINGS, dictionary: context },
        ).length;
        if (cost < bestCost) {
          bestCost = cost;
          bestType = t;
        }
      }
      raw[at] = bestType;
      raw.set(trials[bestType], at + 1);
    } else {
      let bestType = 0;
      let bestCost = Infinity;
      for (let t = 0; t < 5; t++) {
        filterRow(t, cur, prev, bpp, trials[t]);
        let cost;
        if (choice === 'minsum') cost = signedSum(trials[t]);
        else if (choice === 'pairs') cost = distinctPairs(trials[t], pairSeen, ++stamp);
        else cost = -entropyReward(trials[t], histogram);
        if (cost < bestCost) {
          bestCost = cost;
          bestType = t;
        }
      }
      raw[at] = bestType;
      raw.set(trials[bestType], at + 1);
    }
  }
  return raw;
}

// ---------------------------------------------------------------------------
// Optimal-parse deflate (zopfli-lite) for the winning raw stream: hash-
// chain match finding, a dynamic-programming parse priced by Huffman
// code lengths from a greedy first parse, and dynamic-Huffman blocks of
// about 256 KiB of input. Produces a complete zlib stream.
// ---------------------------------------------------------------------------

const MAX_DIST = 32768;
const MAX_LEN = 258;
const HASH_BITS = 18;
const HASH_SIZE = 1 << HASH_BITS;
const MAX_CHAIN = 96;

// Length codes 257..285: base lengths and extra bits.
const LEN_BASE = [3,4,5,6,7,8,9,10,11,13,15,17,19,23,27,31,35,43,51,59,67,83,99,115,131,163,195,227,258];
const LEN_EXTRA = [0,0,0,0,0,0,0,0,1,1,1,1,2,2,2,2,3,3,3,3,4,4,4,4,5,5,5,5,0];
// Distance codes 0..29: base distances and extra bits.
const DIST_BASE = [1,2,3,4,5,7,9,13,17,25,33,49,65,97,129,193,257,385,513,769,1025,1537,2049,3073,4097,6145,8193,12289,16385,24577];
const DIST_EXTRA = [0,0,0,0,1,1,2,2,3,3,4,4,5,5,6,6,7,7,8,8,9,9,10,10,11,11,12,12,13,13];

function lenCode(len) {
  // returns [symbol, extraBits, extraValue]
  let s = 28;
  while (LEN_BASE[s] > len) s--;
  return [257 + s, LEN_EXTRA[s], len - LEN_BASE[s]];
}
function distCode(dist) {
  let s = 29;
  while (DIST_BASE[s] > dist) s--;
  return [s, DIST_EXTRA[s], dist - DIST_BASE[s]];
}
// Precompute length symbol for every length 3..258.
const LEN_SYM = new Int32Array(259);
const LEN_XB = new Int32Array(259);
for (let l = 3; l <= 258; l++) { const [s, x] = lenCode(l); LEN_SYM[l] = s; LEN_XB[l] = x; }
const DIST_SYM = new Int32Array(MAX_DIST + 1);
const DIST_XB = new Int32Array(MAX_DIST + 1);
for (let d = 1; d <= MAX_DIST; d++) { const [s, x] = distCode(d); DIST_SYM[d] = s; DIST_XB[d] = x; }

const MAX_REC = 8;

// The match lengths the DP tries at a position whose longest match is
// maxL: every length to 16, then each length symbol's first length,
// then maxL itself. Ascending, so the record pointer only moves forward.
const TRIED_LENS = [];
for (let maxL = 0; maxL <= MAX_LEN; maxL++) {
  const lens = [];
  for (let l = 3; l <= Math.min(maxL, 16); l++) lens.push(l);
  if (maxL > 16) {
    for (const l of LEN_BASE) if (l > 16 && l < maxL) lens.push(l);
    lens.push(maxL);
  }
  TRIED_LENS.push(lens);
}

// Find matches at every position, keeping up to MAX_REC non-dominated
// (length, distance) records: the hash chain is walked nearest-first,
// so a candidate becomes a record when its length beats every nearer
// candidate's. Records are in increasing distance and length order; the
// first is the nearest match, the last the longest. When more than
// MAX_REC records occur, the last slot keeps tracking the longest.
// Lengths (<= 258) and distances (<= 32768) fit in 16 bits.
function findMatches(data) {
  const n = data.length;
  const recLen = new Uint16Array(n * MAX_REC);
  const recDist = new Uint16Array(n * MAX_REC);
  const recCount = new Uint8Array(n);
  const head = new Int32Array(HASH_SIZE).fill(-1);
  const prev = new Int32Array(n).fill(-1);
  // Word-wise match extension reads through a DataView over the same
  // bytes; every read stays inside [0, n) by the maxLen bound below.
  const dv = new DataView(data.buffer, data.byteOffset, data.byteLength);
  for (let i = 0; i + 2 < n; i++) {
    const b0 = data[i], b1 = data[i + 1], b2 = data[i + 2];
    const h = (((b0 << 16) | (b1 << 8) | b2) * 2654435761 >>> 14) & (HASH_SIZE - 1);
    let cand = head[h];
    let bestLen = 2;
    let wantByte = data[i + 2];
    const base = i * MAX_REC;
    let rc = 0;
    const maxLen = Math.min(MAX_LEN, n - i);
    let chain = 0;
    let chainLimit = MAX_CHAIN;
    while (cand >= 0 && i - cand <= MAX_DIST && chain < chainLimit) {
      // Quick reject: byte at bestLen must match.
      if (data[cand + bestLen] === wantByte && data[cand] === b0 && data[cand + 1] === b1 && data[cand + 2] === b2) {
        let l = 3;
        // Extend four bytes at a time, then finish byte by byte.
        while (l + 4 <= maxLen) {
          if (dv.getUint32(cand + l, true) !== dv.getUint32(i + l, true)) break;
          l += 4;
        }
        while (l < maxLen && data[cand + l] === data[i + l]) l++;
        if (l > bestLen) {
          bestLen = l;
          wantByte = data[i + l];
          if (rc < MAX_REC) {
            recLen[base + rc] = l;
            recDist[base + rc] = i - cand;
            rc++;
          } else {
            recLen[base + MAX_REC - 1] = l;
            recDist[base + MAX_REC - 1] = i - cand;
          }
          if (l >= maxLen || l >= 128) break;
          // A very good match found: only a few more candidates are worth it.
          if (l >= 96 && chainLimit > chain + 16) chainLimit = chain + 16;
        }
      }
      cand = prev[cand];
      chain++;
    }
    recCount[i] = rc;
    prev[i] = head[h];
    head[h] = i;
  }
  return { recLen, recDist, recCount };
}

// Length-limited Huffman code lengths via package-merge.
function huffmanLengths(freq, maxBits) {
  const n = freq.length;
  const lengths = new Int32Array(n);
  const symbols = [];
  for (let i = 0; i < n; i++) if (freq[i] > 0) symbols.push(i);
  if (symbols.length === 0) return lengths;
  if (symbols.length === 1) { lengths[symbols[0]] = 1; return lengths; }
  // Items are trees: {weight, sym} for a leaf, {weight, left, right} for a
  // package. A symbol's length is its appearance count over the taken items.
  const byWeight = (a, b) => a.weight - b.weight || a.tie - b.tie;
  const leaves = symbols.map((s) => ({ weight: freq[s], sym: s, tie: s })).sort(byWeight);
  let list = leaves;
  let tie = n;
  for (let level = 1; level < maxBits; level++) {
    const packages = [];
    for (let i = 0; i + 1 < list.length; i += 2) {
      packages.push({ weight: list[i].weight + list[i + 1].weight, left: list[i], right: list[i + 1], tie: tie++ });
    }
    list = leaves.concat(packages).sort(byWeight);
  }
  const take = 2 * symbols.length - 2;
  const stack = [];
  for (let i = 0; i < take && i < list.length; i++) {
    stack.push(list[i]);
    while (stack.length > 0) {
      const item = stack.pop();
      if (item.sym !== undefined) lengths[item.sym]++;
      else { stack.push(item.left); stack.push(item.right); }
    }
  }
  return lengths;
}

// Canonical codes from lengths.
function canonicalCodes(lengths) {
  const maxBits = 15;
  const blCount = new Int32Array(maxBits + 1);
  for (let i = 0; i < lengths.length; i++) if (lengths[i] > 0) blCount[lengths[i]]++;
  const nextCode = new Int32Array(maxBits + 1);
  let code = 0;
  for (let bits = 1; bits <= maxBits; bits++) {
    code = (code + blCount[bits - 1]) << 1;
    nextCode[bits] = code;
  }
  const codes = new Int32Array(lengths.length);
  for (let i = 0; i < lengths.length; i++) {
    if (lengths[i] > 0) codes[i] = nextCode[lengths[i]]++;
  }
  return codes;
}

// Bit writer (LSB-first per deflate).
class BitWriter {
  constructor() { this.bytes = []; this.buf = 0; this.nbits = 0; }
  bits(value, count) {
    this.buf |= value << this.nbits;
    this.nbits += count;
    while (this.nbits >= 8) { this.bytes.push(this.buf & 0xff); this.buf >>>= 8; this.nbits -= 8; }
  }
  // Huffman codes are written MSB-first (reversed).
  huff(code, len) {
    let rev = 0;
    for (let i = 0; i < len; i++) rev = (rev << 1) | ((code >>> i) & 1);
    this.bits(rev, len);
  }
  finish() {
    if (this.nbits > 0) { this.bytes.push(this.buf & 0xff); this.buf = 0; this.nbits = 0; }
    return Uint8Array.from(this.bytes);
  }
}

function adler32(data) {
  let a = 1, b = 0;
  for (let i = 0; i < data.length; i++) {
    a = (a + data[i]) % 65521;
    b = (b + a) % 65521;
  }
  return ((b << 16) | a) >>> 0;
}

// Tokens are a flat Int32Array: a value >= 0 is a literal byte; a value
// < 0 encodes a match as -(len * 32769 + dist) - 1 (len <= 258, dist <=
// 32768). This keeps a barely compressible image's millions of tokens
// in a few megabytes instead of hundreds.
function tokenLen(t) { return t >= 0 ? 1 : ((-t - 1) / 32769) | 0; }
function tokenDist(t) { return (-t - 1) % 32769; }

// DP optimal parse of data[start, end) given per-symbol bit costs.
// Returns the token list. Each match length is priced by the cheapest
// distance cost among the position's match records that reach it.
// Matches may reach back before `start` (the records are global) but
// never past `end`, so a block's tokens tile exactly its own span.
function optimalParse(data, matches, litCost, distCost, start = 0, end = data.length) {
  const m = end - start;
  const cost = new Float64Array(m + 1).fill(Infinity);
  const from = new Int32Array(m + 1); // previous position, relative to start
  const tokLen = new Int32Array(m + 1); // match length used to reach i (0 = literal)
  const tokDist = new Int32Array(m + 1);
  cost[0] = 0;
  const { recLen, recDist, recCount } = matches;
  // The length-symbol bit cost of every match length.
  const lenCost = new Float64Array(259);
  for (let l = 3; l <= 258; l++) lenCost[l] = litCost[LEN_SYM[l]] + LEN_XB[l];
  // The full bit cost (symbol + extra bits) of every distance, so the
  // inner loop is one table lookup per record.
  const dcByDist = new Float64Array(MAX_DIST + 1);
  for (let d = 1; d <= MAX_DIST; d++) dcByDist[d] = distCost[DIST_SYM[d]] + DIST_XB[d];
  // Scratch for one position's suffix-minimum record distance costs:
  // sufDc[r] / sufDist[r] are the cheapest distance cost (and its
  // distance) among records r..rc-1, which are exactly the records
  // reaching any length in (recLen[r-1], recLen[r]].
  const sufDc = new Float64Array(MAX_REC);
  const sufDist = new Int32Array(MAX_REC);
  for (let i = start; i < end; i++) {
    const ci = cost[i - start];
    // Literal.
    const lc = ci + litCost[data[i]];
    if (lc < cost[i + 1 - start]) { cost[i + 1 - start] = lc; from[i + 1 - start] = i - start; tokLen[i + 1 - start] = 0; }
    // Matches: try every length to 16, then each length symbol's first
    // length, then the longest. Tried lengths increase, so a pointer
    // into the records (ascending length) only moves forward.
    const rc = recCount[i];
    if (rc === 0) continue;
    const base = i * MAX_REC;
    const maxL = Math.min(recLen[base + rc - 1], end - i);
    if (maxL < 3) continue;
    let runDc = Infinity;
    let runDist = 0;
    for (let r = rc - 1; r >= 0; r--) {
      const dc = dcByDist[recDist[base + r]];
      if (dc < runDc) { runDc = dc; runDist = recDist[base + r]; }
      sufDc[r] = runDc;
      sufDist[r] = runDist;
    }
    let rp = 0;
    const tried = TRIED_LENS[maxL];
    for (let ti = 0; ti < tried.length; ti++) {
      const l = tried[ti];
      while (rp < rc && recLen[base + rp] < l) rp++;
      if (rp >= rc) break;
      const j = i + l - start;
      const c = ci + lenCost[l] + sufDc[rp];
      if (c < cost[j]) { cost[j] = c; from[j] = i - start; tokLen[j] = l; tokDist[j] = sufDist[rp]; }
    }
  }
  // Backtrack.
  const rev = [];
  let pos = m;
  while (pos > 0) {
    const p = from[pos];
    const l = tokLen[pos];
    if (l === 0) rev.push(data[start + p]);
    else rev.push(-(l * 32769 + tokDist[pos]) - 1);
    pos = p;
  }
  rev.reverse();
  return Int32Array.from(rev);
}

function countFreq(tokens) {
  const litFreq = new Int32Array(288);
  const distFreq = new Int32Array(32);
  for (let i = 0; i < tokens.length; i++) {
    const t = tokens[i];
    if (t >= 0) litFreq[t]++;
    else { litFreq[LEN_SYM[tokenLen(t)]]++; distFreq[DIST_SYM[tokenDist(t)]]++; }
  }
  litFreq[256]++; // end of block
  return { litFreq, distFreq };
}

// Greedy parse (longest match, one-step lazy) for the initial costs.
function greedyParse(data, matches) {
  const rev = [];
  const { recLen, recDist, recCount } = matches;
  const longestAt = (i) => {
    const rc = recCount[i];
    return rc === 0 ? 0 : recLen[i * MAX_REC + rc - 1];
  };
  let i = 0;
  const n = data.length;
  while (i < n) {
    const L = longestAt(i);
    if (L >= 3 && i + 1 < n && longestAt(i + 1) > L) {
      rev.push(data[i]); i++;
    } else if (L >= 3) {
      const rc = recCount[i];
      const l = Math.min(L, n - i);
      rev.push(-(l * 32769 + recDist[i * MAX_REC + rc - 1]) - 1); i += l;
    } else {
      rev.push(data[i]); i++;
    }
  }
  return Int32Array.from(rev);
}

function encodeBlock(bw, tokens, litLengths, distLengths, isFinal) {
  const litCodes = canonicalCodes(litLengths);
  const distCodes = canonicalCodes(distLengths);
  bw.bits(isFinal ? 1 : 0, 1);
  bw.bits(2, 2); // dynamic Huffman
  // Trim trailing zero lengths.
  let hlit = 288;
  while (hlit > 257 && litLengths[hlit - 1] === 0) hlit--;
  let hdist = 32;
  while (hdist > 1 && distLengths[hdist - 1] === 0) hdist--;
  bw.bits(hlit - 257, 5);
  bw.bits(hdist - 1, 5);
  // Code-length sequence with RLE.
  const seq = [];
  for (let i = 0; i < hlit; i++) seq.push(litLengths[i]);
  for (let i = 0; i < hdist; i++) seq.push(distLengths[i]);
  // RLE encode: symbols 0..15 literal, 16 = repeat prev 3-6, 17 = zeros 3-10, 18 = zeros 11-138.
  const rle = [];
  let i = 0;
  while (i < seq.length) {
    const v = seq[i];
    let run = 1;
    while (i + run < seq.length && seq[i + run] === v) run++;
    if (v === 0) {
      let r = run;
      while (r >= 11) { const take = Math.min(r, 138); rle.push([18, take - 11, 7]); r -= take; }
      if (r >= 3) { rle.push([17, r - 3, 3]); r = 0; }
      while (r > 0) { rle.push([0, 0, 0]); r--; }
    } else {
      rle.push([v, 0, 0]);
      let r = run - 1;
      while (r >= 3) { const take = Math.min(r, 6); rle.push([16, take - 3, 2]); r -= take; }
      while (r > 0) { rle.push([v, 0, 0]); r--; }
    }
    i += run;
  }
  const clFreq = new Int32Array(19);
  for (const [s] of rle) clFreq[s]++;
  const clLengths = huffmanLengths(clFreq, 7);
  const clCodes = canonicalCodes(clLengths);
  const CL_ORDER = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];
  let hclen = 19;
  while (hclen > 4 && clLengths[CL_ORDER[hclen - 1]] === 0) hclen--;
  bw.bits(hclen - 4, 4);
  for (let k = 0; k < hclen; k++) bw.bits(clLengths[CL_ORDER[k]], 3);
  for (const [s, extra, xbits] of rle) {
    bw.huff(clCodes[s], clLengths[s]);
    if (xbits > 0) bw.bits(extra, xbits);
  }
  for (let i = 0; i < tokens.length; i++) {
    const t = tokens[i];
    if (t >= 0) {
      bw.huff(litCodes[t], litLengths[t]);
    } else {
      const len = tokenLen(t);
      const dist = tokenDist(t);
      const ls = LEN_SYM[len];
      bw.huff(litCodes[ls], litLengths[ls]);
      if (LEN_XB[len] > 0) bw.bits(len - LEN_BASE[ls - 257], LEN_XB[len]);
      const ds = DIST_SYM[dist];
      bw.huff(distCodes[ds], distLengths[ds]);
      if (DIST_XB[dist] > 0) bw.bits(dist - DIST_BASE[ds], DIST_XB[dist]);
    }
  }
  bw.huff(litCodes[256], litLengths[256]);
}

const BLOCK_BYTES = 262144;

// Token-index block boundaries for a token stream: a block ends at the
// first token that brings its input span to at least BLOCK_BYTES.
function blockEnds(tokens) {
  const ends = [];
  let acc = 0;
  for (let t = 0; t < tokens.length; t++) {
    acc += tokenLen(tokens[t]);
    if (acc >= BLOCK_BYTES && t + 1 < tokens.length) {
      ends.push(t + 1);
      acc = 0;
    }
  }
  ends.push(tokens.length);
  return ends;
}

// Per-symbol bit costs from Huffman lengths; a symbol with no code
// gets a large cost so the parse avoids it unless forced.
function costsOf(lengths) {
  const costs = new Float64Array(lengths.length);
  for (let s = 0; s < lengths.length; s++) costs[s] = lengths[s] > 0 ? lengths[s] : 32;
  return costs;
}

function concatTokens(parts) {
  let total = 0;
  for (const p of parts) total += p.length;
  const out = new Int32Array(total);
  let at = 0;
  for (const p of parts) {
    out.set(p, at);
    at += p.length;
  }
  return out;
}

// Encode a token list as a complete zlib stream, in the blocks `ends`
// delimits (token indices), each with its own Huffman tables.
function encodeTokens(data, tokens, ends = blockEnds(tokens)) {
  const bw = new BitWriter();
  let start = 0;
  for (let b = 0; b < ends.length; b++) {
    const slice = tokens.subarray(start, ends[b]);
    const f = countFreq(slice);
    encodeBlock(bw, slice, huffmanLengths(f.litFreq, 15), huffmanLengths(f.distFreq, 15), b === ends.length - 1);
    start = ends[b];
  }
  const deflated = bw.finish();
  const adler = adler32(data);
  const out = new Uint8Array(2 + deflated.length + 4);
  out[0] = 0x78; out[1] = 0xda;
  out.set(deflated, 2);
  out[2 + deflated.length] = (adler >>> 24) & 0xff;
  out[3 + deflated.length] = (adler >>> 16) & 0xff;
  out[4 + deflated.length] = (adler >>> 8) & 0xff;
  out[5 + deflated.length] = adler & 0xff;
  return out;
}

function deflateOptimal(data, zlibLength) {
  const matches = findMatches(data);
  // Price symbols by the Huffman lengths of a greedy parse and parse
  // optimally under those prices. Then re-price block by block — the
  // encoder writes each block with its own Huffman tables, so the
  // parse that matters is priced by the block's own lengths — and
  // parse each block again under its own prices, keeping the smaller
  // stream each time. Later parses are skipped when the first already
  // loses to the zlib stream by more than the re-pricing can recover
  // (about 1%), and once a parse gains too little to pay for another.
  let tokens = greedyParse(data, matches);
  let best = null;
  let prevStreamLen = Infinity;
  for (let iter = 0; iter < 4; iter++) {
    // Later parses cost a full DP pass over the raw and gain a
    // shrinking fraction of the previous parse's gain, so they are
    // spent only where the raw is small enough to afford them: the
    // third parse up to RGB-sized raws, the fourth only on
    // one-byte-per-pixel raws.
    if (iter === 2 && data.length > 2800000) break;
    if (iter === 3 && data.length > 1000000) break;
    let ends;
    if (iter === 0) {
      const { litFreq, distFreq } = countFreq(tokens);
      const litCost = costsOf(huffmanLengths(litFreq, 15));
      const distCost = costsOf(huffmanLengths(distFreq, 15));
      tokens = optimalParse(data, matches, litCost, distCost);
      ends = blockEnds(tokens);
    } else {
      const prevEnds = blockEnds(tokens);
      const parts = [];
      ends = [];
      let tokStart = 0;
      let byteStart = 0;
      let tokTotal = 0;
      for (const tokEnd of prevEnds) {
        const slice = tokens.subarray(tokStart, tokEnd);
        let byteEnd = byteStart;
        for (let t = 0; t < slice.length; t++) byteEnd += tokenLen(slice[t]);
        const { litFreq, distFreq } = countFreq(slice);
        const litCost = costsOf(huffmanLengths(litFreq, 15));
        const distCost = costsOf(huffmanLengths(distFreq, 15));
        const blockTokens = optimalParse(data, matches, litCost, distCost, byteStart, byteEnd);
        parts.push(blockTokens);
        tokTotal += blockTokens.length;
        ends.push(tokTotal);
        tokStart = tokEnd;
        byteStart = byteEnd;
      }
      tokens = concatTokens(parts);
    }
    const stream = encodeTokens(data, tokens, ends);
    if (best === null || stream.length < best.length) best = stream;
    if (best.length * 1000 > zlibLength * 1015) break;
    // A further parse only pays when the last one still gained real
    // bytes; once the re-pricing has converged, stop.
    if (prevStreamLen - stream.length < Math.max(24, stream.length >> 11)) break;
    prevStreamLen = stream.length;
  }
  return best;
}

// ---------------------------------------------------------------------------
// The squeeze: screen every (form, filter choice) at deflate level 6, add
// brute-force filterings of the channel form, then re-deflate the best raw
// streams at level 9 under a few fixed zlib settings and keep the
// smallest stream overall.
// ---------------------------------------------------------------------------

const SCREEN_SETTINGS = { level: 6, memLevel: 8, strategy: constants.Z_DEFAULT_STRATEGY };
const FINAL_SETTINGS = [
  { level: 9, memLevel: 8, strategy: constants.Z_DEFAULT_STRATEGY },
  { level: 9, memLevel: 9, strategy: constants.Z_DEFAULT_STRATEGY },
  { level: 9, memLevel: 8, strategy: constants.Z_FILTERED },
];
// Which final settings each finalist (by screen rank) is re-deflated
// under: the plain level-9 settings only. The filtered strategy and
// memLevel 9 no longer earn their deflates: the optimal parse below
// usually beats every zlib stream, and where it does not, the plain
// settings are the ones that win. Indices into FINAL_SETTINGS.
const FINAL_PLAN = [[0], [0], [0]];
// Fixed filter 3 (Average) is left to the per-row choices, which can
// still pick it row by row; as a whole-image fixed choice it does not
// earn its screening deflate. Palette forms are screened with fewer
// choices: index residuals are rarely smooth, so the fixed Sub/Up/Paeth
// choices do not earn theirs there either.
const CHOICES_BY_KIND = {
  'palette-count': [0, 'pairs'],
  'palette-luminance': [0, 'pairs'],
  channel: [0, 'minsum', 'pairs'],
};
// How many screened streams reach the final, and how many distinct forms
// among them also get a per-row brute-force filtering (only the channel
// form is eligible, so at most one). Three finalists suffice: the
// level-9 brute trials cost more than the level-6 ones did, and the
// fourth finalist's extra level-9 deflate pays for them.
const FINALIST_COUNT = 3;
const BRUTE_FORMS = 2;

// Bytes a form's PLTE/tRNS chunks add around the IDAT stream (12 bytes of
// length, type and CRC per chunk). IHDR/IEND/IDAT overhead is constant.
function sideChunkBytes(form) {
  let n = 0;
  if (form.plte !== null) n += 12 + form.plte.length;
  if (form.trns !== null) n += 12 + form.trns.length;
  return n;
}

function squeeze(rgba, width, height) {
  // Screen: keep the best few (form, raw) pairs by level-6 weight.
  const finalists = [];
  const offer = (form, raw, stream) => {
    finalists.push({ form, raw, stream, weight: stream.length + sideChunkBytes(form) });
    finalists.sort((a, b) => a.weight - b.weight);
    if (finalists.length > FINALIST_COUNT) finalists.pop();
  };
  const forms = formsFor(rgba);
  for (const form of forms) {
    for (const choice of CHOICES_BY_KIND[form.kind]) {
      const raw = buildRaw(form.samples, width, height, form.bpp, choice);
      offer(form, raw, deflateSync(raw, SCREEN_SETTINGS));
    }
  }

  // Brute force: the channel form among the finalists also gets a
  // per-row brute-force filtering, weighed the same way. Palette forms
  // are skipped: their per-row brute-force filterings never won the
  // final (the count ordering's indices jump between unrelated
  // colours, and the luminance ordering's choices still lose once the
  // PLTE bytes are counted), so the trials are spent on the channel
  // form instead.
  const bruteForms = [];
  for (const f of finalists) {
    // Per-row trials cost a deflate per row per filter, so they are
    // spent only on one-byte-per-pixel forms (grey), where they are
    // cheap and where they win; wider forms rely on the block brute
    // force below.
    if (f.form.kind !== 'channel' || f.form.bpp !== 1) continue;
    if (!bruteForms.includes(f.form)) bruteForms.push(f.form);
    if (bruteForms.length === BRUTE_FORMS) break;
  }
  for (const form of bruteForms) {
    const raw = buildRaw(form.samples, width, height, form.bpp, 'brute');
    offer(form, raw, deflateSync(raw, SCREEN_SETTINGS));
  }

  // The channel form also gets a block-brute filtering (one filter per
  // block of rows), weighed the same way. One-byte-per-pixel forms skip
  // it: the per-row brute force above already covers their filter
  // choices more finely, and the block trials are spent on the wider
  // forms where per-row trials are too expensive.
  for (const form of forms) {
    if (form.kind !== 'channel' || form.bpp === 1) continue;
    const raw = buildRaw(form.samples, width, height, form.bpp, 'block');
    offer(form, raw, deflateSync(raw, SCREEN_SETTINGS));
  }

  // Final: re-deflate each finalist's raw at level 9 under the settings
  // FINAL_PLAN assigns its rank; never worse than the screened streams.
  const best = finalists[0];
  let winner = { form: best.form, stream: best.stream, weight: best.weight, raw: best.raw };
  const consider = (form, raw, settings) => {
    const stream = deflateSync(raw, settings);
    const weight = stream.length + sideChunkBytes(form);
    if (weight < winner.weight) winner = { form, stream, weight, raw };
  };
  for (let i = 0; i < finalists.length; i++) {
    // The third finalist only earns its level-9 deflate when the screen
    // put it close to the leader; a distant third does not overtake at
    // level 9, and the deflate is spent on the optimal parse instead.
    if (i >= 2 && finalists[i].weight * 100 > finalists[0].weight * 103) continue;
    // The second finalist likewise only earns its deflate when close:
    // a screen gap over 1.5% does not close at level 9.
    if (i === 1 && finalists[i].weight * 1000 > finalists[0].weight * 1015) continue;
    for (const s of FINAL_PLAN[i]) consider(finalists[i].form, finalists[i].raw, FINAL_SETTINGS[s]);
  }

  // Optimal-parse deflate of the winning raw, whatever form won; keep
  // it when smaller. A large raw that already compresses below 1.25%
  // skips it: the parse gains least there and its match search is the
  // entry's main cost, so the guard bounds the worst case.
  if (!(winner.raw.length > 3000000 && winner.weight * 80 < winner.raw.length)) {
    const optStream = deflateOptimal(winner.raw, winner.stream.length);
    const optWeight = optStream.length + sideChunkBytes(winner.form);
    if (optWeight < winner.weight) winner = { form: winner.form, stream: optStream, weight: optWeight, raw: winner.raw };
  }

  return assemblePng(width, height, winner.form, new Uint8Array(winner.stream));
}

// ---------------------------------------------------------------------------
// Main: answer every instance under the input directory.
// ---------------------------------------------------------------------------

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

for (const id of readdirSync(INPUT_DIR).sort()) {
  const image = decodePng(new Uint8Array(readFileSync(join(INPUT_DIR, id, 'image.png'))));
  mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
  writeFileSync(join(OUTPUT_DIR, id, 'image.png'), squeeze(image.rgba, image.width, image.height));
}
