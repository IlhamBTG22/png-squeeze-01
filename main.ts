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
//      it) and a block one (one filter per block of rows, chosen by
//      deflating the whole block the same way).
//   6. Deflate the best filtered streams again at level 9 (a few fixed
//      zlib settings) and keep the smallest stream overall.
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
const BRUTE_SETTINGS = { level: 9, memLevel: 9 };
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
      for (let t = 0; t < 5; t++) {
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
          context.length === 0 ? BRUTE_SETTINGS : { ...BRUTE_SETTINGS, dictionary: context },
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
          context.length === 0 ? BRUTE_SETTINGS : { ...BRUTE_SETTINGS, dictionary: context },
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
// under: the best gets every setting, the runner-up the plain and the
// filtered strategy (the two that win in practice), the last the plain
// one. Indices into FINAL_SETTINGS.
const FINAL_PLAN = [[0, 1, 2], [0, 2], [0]];
// Fixed filter 3 (Average) is left to the per-row choices, which can
// still pick it row by row; as a whole-image fixed choice it does not
// earn its screening deflate. Palette forms are screened with fewer
// choices: index residuals are rarely smooth, so the fixed Sub/Up/Paeth
// choices do not earn theirs there either.
const CHOICES_BY_KIND = {
  'palette-count': [0, 'minsum', 'pairs'],
  'palette-luminance': [0, 'minsum', 'pairs', 'entropy'],
  channel: [0, 1, 2, 4, 'minsum', 'pairs', 'entropy'],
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
    if (f.form.kind !== 'channel') continue;
    if (!bruteForms.includes(f.form)) bruteForms.push(f.form);
    if (bruteForms.length === BRUTE_FORMS) break;
  }
  for (const form of bruteForms) {
    const raw = buildRaw(form.samples, width, height, form.bpp, 'brute');
    offer(form, raw, deflateSync(raw, SCREEN_SETTINGS));
  }

  // The channel form also gets a block-brute filtering (one filter per
  // block of rows), weighed the same way.
  for (const form of forms) {
    if (form.kind !== 'channel') continue;
    const raw = buildRaw(form.samples, width, height, form.bpp, 'block');
    offer(form, raw, deflateSync(raw, SCREEN_SETTINGS));
  }

  // Final: re-deflate each finalist's raw at level 9 under the settings
  // FINAL_PLAN assigns its rank; never worse than the screened streams.
  const best = finalists[0];
  let winner = { form: best.form, stream: best.stream, weight: best.weight };
  const consider = (form, raw, settings) => {
    const stream = deflateSync(raw, settings);
    const weight = stream.length + sideChunkBytes(form);
    if (weight < winner.weight) winner = { form, stream, weight };
  };
  for (let i = 0; i < finalists.length; i++) {
    for (const s of FINAL_PLAN[i]) consider(finalists[i].form, finalists[i].raw, FINAL_SETTINGS[s]);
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
