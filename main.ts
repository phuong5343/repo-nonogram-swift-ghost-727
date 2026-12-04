// Nonogram solver for make.fun nonogram-solver-01-run-20261202.
// Exact DP line solver (forward/backward placement reachability) + queue
// propagation + failed-literal (consensus) cell probing + placement DFS.
// Deterministic: every unit of work is charged against step budgets; no
// clock, no randomness, no environment reads beyond the two fixed dirs.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const INPUT = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// Cell states: 0 unknown, 1 filled, 2 empty.
let steps = 0;

// Scratch buffers reused by solveLine (max line 70, max ~35 blocks).
// solveLine is never re-entered, so sharing is safe; callers must consume
// the returned buffer before the next solveLine call.
const SCRATCH_N = 71;
const SCRATCH_K = 36;
const prefBuf = new Uint8Array(SCRATCH_N * SCRATCH_K);
const suffBuf = new Uint8Array(SCRATCH_N * SCRATCH_K);
const emptyPrefBuf = new Int32Array(SCRATCH_N);
const canFillBuf = new Uint8Array(SCRATCH_N);
const diffBuf = new Int32Array(SCRATCH_N + 1);
const outBuf = new Int8Array(SCRATCH_N);

// Solve one line exactly. line[i]: 0 unknown, 1 filled, 2 empty.
// Returns null when no placement satisfies the clues and the known cells,
// otherwise an Int8Array view of forced values (0 = still undetermined).
function solveLine(line: Int8Array, clues: number[]): Int8Array | null {
  const n = line.length;
  const k = clues.length;
  const W = k + 1;
  steps += (n + 1) * W * 2 + n * W;
  const pref = prefBuf;
  const suff = suffBuf;
  const emptyPref = emptyPrefBuf;
  // emptyPref[t] = number of forced-empty cells among line[0..t).
  emptyPref[0] = 0;
  for (let i = 0; i < n; i++) emptyPref[i + 1] = emptyPref[i] + (line[i] === 2 ? 1 : 0);
  const filledOk = (s: number, e: number): boolean => emptyPref[e] - emptyPref[s] === 0;

  // pref[i*W+j]: first j blocks fit inside cells [0, i).
  pref.fill(0, 0, (n + 1) * W);
  pref[0] = 1;
  for (let i = 1; i <= n; i++) {
    pref[i * W] = line[i - 1] !== 1 && pref[(i - 1) * W] ? 1 : 0;
  }
  for (let i = 1; i <= n; i++) {
    for (let j = 1; j <= k; j++) {
      let v = 0;
      if (line[i - 1] !== 1 && pref[(i - 1) * W + j]) {
        v = 1;
      } else {
        const c = clues[j - 1];
        if (i >= c && filledOk(i - c, i)) {
          if (j === 1) {
            if (pref[(i - c) * W]) v = 1;
          } else if (i - c - 1 >= 0 && line[i - c - 1] !== 1 && pref[(i - c - 1) * W + j - 1]) {
            v = 1;
          }
        }
      }
      pref[i * W + j] = v;
    }
  }
  // suff[i*W+j]: blocks j..k-1 fit inside cells [i, n).
  suff.fill(0, 0, (n + 1) * W);
  suff[n * W + k] = 1;
  for (let i = n - 1; i >= 0; i--) {
    suff[i * W + k] = line[i] !== 1 && suff[(i + 1) * W + k] ? 1 : 0;
  }
  for (let i = n - 1; i >= 0; i--) {
    for (let j = k - 1; j >= 0; j--) {
      let v = 0;
      if (line[i] !== 1 && suff[(i + 1) * W + j]) {
        v = 1;
      } else {
        const c = clues[j];
        if (i + c <= n && filledOk(i, i + c)) {
          if (j === k - 1) {
            if (suff[(i + c) * W + k]) v = 1;
          } else if (i + c < n && line[i + c] !== 1 && suff[(i + c + 1) * W + j + 1]) {
            v = 1;
          }
        }
      }
      suff[i * W + j] = v;
    }
  }
  if (!pref[n * W + k]) return null;

  // canFill[p]: some placement covers p. Per block, mark valid starts with a
  // difference array so marking costs O(n) per block, not O(n*c).
  const canFill = canFillBuf;
  canFill.fill(0, 0, n);
  const diff = diffBuf;
  diff.fill(0, 0, n + 1);
  for (let j = 0; j < k; j++) {
    const c = clues[j];
    for (let s = 0; s + c <= n; s++) {
      if (!filledOk(s, s + c)) continue;
      let left = 0;
      if (j === 0) left = pref[s * W];
      else if (s >= 1 && line[s - 1] !== 1 && pref[(s - 1) * W + j]) left = 1;
      if (!left) continue;
      let right = 0;
      if (j === k - 1) right = suff[(s + c) * W + k];
      else if (s + c < n && line[s + c] !== 1 && suff[(s + c + 1) * W + j + 1]) right = 1;
      if (!right) continue;
      diff[s]++;
      diff[s + c]--;
    }
  }
  let run = 0;
  for (let p = 0; p < n; p++) {
    run += diff[p];
    if (run > 0) canFill[p] = 1;
  }
  const out = outBuf;
  for (let p = 0; p < n; p++) {
    let canEmpty = 0;
    if (line[p] !== 1) {
      for (let j = 0; j <= k; j++) {
        if (pref[p * W + j] && suff[(p + 1) * W + j]) { canEmpty = 1; break; }
      }
    }
    const cf = line[p] === 2 ? 0 : canFill[p];
    if (!canEmpty && !cf) return null;
    if (!canEmpty) out[p] = 1;
    else if (!cf) out[p] = 2;
    else out[p] = 0;
  }
  return out.subarray(0, n);
}

// Cheap consistency check for a fully known line: extract block runs.
function validateLine(line: Int8Array, clues: number[]): boolean {
  let bi = 0;
  let run = 0;
  for (let i = 0; i < line.length; i++) {
    if (line[i] === 1) {
      run++;
    } else if (run > 0) {
      if (bi >= clues.length || clues[bi] !== run) return false;
      bi++;
      run = 0;
    }
  }
  if (run > 0) {
    if (bi >= clues.length || clues[bi] !== run) return false;
    bi++;
  }
  return bi === clues.length;
}

// Scratch for propagate (never re-entered, so sharing is safe): the line
// buffer, the in-queue flags (max 70 rows + 70 columns) and the queue.
const propLineBuf = new Int8Array(70);
const propInQBuf = new Uint8Array(140);
const propQueue: number[] = [];

// Propagate line solving over the grid until fixpoint.
// seed: line indices to start from (null = all lines). Lines are 0..H-1 rows,
// H..H+W-1 columns. Returns 0 contradiction, 1 solved, 2 stuck, 3 budget out.
function propagate(
  g: Int8Array, W: number, H: number,
  rowClues: number[][], colClues: number[][],
  seed: number[] | null, limit: number,
): number {
  const total = H + W;
  const inQ = propInQBuf;
  inQ.fill(0, 0, total);
  const q = propQueue;
  q.length = 0;
  if (seed) {
    for (const l of seed) if (!inQ[l]) { inQ[l] = 1; q.push(l); }
  } else {
    for (let l = 0; l < total; l++) { inQ[l] = 1; q.push(l); }
  }
  const line = propLineBuf;
  let head = 0;
  while (head < q.length) {
    if (steps > limit) return 3;
    const l = q[head++];
    inQ[l] = 0;
    const isRow = l < H;
    const n = isRow ? W : H;
    const clues = isRow ? rowClues[l] : colClues[l - H];
    const off = isRow ? l : l - H;
    for (let i = 0; i < n; i++) line[i] = isRow ? g[l * W + i] : g[i * W + off];
    let hasUnknown = false;
    for (let i = 0; i < n; i++) if (line[i] === 0) { hasUnknown = true; break; }
    if (!hasUnknown) {
      if (!validateLine(line.subarray(0, n), clues)) return 0;
      continue;
    }
    const forced = solveLine(line.subarray(0, n), clues);
    if (forced === null) return 0;
    // Only the crossing lines of cells this solve actually changed need
    // re-solving; re-queueing every crossing line floods the queue.
    for (let i = 0; i < n; i++) {
      if (forced[i] !== 0 && line[i] === 0) {
        if (isRow) {
          g[l * W + i] = forced[i];
          const li = H + i;
          if (!inQ[li]) { inQ[li] = 1; q.push(li); }
        } else {
          g[i * W + off] = forced[i];
          if (!inQ[i]) { inQ[i] = 1; q.push(i); }
        }
      }
    }
  }
  for (let i = 0; i < W * H; i++) if (g[i] === 0) return 2;
  return 1;
}

// Work cap for a single probe: a probe that needs more than this is treated
// as inconclusive so one expensive probe cannot eat a whole pass.
const PROBE_CAP = 200000;

// Try one assumption on a copy; returns 0 contradiction, 1 solved,
// 2 stuck, 3 global-budget out. On solved/stuck the resulting grid is
// returned. A probe that only hits its own per-probe cap counts as stuck.
function probe(
  g: Int8Array, W: number, H: number,
  rowClues: number[][], colClues: number[][],
  r: number, c: number, val: number, limit: number,
): { st: number; grid: Int8Array | null } {
  const g2 = Int8Array.from(g);
  g2[r * W + c] = val;
  const probeLimit = Math.min(limit, steps + PROBE_CAP);
  const st = propagate(g2, W, H, rowClues, colClues, [r, H + c], probeLimit);
  if (st === 3 && steps <= limit) return { st: 2, grid: null };
  return { st, grid: st === 0 || st === 3 ? null : g2 };
}

// One full failed-literal pass: scan every unknown cell once (most
// constrained lines first); if one value contradicts, fix the other.
// Returns 0 contradiction, 1 solved, 2 stuck, 3 budget out.
function probePass(
  g: Int8Array, W: number, H: number,
  rowClues: number[][], colClues: number[][],
  score: Float64Array, limit: number, passBudget: number,
): number {
  const cells: number[] = [];
  for (let i = 0; i < W * H; i++) if (g[i] === 0) cells.push(i);
  cells.sort((a, b) => score[b] - score[a] || a - b);
  const passStart = steps;
  for (const idx of cells) {
    if (steps - passStart > passBudget) return 3;
    if (g[idx] !== 0) continue;
    const r = Math.floor(idx / W);
    const c = idx % W;
    for (const val of [1, 2]) {
      const res = probe(g, W, H, rowClues, colClues, r, c, val, limit);
      if (res.st === 0) {
        g[idx] = val === 1 ? 2 : 1;
        const st = propagate(g, W, H, rowClues, colClues, [r, H + c], limit);
        if (st === 0) return 0;
        if (st === 1) return 1;
        if (st === 3) return 3;
        break;
      }
      if (res.st === 1) {
        g.set(res.grid!);
        return 1;
      }
      if (res.st === 3) return 3;
      // stuck: try the other value.
    }
  }
  return 2;
}

const MAX_DEPTH = 5000;

// Depth-first search over single cells (most constrained first), with
// propagation at each node. Assumes g is already propagated.
function dfs(
  g: Int8Array, W: number, H: number,
  rowClues: number[][], colClues: number[][],
  score: Float64Array, limit: number, depth: number,
): number {
  if (steps > limit) return 3;
  if (depth >= MAX_DEPTH) return 2;
  let best = -1;
  let bestScore = -1;
  for (let i = 0; i < W * H; i++) {
    if (g[i] === 0 && score[i] > bestScore) { bestScore = score[i]; best = i; }
  }
  if (best < 0) return 1;
  const r = Math.floor(best / W);
  const c = best % W;
  let sawStuck = false;
  for (const val of [1, 2]) {
    const g2 = Int8Array.from(g);
    g2[best] = val;
    const st = propagate(g2, W, H, rowClues, colClues, [r, H + c], limit);
    if (st === 0) continue;
    if (st === 1) { g.set(g2); return 1; }
    if (st === 3) return 3;
    const res = dfs(g2, W, H, rowClues, colClues, score, limit, depth + 1);
    if (res === 1) { g.set(g2); return 1; }
    if (res === 3) return 3;
    if (res === 2) sawStuck = true;
  }
  return sawStuck ? 2 : 0;
}

function countUnknown(g: Int8Array): number {
  let n = 0;
  for (let i = 0; i < g.length; i++) if (g[i] === 0) n++;
  return n;
}

// Per-puzzle step budgets, scaled by area so the whole set stays well
// inside the 60 s wall on a slower machine. The 40-50 tier needs ~90M
// steps on practice (i005); the 60-70 tier is far looser and gets a
// bounded share so it cannot starve the set.
function puzzleBudget(W: number, H: number): number {
  const area = W * H;
  if (area <= 700) return 600_000;
  if (area <= 1300) return 3_000_000;
  if (area <= 2200) return 120_000_000;
  return 50_000_000;
}

function solvePuzzle(W: number, H: number, rowClues: number[][], colClues: number[][]): Int8Array {
  steps = 0;
  const limit = puzzleBudget(W, H);
  const g = new Int8Array(W * H);
  // Per-cell score: tightness of its row + tightness of its column.
  const score = new Float64Array(W * H);
  const rowTight = new Float64Array(H);
  const colTight = new Float64Array(W);
  for (let r = 0; r < H; r++) {
    let sum = 0;
    for (const c of rowClues[r]) sum += c;
    rowTight[r] = (sum + rowClues[r].length - 1) / W;
  }
  for (let c = 0; c < W; c++) {
    let sum = 0;
    for (const v of colClues[c]) sum += v;
    colTight[c] = (sum + colClues[c].length - 1) / H;
  }
  for (let r = 0; r < H; r++) {
    for (let c = 0; c < W; c++) score[r * W + c] = rowTight[r] + colTight[c];
  }

  let st = propagate(g, W, H, rowClues, colClues, null, limit);
  if (st === 1) return g;
  const passBudget = Math.floor(limit / 2);
  for (let pass = 0; pass < 8; pass++) {
    if (steps > limit) break;
    const before = countUnknown(g);
    st = probePass(g, W, H, rowClues, colClues, score, limit, passBudget);
    if (st === 1) return g;
    if (st === 0 || st === 3) break;
    st = propagate(g, W, H, rowClues, colClues, null, limit);
    if (st === 1) return g;
    const after = countUnknown(g);
    if (after === before) break;
    // Unproductive probing (a near-empty pass on a loose puzzle) means
    // probing will not crack this puzzle: stop probing and spend the
    // remaining budget on DFS instead.
    if (before - after < Math.max(8, Math.floor(before / 500))) break;
  }
  if (steps <= limit) {
    const st2 = dfs(g, W, H, rowClues, colClues, score, limit, 0);
    if (st2 === 1) return g;
  }
  return g;
}

function parseClue(line: string): number[] {
  const t = line.trim();
  if (t === '') return [];
  const nums = t.split(/\s+/).map(Number);
  if (nums.length === 1 && nums[0] === 0) return [];
  return nums;
}

function main(): void {
  const ids = readdirSync(INPUT).sort();
  for (const id of ids) {
    let text: string;
    try {
      text = readFileSync(join(INPUT, id, 'puzzle.txt'), 'utf8');
    } catch {
      continue;
    }
    const lines = text.split('\n');
    const [W, H] = lines[0]!.trim().split(/\s+/).map(Number);
    const rowClues: number[][] = [];
    const colClues: number[][] = [];
    for (let r = 0; r < H; r++) rowClues.push(parseClue(lines[1 + r] ?? ''));
    for (let c = 0; c < W; c++) colClues.push(parseClue(lines[1 + H + c] ?? ''));
    const g = solvePuzzle(W, H, rowClues, colClues);
    const out: string[] = [];
    for (let r = 0; r < H; r++) {
      let row = '';
      for (let c = 0; c < W; c++) row += g[r * W + c] === 1 ? '#' : '.';
      out.push(row);
    }
    mkdirSync(join(OUTPUT, id), { recursive: true });
    writeFileSync(join(OUTPUT, id, 'solution.txt'), out.join('\n') + '\n');
  }
}

main();
