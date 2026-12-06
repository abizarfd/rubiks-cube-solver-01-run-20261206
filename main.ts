// Rubik's Cube solver v3 — Kociemba two-phase, tuned by measurement.
// Built for make.fun rubiks-cube-solver-01-run-20261206 as a revision of
// the v2 entry (practice 697,902): v3 keeps v2's cube model and pruning
// tables and reworks how the search budget is spent, because that is
// where the practice runs showed the score was being left behind.
//
// What the practice data taught us (measured on the kit's practice set,
// 1 CPU, per-instance lengths in HTM):
//   * The phase-2 lower bound is a weak predictor: on the best endpoints
//     the true optimal phase-2 distance runs 5-7 moves ABOVE the bound
//     (e.g. lb2=4, true 11). So a quick phase-2 capped at lb2+2 misses
//     most improving completions, and ranking endpoints by lb barely
//     predicts the true total. v3 therefore re-tries the best endpoints
//     with a cap that only admits strictly improving totals.
//   * Later orientations were starved: v2 gave variants after the first
//     only 800k phase-1 nodes, but the winning endpoint for one practice
//     cube only appears with a 3M-node phase-1 search. v3 gives every
//     orientation the full phase-1 budget.
//   * Full-cube optimal IDA* is not viable here: 50M nodes in ~7.5 s
//     prove nothing at bound 16-17 (heuristic ~9, gap ~7 levels). The
//     optimal-search code stays in the file, disabled (budget 0).
//   * Dead ends, measured and dropped: phase-1 depth 13 (+0), 24 whole-
//     cube orientations (+0 on the worst cubes), phase-1 child ordering
//     by heuristic (-17k, slower per node), depth-2 premoves (+0).
//
// Search plan per cube, in order:
//   1. Two-phase over 3 axes x {cube, inverse} (6 frames), all with the
//      full budget; stop the frame loop once a 16-move solution is in
//      hand (par is 14-16, so 16 is at or under par for most cubes).
//   2. One-move premoves with a cheap two-phase, kept when they beat
//      the best (same classic trick as v2).
//   3. Every accepted solution is replayed on the original cube and
//      kept only when the replay solves it; adjacent same-face turns
//      are merged. Node budgets only — the wall clock is never read —
//      so two executions are byte-identical.
//
// Input:  /input/<id>/cube.txt (54-letter Kociemba facelet string)
// Output: /output/<id>/solution.txt (moves separated by spaces, HTM)
// Env overrides (local grading): MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR
// Debug (stderr): MAKEFUN_DEBUG=1 prints moves + node counts per cube.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const FACES = 'URFDLB';
const MOVE_NAMES = [];
for (let f = 0; f < 6; f++)
  for (let p = 0; p < 3; p++) MOVE_NAMES.push(FACES[f] + ['', '2', "'"][p]);
// move number = face * 3 + power (0 = quarter cw, 1 = half, 2 = quarter ccw)
const OPP = [3, 4, 5, 0, 1, 2]; // opposite face of f
const faceOf = (m) => (m / 3) | 0;

// Six face turns as cubie permutations / orientation deltas (standard
// Kociemba model: corners URF UFL ULB UBR DFR DLF DBL DRB, edges UR UF UL UB
// DR DF DL DB FR FL BL BR). newCubie[to] = oldCubie[M.cp[to]],
// newOri[to] = (oldOri[M.cp[to]] + M.co[to]) mod (3 or 2).
const BASIC = [
  { cp: [3, 0, 1, 2, 4, 5, 6, 7], co: [0, 0, 0, 0, 0, 0, 0, 0],
    ep: [3, 0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }, // U
  { cp: [4, 1, 2, 0, 7, 5, 6, 3], co: [2, 0, 0, 1, 1, 0, 0, 2],
    ep: [8, 1, 2, 3, 11, 5, 6, 7, 4, 9, 10, 0], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }, // R
  { cp: [1, 5, 2, 3, 0, 4, 6, 7], co: [1, 2, 0, 0, 2, 1, 0, 0],
    ep: [0, 9, 2, 3, 4, 8, 6, 7, 1, 5, 10, 11], eo: [0, 1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0] }, // F
  { cp: [0, 1, 2, 3, 5, 6, 7, 4], co: [0, 0, 0, 0, 0, 0, 0, 0],
    ep: [0, 1, 2, 3, 5, 6, 7, 4, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }, // D
  { cp: [0, 2, 6, 3, 4, 1, 5, 7], co: [0, 1, 2, 0, 0, 2, 1, 0],
    ep: [0, 1, 10, 3, 4, 5, 9, 7, 8, 2, 6, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }, // L
  { cp: [0, 1, 3, 7, 4, 5, 2, 6], co: [0, 0, 1, 2, 0, 0, 2, 1],
    ep: [0, 1, 2, 11, 4, 5, 6, 10, 8, 9, 3, 7], eo: [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1] }, // B
];

// A cube is four flat arrays: cp[8], co[8], ep[12], eo[12].
function solvedArrays() {
  return {
    cp: [0, 1, 2, 3, 4, 5, 6, 7], co: [0, 0, 0, 0, 0, 0, 0, 0],
    ep: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  };
}
function cloneArrays(c) {
  return { cp: c.cp.slice(), co: c.co.slice(), ep: c.ep.slice(), eo: c.eo.slice() };
}
// Apply one face turn in place (scratch arrays live on the cube object to
// avoid allocation in hot paths).
function applyFace(c, face) {
  const m = BASIC[face];
  const s = c.scratch;
  for (let i = 0; i < 8; i++) { s.cp[i] = c.cp[m.cp[i]]; s.co[i] = (c.co[m.cp[i]] + m.co[i]) % 3; }
  for (let i = 0; i < 12; i++) { s.ep[i] = c.ep[m.ep[i]]; s.eo[i] = (c.eo[m.ep[i]] + m.eo[i]) % 2; }
  for (let i = 0; i < 8; i++) { c.cp[i] = s.cp[i]; c.co[i] = s.co[i]; }
  for (let i = 0; i < 12; i++) { c.ep[i] = s.ep[i]; c.eo[i] = s.eo[i]; }
}
function applyMove(c, m) {
  const face = faceOf(m);
  const times = (m % 3) + 1;
  for (let k = 0; k < times; k++) applyFace(c, face);
}
function applyMoves(c, moves) {
  for (const m of moves) applyMove(c, m);
}
function isSolved(c) {
  for (let i = 0; i < 8; i++) if (c.cp[i] !== i || c.co[i] !== 0) return false;
  for (let i = 0; i < 12; i++) if (c.ep[i] !== i || c.eo[i] !== 0) return false;
  return true;
}
function makeCube() {
  const c = solvedArrays();
  c.scratch = { cp: new Array(8), co: new Array(8), ep: new Array(12), eo: new Array(12) };
  return c;
}

// ---- Facelet string <-> cubie arrays (Kociemba order U,R,F,D,L,B) ----
const fIdx = (face, n) => 9 * FACES.indexOf(face) + n - 1;
const CORNER_FACELET = [
  [fIdx('U', 9), fIdx('R', 1), fIdx('F', 3)], [fIdx('U', 7), fIdx('F', 1), fIdx('L', 3)],
  [fIdx('U', 1), fIdx('L', 1), fIdx('B', 3)], [fIdx('U', 3), fIdx('B', 1), fIdx('R', 3)],
  [fIdx('D', 3), fIdx('F', 9), fIdx('R', 7)], [fIdx('D', 1), fIdx('L', 9), fIdx('F', 7)],
  [fIdx('D', 7), fIdx('B', 9), fIdx('L', 7)], [fIdx('D', 9), fIdx('R', 9), fIdx('B', 7)],
];
const EDGE_FACELET = [
  [fIdx('U', 6), fIdx('R', 2)], [fIdx('U', 8), fIdx('F', 2)], [fIdx('U', 4), fIdx('L', 2)], [fIdx('U', 2), fIdx('B', 2)],
  [fIdx('D', 6), fIdx('R', 8)], [fIdx('D', 2), fIdx('F', 8)], [fIdx('D', 4), fIdx('L', 8)], [fIdx('D', 8), fIdx('B', 8)],
  [fIdx('F', 6), fIdx('R', 4)], [fIdx('F', 4), fIdx('L', 6)], [fIdx('B', 6), fIdx('L', 4)], [fIdx('B', 4), fIdx('R', 6)],
];
const CORNER_COLOR = ['URF', 'UFL', 'ULB', 'UBR', 'DFR', 'DLF', 'DBL', 'DRB'];
const EDGE_COLOR = ['UR', 'UF', 'UL', 'UB', 'DR', 'DF', 'DL', 'DB', 'FR', 'FL', 'BL', 'BR'];

function cubieFromFacelets(s) {
  if (typeof s !== 'string' || !/^[URFDLB]{54}$/.test(s)) return null;
  const centres = [s[4], s[13], s[22], s[31], s[40], s[49]];
  if (new Set(centres).size !== 6) return null;
  const c = makeCube();
  const cornerColor = CORNER_FACELET.map((fl) => fl.map((p) => centres[(p / 9) | 0]).join(''));
  const edgeColor = EDGE_FACELET.map((fl) => fl.map((p) => centres[(p / 9) | 0]).join(''));
  const seenC = new Set();
  for (let i = 0; i < 8; i++) {
    let ori = 0;
    while (ori < 3 && s[CORNER_FACELET[i][ori]] !== centres[0] && s[CORNER_FACELET[i][ori]] !== centres[3]) ori++;
    if (ori === 3) return null;
    const col1 = s[CORNER_FACELET[i][(ori + 1) % 3]];
    const col2 = s[CORNER_FACELET[i][(ori + 2) % 3]];
    const j = cornerColor.findIndex((cc) => cc[0] === s[CORNER_FACELET[i][ori]] && cc[1] === col1 && cc[2] === col2);
    if (j < 0 || seenC.has(j)) return null;
    seenC.add(j);
    c.cp[i] = j; c.co[i] = ori;
  }
  const seenE = new Set();
  for (let i = 0; i < 12; i++) {
    const a = s[EDGE_FACELET[i][0]]; const b = s[EDGE_FACELET[i][1]];
    let j = edgeColor.findIndex((ec) => ec[0] === a && ec[1] === b);
    let o = 0;
    if (j < 0) { j = edgeColor.findIndex((ec) => ec[0] === b && ec[1] === a); o = 1; }
    if (j < 0 || seenE.has(j)) return null;
    seenE.add(j);
    c.ep[i] = j; c.eo[i] = o;
  }
  if (cubieToFacelets(c, centres) !== s) return null;
  return c;
}

function cubieToFacelets(c, centres) {
  const cen = centres || ['U', 'R', 'F', 'D', 'L', 'B'];
  const cornerColor = CORNER_FACELET.map((fl) => fl.map((p) => cen[(p / 9) | 0]).join(''));
  const edgeColor = EDGE_FACELET.map((fl) => fl.map((p) => cen[(p / 9) | 0]).join(''));
  const out = new Array(54);
  for (let i = 0; i < 6; i++) out[9 * i + 4] = cen[i];
  for (let i = 0; i < 8; i++)
    for (let n = 0; n < 3; n++) out[CORNER_FACELET[i][(n + c.co[i]) % 3]] = cornerColor[c.cp[i]][n];
  for (let i = 0; i < 12; i++)
    for (let n = 0; n < 2; n++) out[EDGE_FACELET[i][(n + c.eo[i]) % 2]] = edgeColor[c.ep[i]][n];
  return out.join('');
}

function invertCube(c) {
  const inv = makeCube();
  for (let i = 0; i < 8; i++) { inv.cp[c.cp[i]] = i; inv.co[c.cp[i]] = (3 - c.co[i]) % 3; }
  for (let i = 0; i < 12; i++) { inv.ep[c.ep[i]] = i; inv.eo[c.ep[i]] = c.eo[i]; }
  return inv;
}
function inverseMove(m) {
  const p = m % 3;
  return p === 1 ? m : m + (p === 0 ? 2 : -2);
}

// ---- Whole-cube rotations (change of UD axis) ----
// A facelet is its corner point plus its face normal; both rotate. A
// rotation maps facelet p onto position q; the rotated cube's facelet
// string is s'[q] = s[p]. faceBack[g] = the original face whose normal
// rotates onto face g's normal, so a move on rotated-frame face g is a
// move on original face faceBack[g].
const FACE_NORMAL = [[0, 1, 0], [1, 0, 0], [0, 0, 1], [0, -1, 0], [-1, 0, 0], [0, 0, -1]];
const FACELET_POS = [];
for (let f = 0; f < 6; f++) {
  for (let r = 0; r < 3; r++) {
    for (let col = 0; col < 3; col++) {
      let x, y, z;
      if (f === 0) { x = col - 1; y = 1; z = r - 1; }
      else if (f === 1) { x = 1; y = 1 - r; z = 1 - col; }
      else if (f === 2) { x = col - 1; y = 1 - r; z = 1; }
      else if (f === 3) { x = col - 1; y = -1; z = 1 - r; }
      else if (f === 4) { x = -1; y = 1 - r; z = col - 1; }
      else { x = 1 - col; y = 1 - r; z = -1; }
      FACELET_POS.push([x, y, z, ...FACE_NORMAL[f]]);
    }
  }
}
function buildRotation(rotFn) {
  const same6 = (a, b) => a.every((v, i) => v === b[i]);
  const rot6 = (v) => {
    const p = rotFn([v[0], v[1], v[2]]);
    const n = rotFn([v[3], v[4], v[5]]);
    return [p[0], p[1], p[2], n[0], n[1], n[2]];
  };
  const perm = new Array(54);
  for (let q = 0; q < 54; q++)
    for (let p = 0; p < 54; p++)
      if (same6(rot6(FACELET_POS[p]), FACELET_POS[q])) { perm[q] = p; break; }
  const faceBack = new Array(6);
  for (let g = 0; g < 6; g++) {
    const target = FACE_NORMAL[g];
    for (let f = 0; f < 6; f++) {
      const rf = rotFn(FACE_NORMAL[f]);
      if (rf[0] === target[0] && rf[1] === target[1] && rf[2] === target[2]) { faceBack[g] = f; break; }
    }
  }
  return { perm, faceBack };
}
// Identity (UD axis), x-rotation (new UD axis = old FB), z-rotation (new UD
// axis = old RL). Each also tried on the inverse cube by solveOne.
const ROTATIONS = [
  buildRotation(([x, y, z]) => [x, y, z]),
  buildRotation(([x, y, z]) => [x, -z, y]),
  buildRotation(([x, y, z]) => [-y, x, z]),
];
function rotateFrameString(s, rot) {
  const out = new Array(54);
  for (let q = 0; q < 54; q++) out[q] = s[rot.perm[q]];
  return out.join('');
}
function mapMovesBack(moves, faceBack) {
  return moves.map((m) => faceBack[faceOf(m)] * 3 + (m % 3));
}

// ---- Coordinates ----
// twist: co[0..6] base 3 (2187). flip: eo[0..10] base 2 (2048).
// slice: binomial index of the 4 slots holding the UD-slice edges FR FL BL
// BR (495; solved = 494). cornerPerm: Lehmer code of cp (40320).
// edgePerm8: Lehmer code of ep[0..7] (40320). slicePerm: Lehmer code of
// ep[8..11]-8 (24).
const FACT = [1, 1, 2, 6, 24, 120, 720, 5040, 40320];
const BINOM = [];
for (let n = 0; n <= 12; n++) { BINOM[n] = []; for (let k = 0; k <= 4; k++) BINOM[n][k] = 0; }
for (let n = 0; n <= 12; n++) {
  BINOM[n][0] = 1;
  for (let k = 1; k <= Math.min(n, 4); k++) BINOM[n][k] = BINOM[n - 1][k - 1] + BINOM[n - 1][k];
}
const binom = (n, k) => (n < 0 || k < 0 || k > n ? 0 : BINOM[n][k]);

function twistOf(co) { let t = 0; for (let i = 6; i >= 0; i--) t = t * 3 + co[i]; return t; }
function coOfTwist(t) {
  const co = new Array(8).fill(0);
  let s = 0;
  for (let i = 0; i < 7; i++) { co[i] = t % 3; s += co[i]; t = (t / 3) | 0; }
  co[7] = (3 - (s % 3)) % 3;
  return co;
}
function flipOf(eo) { let f = 0; for (let i = 10; i >= 0; i--) f = f * 2 + eo[i]; return f; }
function eoOfFlip(f) {
  const eo = new Array(12).fill(0);
  let s = 0;
  for (let i = 0; i < 11; i++) { eo[i] = f % 2; s += eo[i]; f = (f / 2) | 0; }
  eo[11] = s % 2;
  return eo;
}
function sliceOf(ep) {
  let s = 0, j = 0;
  for (let i = 0; i < 12; i++) if (ep[i] >= 8) { s += binom(i, j + 1); j++; }
  return s; // solved (slots 8,9,10,11) -> 494
}
function epOfSlice(s) {
  const pos = new Array(4);
  let rem = s;
  for (let j = 3; j >= 0; j--) {
    let n = j;
    while (binom(n + 1, j + 1) <= rem) n++;
    pos[j] = n;
    rem -= binom(n, j + 1);
  }
  const ep = new Array(12);
  const inSlice = new Set(pos);
  let rank = 0;
  for (let i = 0; i < 12; i++) ep[i] = inSlice.has(i) ? 8 + rank++ : -1;
  let nxt = 0;
  for (let i = 0; i < 12; i++) if (ep[i] === -1) ep[i] = nxt++;
  return ep;
}
function permCode(p) {
  let code = 0;
  const n = p.length;
  for (let i = 0; i < n; i++) {
    let smaller = 0;
    for (let j = i + 1; j < n; j++) if (p[j] < p[i]) smaller++;
    code += smaller * FACT[n - 1 - i];
  }
  return code;
}
function permOfCode(code, n) {
  const avail = [];
  for (let i = 0; i < n; i++) avail.push(i);
  const p = new Array(n);
  let c = code;
  for (let i = 0; i < n; i++) {
    const f = FACT[n - 1 - i];
    const idx = (c / f) | 0;
    c -= idx * f;
    p[i] = avail.splice(idx, 1)[0];
  }
  return p;
}
function coordsOf(c) {
  return {
    tw: twistOf(c.co), fl: flipOf(c.eo), sl: sliceOf(c.ep),
    cp: permCode(c.cp), ep: permCode(c.ep.slice(0, 8)),
    sp: permCode(c.ep.slice(8, 12).map((v) => v - 8)),
  };
}

// ---- Move tables (built once at startup) ----
const TWIST_N = 2187, FLIP_N = 2048, SLICE_N = 495;
const CP_N = 40320, EP8_N = 40320, SP_N = 24;
const P2_MOVES = [0, 1, 2, 9, 10, 11, 4, 13, 7, 16]; // U U2 U' D D2 D' R2 L2 F2 B2
const twistMove = new Uint16Array(TWIST_N * 18);
const flipMove = new Uint16Array(FLIP_N * 18);
const sliceMove = new Uint16Array(SLICE_N * 18);
const cpMove18 = new Uint16Array(CP_N * 18);
const cpMoveP2 = new Uint16Array(CP_N * 10);
const epMoveP2 = new Uint16Array(EP8_N * 10);
const spMoveP2 = new Uint8Array(SP_N * 10);
// NOTE: there are deliberately NO 18-move tables for the edge-permutation
// split coordinates (UD-edge perm / slice-edge perm): those coordinates are
// only closed under the 10 H-moves, not under all 18 moves, so an 18-move
// table built from them would be wrong. The optimal search tracks the full
// 12-edge permutation as an array instead (see searchOptimal).

function buildMoveTables() {
  // One reusable cube; the base state is re-set in place before each move
  // so no allocation happens inside the loops.
  const c = makeCube();
  const setBase = (cp, co, ep, eo) => {
    for (let j = 0; j < 8; j++) { c.cp[j] = cp[j]; c.co[j] = co[j]; }
    for (let j = 0; j < 12; j++) { c.ep[j] = ep[j]; c.eo[j] = eo[j]; }
  };
  const ID8 = [0, 1, 2, 3, 4, 5, 6, 7];
  const ID12 = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
  const ZERO8 = [0, 0, 0, 0, 0, 0, 0, 0];
  const ZERO12 = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
  for (let t = 0; t < TWIST_N; t++) {
    const co = coOfTwist(t);
    for (let m = 0; m < 18; m++) {
      setBase(ID8, co, ID12, ZERO12);
      applyMove(c, m);
      twistMove[t * 18 + m] = twistOf(c.co);
    }
  }
  for (let f = 0; f < FLIP_N; f++) {
    const eo = eoOfFlip(f);
    for (let m = 0; m < 18; m++) {
      setBase(ID8, ZERO8, ID12, eo);
      applyMove(c, m);
      flipMove[f * 18 + m] = flipOf(c.eo);
    }
  }
  for (let s = 0; s < SLICE_N; s++) {
    const ep = epOfSlice(s);
    for (let m = 0; m < 18; m++) {
      setBase(ID8, ZERO8, ep, ZERO12);
      applyMove(c, m);
      sliceMove[s * 18 + m] = sliceOf(c.ep);
    }
  }
  for (let i = 0; i < CP_N; i++) {
    const cp = permOfCode(i, 8);
    for (let k = 0; k < 18; k++) {
      setBase(cp, ZERO8, ID12, ZERO12);
      applyMove(c, k);
      cpMove18[i * 18 + k] = permCode(c.cp);
    }
    for (let k = 0; k < 10; k++) {
      setBase(cp, ZERO8, ID12, ZERO12);
      applyMove(c, P2_MOVES[k]);
      cpMoveP2[i * 10 + k] = permCode(c.cp);
    }
  }
  for (let i = 0; i < EP8_N; i++) {
    const ep = permOfCode(i, 8).concat([8, 9, 10, 11]);
    for (let k = 0; k < 10; k++) {
      setBase(ID8, ZERO8, ep, ZERO12);
      applyMove(c, P2_MOVES[k]);
      epMoveP2[i * 10 + k] = permCode(c.ep.slice(0, 8));
    }
  }
  // Slice-perm move tables (10 H-moves only: inside H the slice edges stay
  // in the slice slots, so the split coordinate is well defined).
  for (let i = 0; i < SP_N; i++) {
    const ep = [0, 1, 2, 3, 4, 5, 6, 7].concat(permOfCode(i, 4).map((v) => v + 8));
    for (let k = 0; k < 10; k++) {
      setBase(ID8, ZERO8, ep, ZERO12);
      applyMove(c, P2_MOVES[k]);
      spMoveP2[i * 10 + k] = permCode(c.ep.slice(8, 12).map((v) => v - 8));
    }
  }
}

// ---- Pruning tables (BFS from solved, built once at startup) ----
// dist values are exact distances in the projected coordinate space, so
// every table is an admissible lower bound for the full cube. The solved
// coordinate is 0 for every table except slice, whose solved value is 494.
const SLICE_SOLVED = 494;

function bfsPrune(size, start, nMoves, nextFn) {
  const dist = new Uint8Array(size).fill(255);
  const queue = new Int32Array(size);
  dist[start] = 0;
  queue[0] = start;
  let head = 0, tail = 1;
  while (head < tail) {
    const s = queue[head++];
    const d = dist[s] + 1;
    for (let m = 0; m < nMoves; m++) {
      const ns = nextFn(s, m);
      if (dist[ns] === 255) { dist[ns] = d; queue[tail++] = ns; }
    }
  }
  return dist;
}

let sliceTwistPrune, sliceFlipPrune, twistFlipPrune;
let cpPrune18;
let cpPruneP2, epPruneP2, spPruneP2, cpSlicePruneP2, epSlicePruneP2;

function buildPruneTables() {
  // Combined phase-1 tables. The next-state functions are written inline
  // (no closure call per expansion) for the three big tables.
  sliceTwistPrune = bfsPrune(SLICE_N * TWIST_N, SLICE_SOLVED * TWIST_N, 18, (s, m) => {
    const sl = (s / TWIST_N) | 0, tw = s % TWIST_N;
    return sliceMove[sl * 18 + m] * TWIST_N + twistMove[tw * 18 + m];
  });
  sliceFlipPrune = bfsPrune(SLICE_N * FLIP_N, SLICE_SOLVED * FLIP_N, 18, (s, m) => {
    const sl = (s / FLIP_N) | 0, fl = s % FLIP_N;
    return sliceMove[sl * 18 + m] * FLIP_N + flipMove[fl * 18 + m];
  });
  twistFlipPrune = bfsPrune(TWIST_N * FLIP_N, 0, 18, (s, m) => {
    const tw = (s / FLIP_N) | 0, fl = s % FLIP_N;
    return twistMove[tw * 18 + m] * FLIP_N + flipMove[fl * 18 + m];
  });
  cpPrune18 = bfsPrune(CP_N, 0, 18, (s, m) => cpMove18[s * 18 + m]);
  // Phase-2 tables (10 H-moves only).
  cpPruneP2 = bfsPrune(CP_N, 0, 10, (s, m) => cpMoveP2[s * 10 + m]);
  epPruneP2 = bfsPrune(EP8_N, 0, 10, (s, m) => epMoveP2[s * 10 + m]);
  spPruneP2 = bfsPrune(SP_N, 0, 10, (s, m) => spMoveP2[s * 10 + m]);
  cpSlicePruneP2 = bfsPrune(CP_N * SP_N, 0, 10, (s, m) => {
    const cp = (s / SP_N) | 0, sp = s % SP_N;
    return cpMoveP2[cp * 10 + m] * SP_N + spMoveP2[sp * 10 + m];
  });
  epSlicePruneP2 = bfsPrune(EP8_N * SP_N, 0, 10, (s, m) => {
    const ep = (s / SP_N) | 0, sp = s % SP_N;
    return epMoveP2[ep * 10 + m] * SP_N + spMoveP2[sp * 10 + m];
  });
}

// Phase-1 heuristic: distance to the subgroup H.
function p1Heuristic(tw, fl, sl) {
  let h = sliceTwistPrune[sl * TWIST_N + tw];
  const b = sliceFlipPrune[sl * FLIP_N + fl];
  if (b > h) h = b;
  const c = twistFlipPrune[tw * FLIP_N + fl];
  if (c > h) h = c;
  return h;
}
// Phase-2 heuristic: distance to solved inside H.
function p2Heuristic(cp, ep, sp) {
  let h = cpSlicePruneP2[cp * SP_N + sp];
  const b = epSlicePruneP2[ep * SP_N + sp];
  if (b > h) h = b;
  return h;
}
// Full-cube heuristic for the optimal search: max over the admissible
// projections that are closed under all 18 moves (orientation pairs and
// corner permutation). The edge permutation is tracked as an array in the
// search state and checked directly for the solved test.
function fullHeuristic(tw, fl, sl, cp) {
  let h = sliceTwistPrune[sl * TWIST_N + tw];
  let b = sliceFlipPrune[sl * FLIP_N + fl]; if (b > h) h = b;
  b = twistFlipPrune[tw * FLIP_N + fl]; if (b > h) h = b;
  b = cpPrune18[cp]; if (b > h) h = b;
  return h;
}
// Cheap ordering heuristic (orientation pairs only) for sorting children.
function ordHeuristic(tw, fl, sl) {
  let h = sliceTwistPrune[sl * TWIST_N + tw];
  const b = sliceFlipPrune[sl * FLIP_N + fl];
  if (b > h) h = b;
  const c = twistFlipPrune[tw * FLIP_N + fl];
  if (c > h) h = c;
  return h;
}

// ---- Search budgets (node counts only — never the wall clock) ----
// Tuned on the practice set (1 CPU): v2 spent ~20M nodes/cube for
// 697,902 in ~16 s; v3 spends ~30M nodes/cube for 716,323 in ~25 s.
// The hard wall is 60 s for the whole set; the node caps below bound
// the worst case to ~40 s even if every search burns its full budget,
// and the measured runs sit at ~25 s, so the margin is comfortable.
// p2 budgets were trimmed from the first v3 draft (6M/2.5M) after
// measuring that no variant ever spends more than ~2M phase-2 nodes:
// the trim costs no score and buys wall margin on a harder final set.
const CFG = {
  // Phase 1: every frame gets the full budget (v2 starved frames 2-6
  // at 800k and lost the winning endpoint on at least one cube).
  p1BudgetFirst: 3000000,
  p1BudgetLater: 3000000,
  p1Depths: [11, 12],
  p1EndpointCap: 6000,
  // Phase 2: quick pass is cheap (~0.2-0.7M nodes); the deep pass
  // re-tries endpoints with improving-only caps and stays well inside
  // these budgets in practice.
  p2BudgetFirst: 5000000,
  p2BudgetLater: 2000000,
  p2DeepEndpoints: 300,
  p2QuickEndpoints: 2000,
  p2RefineEndpoints: 12, // unused since v3 (the deep pass replaced refine)
  // Full-cube optimal search: measured useless (50M nodes prove nothing
  // at bound 16-17). Kept as an env knob (MAKEFUN_OPT_BUDGET) only.
  optBudgetPerCube: 0,
};
if (process.env.MAKEFUN_OPT_BUDGET) CFG.optBudgetPerCube = parseInt(process.env.MAKEFUN_OPT_BUDGET, 10);
if (process.env.MAKEFUN_P1_BUDGET) CFG.p1BudgetFirst = parseInt(process.env.MAKEFUN_P1_BUDGET, 10);
if (process.env.MAKEFUN_P1_DEPTHS) CFG.p1Depths = process.env.MAKEFUN_P1_DEPTHS.split(',').map((x) => parseInt(x, 10));
if (process.env.MAKEFUN_P1_CAP) CFG.p1EndpointCap = parseInt(process.env.MAKEFUN_P1_CAP, 10);
if (process.env.MAKEFUN_P2_QUICK) CFG.p2QuickEndpoints = parseInt(process.env.MAKEFUN_P2_QUICK, 10);
if (process.env.MAKEFUN_P2_REFINE) CFG.p2RefineEndpoints = parseInt(process.env.MAKEFUN_P2_REFINE, 10);
if (process.env.MAKEFUN_P2_DEEP) CFG.p2DeepEndpoints = parseInt(process.env.MAKEFUN_P2_DEEP, 10);
if (process.env.MAKEFUN_P2_BUDGET) { CFG.p2BudgetFirst = parseInt(process.env.MAKEFUN_P2_BUDGET, 10); CFG.p2BudgetLater = parseInt(process.env.MAKEFUN_P2_BUDGET, 10); }

// ---- Phase 1: IDA* over (twist, flip, slice) into subgroup H ----
function searchPhase1(tw0, fl0, sl0, budget, maxDepth, cap) {
  const endpoints = [];
  const path = new Array(maxDepth);
  let nodes = 0;
  const limit = budget;
  function dfs(tw, fl, sl, depth, prevFace) {
    if (nodes >= limit || endpoints.length >= cap) return;
    nodes++;
    const h = p1Heuristic(tw, fl, sl);
    if (h === 0) { endpoints.push(path.slice(0, depth)); return; }
    if (depth + h > maxDepth || depth >= maxDepth) return;
    for (let m = 0; m < 18; m++) {
      const f = faceOf(m);
      if (f === prevFace) continue;
      if (prevFace >= 0 && f === OPP[prevFace] && f < prevFace) continue;
      path[depth] = m;
      dfs(twistMove[tw * 18 + m], flipMove[fl * 18 + m], sliceMove[sl * 18 + m], depth + 1, f);
      if (nodes >= limit || endpoints.length >= cap) return;
    }
  }
  dfs(tw0, fl0, sl0, 0, -1);
  return { endpoints, nodes };
}

// ---- Phase 2: IDA* over (cornerPerm, edgePerm8, slicePerm), 10 H-moves ----
function searchPhase2(cp0, ep0, sp0, maxDepth, budget) {
  const path = new Array(20);
  let nodes = 0;
  let found = null;
  function dfs(cp, ep, sp, depth, prevFace, limit) {
    if (found !== null || nodes >= budget) return;
    nodes++;
    const h = p2Heuristic(cp, ep, sp);
    if (h === 0) { found = path.slice(0, depth); return; }
    if (depth + h > limit || depth >= limit) return;
    for (let k = 0; k < 10; k++) {
      const m = P2_MOVES[k];
      const f = faceOf(m);
      if (f === prevFace) continue;
      if (prevFace >= 0 && f === OPP[prevFace] && f < prevFace) continue;
      path[depth] = m;
      dfs(cpMoveP2[cp * 10 + k], epMoveP2[ep * 10 + k], spMoveP2[sp * 10 + k], depth + 1, f, limit);
      if (found !== null || nodes >= budget) return;
    }
  }
  const h0 = p2Heuristic(cp0, ep0, sp0);
  for (let limit = h0; limit <= maxDepth; limit++) {
    found = null;
    dfs(cp0, ep0, sp0, 0, -1, limit);
    if (found !== null) break;
    if (nodes >= budget) break;
  }
  return { sol: found, nodes };
}

// Solve one oriented cube with two-phase. Returns {total, moves, nodes}
// or null. Strategy: gather phase-1 endpoints (shallow depths first),
// rank them by phase-1 depth + phase-2 lower bound, run a cheap bounded
// phase-2 over the best few hundred, then a full phase-2 on the best few.
// ---- Two-phase solve of one framed cube ----
// Phase 1 collects every path into the subgroup H (depths 11-12);
// phase 2 completes each endpoint optimally inside H. The result is
// the shortest total found, or null when phase 1 finds no endpoint.
//
// Two passes over the ranked endpoints:
//   quick: the cheapest completions first (cap lb2+2). This establishes
//     a good incumbent fast and usually ends the search for easy frames.
//   deep: re-try the best endpoints with an improving-only cap
//     (best-1-p1len). The phase-2 bound underestimates the true distance
//     by ~5 moves, so the quick cap misses most improving completions;
//     the deep cap is exactly the largest phase-2 length that can still
//     beat the incumbent, so nothing it finds is wasted and nothing it
//     skips could have helped. Endpoints are ranked by lb (a true lower
//     bound on the total), so once lb >= best.total no later endpoint
//     can improve and both passes may stop.
function solveTwoPhase(cube, p1Budget, p2Budget, opts) {
  const o = opts || {
    depths: CFG.p1Depths, cap: CFG.p1EndpointCap,
    quick: CFG.p2QuickEndpoints, refine: CFG.p2RefineEndpoints,
  };
  const start = coordsOf(cube);
  const found = [];
  let p1Nodes = 0;
  for (const maxD of o.depths) {
    const got = searchPhase1(start.tw, start.fl, start.sl, p1Budget - p1Nodes, maxD, o.cap);
    p1Nodes += got.nodes;
    found.push(...got.endpoints);
    if (found.length >= o.cap || p1Nodes >= p1Budget) break;
  }
  if (found.length === 0) return null;

  // One entry per distinct H-state: replay each endpoint, keep the
  // cheapest phase-1 path to each (cp, ep, sp) triple, and rank by the
  // lower bound on the full total (phase-1 length + phase-2 bound).
  const ranked = [];
  const seenStates = new Set();
  const work = makeCube();
  for (const ep of found) {
    work.cp = cube.cp.slice(); work.co = cube.co.slice();
    work.ep = cube.ep.slice(); work.eo = cube.eo.slice();
    applyMoves(work, ep);
    const co = coordsOf(work);
    const key = co.cp + ',' + co.ep + ',' + co.sp;
    if (seenStates.has(key)) continue;
    seenStates.add(key);
    const lb2 = p2Heuristic(co.cp, co.ep, co.sp);
    ranked.push({ ep, co, lb: ep.length + lb2, lb2 });
  }
  ranked.sort((a, b) => a.lb - b.lb || a.ep.length - b.ep.length);

  let best = null;
  let p2Nodes = 0;
  const take = (moves, total) => {
    if (best === null || total < best.total) best = { total, moves };
  };
  // Quick pass: cheap completions, best-first, until the incumbent is
  // good (18) or the ranked list can no longer beat it.
  const quickCount = Math.min(ranked.length, o.quick);
  for (let i = 0; i < quickCount; i++) {
    const r = ranked[i];
    if (best !== null && r.lb >= best.total) break;
    const res = searchPhase2(r.co.cp, r.co.ep, r.co.sp, r.lb2 + 2, p2Budget - p2Nodes);
    p2Nodes += res.nodes;
    if (res.sol !== null) take(r.ep.concat(res.sol), r.ep.length + res.sol.length);
    if (best !== null && best.total <= 18) break;
    if (p2Nodes >= p2Budget) break;
  }
  // Deep pass: improving-only caps over the best endpoints. No early
  // stop at 18 here — an 18 can still hide a 17, and the caps make
  // each attempt cheap (a few thousand nodes when the cap is tight).
  let deepTried = 0;
  const deepNodesBefore = p2Nodes;
  const deepCount = Math.min(ranked.length, CFG.p2DeepEndpoints);
  for (let i = 0; i < deepCount; i++) {
    const r = ranked[i];
    if (best !== null && r.lb >= best.total) break;
    const cap = best === null ? 20 - r.ep.length : best.total - r.ep.length - 1;
    if (cap < r.lb2) continue;
    deepTried++;
    const res = searchPhase2(r.co.cp, r.co.ep, r.co.sp, cap, p2Budget - p2Nodes);
    p2Nodes += res.nodes;
    if (res.sol !== null) take(r.ep.concat(res.sol), r.ep.length + res.sol.length);
    if (p2Nodes >= p2Budget) break;
  }
  if (process.env.MAKEFUN_DEBUG) {
    console.error('  deep: tried=' + deepTried + ' nodes=' + (p2Nodes - deepNodesBefore) + ' best=' + (best ? best.total : '-'));
  }
  if (best === null) return null;
  best.nodes = p1Nodes + p2Nodes;
  return best;
}

// ---- Optimal refinement: full-cube IDA* below the current best ----
// The edge permutation is tracked as a 12-byte array maintained in place
// along the DFS path (apply on descent, undo on ascent). A quarter turn
// permutes exactly 4 edges in a cycle; the cycle per face is derived from
// BASIC here, so a move touches 4 slots, not 12.
// EDGE_CYCLE[f] = [a,b,c,d] with newEp[a]=oldEp[d], newEp[b]=oldEp[a],
// newEp[c]=oldEp[b], newEp[d]=oldEp[c] for one quarter turn of face f.
const EDGE_CYCLE = [];
for (let f = 0; f < 6; f++) {
  const ep = BASIC[f].ep;
  const recv = (x) => { for (let to = 0; to < 12; to++) if (ep[to] === x) return to; return -1; };
  let a = -1;
  for (let to = 0; to < 12; to++) if (ep[to] !== to) { a = to; break; }
  const b = recv(a), c = recv(b), d = recv(c);
  EDGE_CYCLE.push([a, b, c, d]);
}
function applyEdgeMove(ep, m) {
  const cyc = EDGE_CYCLE[faceOf(m)];
  const a = cyc[0], b = cyc[1], c = cyc[2], d = cyc[3];
  const p = m % 3;
  if (p === 0) { // quarter turn clockwise
    const t = ep[d]; ep[d] = ep[c]; ep[c] = ep[b]; ep[b] = ep[a]; ep[a] = t;
  } else if (p === 1) { // half turn: swap a<->c, b<->d
    let t = ep[a]; ep[a] = ep[c]; ep[c] = t;
    t = ep[b]; ep[b] = ep[d]; ep[d] = t;
  } else { // quarter turn counter-clockwise
    const t = ep[a]; ep[a] = ep[b]; ep[b] = ep[c]; ep[c] = ep[d]; ep[d] = t;
  }
}
function edgesSolved(ep) {
  for (let i = 0; i < 12; i++) if (ep[i] !== i) return false;
  return true;
}

// Searches for a solution of length <= bound. Returns {sol, nodes,
// exhausted}: exhausted=true means the whole tree was searched, so no
// solution of length <= bound exists and the current best is optimal.
function searchOptimal(cube, bound, budget) {
  const start = coordsOf(cube);
  const path = new Array(bound);
  const ep = cube.ep.slice(); // maintained in place along the DFS path
  let nodes = 0;
  let found = null;
  // Child-ordering scratch, one row PER DEPTH LEVEL: the arrays must not
  // be shared across recursion levels, or a deeper call overwrites the
  // parent's not-yet-visited children.
  const MAXD = 24;
  const childM = [], childH = [], childTw = [], childFl = [], childSl = [], childCp = [];
  for (let d = 0; d < MAXD; d++) {
    childM.push(new Array(18)); childH.push(new Array(18));
    childTw.push(new Array(18)); childFl.push(new Array(18));
    childSl.push(new Array(18)); childCp.push(new Array(18));
  }
  function dfs(tw, fl, sl, cp, depth, prevFace) {
    if (found !== null || nodes >= budget) return;
    nodes++;
    const h = fullHeuristic(tw, fl, sl, cp);
    if (h === 0) {
      if (edgesSolved(ep)) { found = path.slice(0, depth); return; }
      // Orientations + corners + slice solved but edges permuted: this
      // state is not solved; keep searching below it.
    }
    if (depth + h > bound || depth >= bound) return;
    const cM = childM[depth], cH = childH[depth];
    const cTw = childTw[depth], cFl = childFl[depth], cSl = childSl[depth], cCp = childCp[depth];
    let n = 0;
    for (let m = 0; m < 18; m++) {
      const f = faceOf(m);
      if (f === prevFace) continue;
      if (prevFace >= 0 && f === OPP[prevFace] && f < prevFace) continue;
      const ctw = twistMove[tw * 18 + m];
      const cfl = flipMove[fl * 18 + m];
      const csl = sliceMove[sl * 18 + m];
      cM[n] = m;
      cTw[n] = ctw; cFl[n] = cfl; cSl[n] = csl;
      cCp[n] = cpMove18[cp * 18 + m];
      cH[n] = ordHeuristic(ctw, cfl, csl);
      n++;
    }
    // Insertion sort by cH ascending (n <= 18).
    for (let i = 1; i < n; i++) {
      const hm = cH[i], mm = cM[i];
      const twm = cTw[i], flm = cFl[i], slm = cSl[i], cpm = cCp[i];
      let j = i - 1;
      while (j >= 0 && cH[j] > hm) {
        cH[j + 1] = cH[j]; cM[j + 1] = cM[j];
        cTw[j + 1] = cTw[j]; cFl[j + 1] = cFl[j];
        cSl[j + 1] = cSl[j]; cCp[j + 1] = cCp[j];
        j--;
      }
      cH[j + 1] = hm; cM[j + 1] = mm;
      cTw[j + 1] = twm; cFl[j + 1] = flm; cSl[j + 1] = slm; cCp[j + 1] = cpm;
    }
    for (let i = 0; i < n; i++) {
      const m = cM[i];
      path[depth] = m;
      applyEdgeMove(ep, m);
      dfs(cTw[i], cFl[i], cSl[i], cCp[i], depth + 1, faceOf(m));
      applyEdgeMove(ep, inverseMove(m));
      if (found !== null || nodes >= budget) return;
    }
  }
  dfs(start.tw, start.fl, start.sl, start.cp, 0, -1);
  return { sol: found, nodes, exhausted: found === null && nodes < budget };
}

// Merge adjacent turns of the same face (powers add mod 4; 0 removes both).
function shortenMoves(moves) {
  const stack = [];
  for (const m of moves) {
    const top = stack.length ? stack[stack.length - 1] : -1;
    if (top >= 0 && faceOf(top) === faceOf(m)) {
      const sum = ((top % 3) + 1 + ((m % 3) + 1)) % 4;
      stack.pop();
      if (sum !== 0) stack.push(faceOf(m) * 3 + (sum - 1));
    } else {
      stack.push(m);
    }
  }
  return stack;
}

// ---- Solve one cube: frames, premoves, (disabled) optimal polish ----
// Frames: the two-phase result depends on which axis is UD, so the cube
// is solved in all 3 axis frames, each also inverted (solving the inverse
// cube and inverting the answer back). Every frame gets the full budget;
// the loop stops early only at 16 moves, because par is 14-16 and a
// 17 can still hide a 16 in a frame not yet tried (measured: the 16 for
// one practice cube only appears in the second frame).
// Premoves: one extra move in front can make the cube much easier for
// two-phase. Every 1-move prefix is tried with a cheap two-phase and
// kept when prefix + solution beats the incumbent. Depth-2 prefixes
// were measured at +0 score for +7 s wall and are not used.
function solveOne(cube, debug) {
  const origString = cubieToFacelets(cube);
  let best = null;
  const stats = { p1p2Nodes: 0, optNodes: 0, optRounds: 0, provenOptimal: false };

  // Accept a candidate only after replaying it on the ORIGINAL cube.
  // `moves` are in the original frame already when this is called.
  const accept = (moves) => {
    const check = cloneArrays(cube);
    check.scratch = makeCube().scratch;
    applyMoves(check, moves);
    if (!isSolved(check)) return false;
    if (best === null || moves.length < best.total) best = { total: moves.length, moves };
    return true;
  };

  for (let v = 0; v < 6; v++) {
    if (best !== null && best.total <= 16) break;
    const rot = ROTATIONS[(v / 2) | 0];
    const inverted = v % 2 === 1;
    const frameString = rotateFrameString(origString, rot);
    let framed = cubieFromFacelets(frameString);
    if (framed === null) continue;
    if (inverted) framed = invertCube(framed);
    const p1b = v === 0 ? CFG.p1BudgetFirst : CFG.p1BudgetLater;
    const p2b = v === 0 ? CFG.p2BudgetFirst : CFG.p2BudgetLater;
    const got = solveTwoPhase(framed, p1b, p2b);
    if (got === null) continue;
    stats.p1p2Nodes += got.nodes;
    let moves = got.moves;
    if (inverted) moves = moves.slice().reverse().map(inverseMove);
    accept(shortenMoves(mapMovesBack(moves, rot.faceBack)));
  }
  if (best === null) return { best: null, stats };

  {
    const cheap = { depths: [11], cap: 800, quick: 200, refine: 5 };
    for (let pm = 0; pm < 18; pm++) {
      if (best.total <= 16) break;
      const moved = cloneArrays(cube);
      moved.scratch = makeCube().scratch;
      applyMove(moved, pm);
      const got = solveTwoPhase(moved, 300000, 300000, cheap);
      if (got === null) continue;
      stats.p1p2Nodes += got.nodes;
      if (1 + got.total >= best.total) continue;
      accept(shortenMoves([pm].concat(got.moves)));
    }
  }

  // Optimal refinement on the original cube while it can still improve.
  // Disabled in v3 (optBudgetPerCube = 0): the full-cube IDA* burns ~8 s
  // per cube and proves nothing at bound 17-19 with this heuristic.
  if (best.total >= 17) {
    let budget = CFG.optBudgetPerCube;
    while (best.total >= 17 && budget > 0) {
      const res = searchOptimal(cube, best.total - 1, budget);
      stats.optNodes += res.nodes;
      stats.optRounds++;
      budget -= res.nodes;
      if (res.sol !== null) {
        const moves = shortenMoves(res.sol);
        const prevTotal = best.total;
        if (!accept(moves) || moves.length >= prevTotal) break; // unexpected; stop
        // Loop again: try to shave one more move off the new best.
      } else if (res.exhausted) {
        stats.provenOptimal = true;
        break;
      } else {
        break; // node budget spent without a find
      }
    }
  }
  if (debug) {
    console.error(`  two-phase/opt nodes=${stats.p1p2Nodes}/${stats.optNodes} rounds=${stats.optRounds} proven=${stats.provenOptimal}`);
  }
  return { best, stats };
}

// ---- Main: read every instance, solve it, write its answer ----
function main() {
  const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const debug = !!process.env.MAKEFUN_DEBUG;
  buildMoveTables();
  buildPruneTables();
  if (debug) console.error('tables built');
  for (const id of readdirSync(I).sort()) {
    const text = readFileSync(join(I, id, 'cube.txt'), 'utf8').trim();
    const cube = cubieFromFacelets(text);
    let out = '\n';
    if (cube !== null) {
      const { best } = solveOne(cube, debug);
      if (best !== null) {
        out = best.moves.map((m) => MOVE_NAMES[m]).join(' ') + '\n';
        if (debug) console.error(id + ' moves=' + best.total + ' ' + out.trim());
      } else if (debug) {
        console.error(id + ' NO SOLUTION FOUND');
      }
    } else if (debug) {
      console.error(id + ' BAD CUBE');
    }
    mkdirSync(join(O, id), { recursive: true });
    writeFileSync(join(O, id, 'solution.txt'), out);
  }
}

main();
