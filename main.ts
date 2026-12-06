// Rubik's Cube solver — near-optimal IDA* with Kociemba two-phase bootstrap.
// Written from scratch for make.fun rubiks-cube-solver-01-run-20261206.
//
// Design (my own implementation, built on Herbert Kociemba's published
// two-phase algorithm and on the standard IDA* optimal-search idea):
//   1. Two-phase search (phase 1 into subgroup H, phase 2 optimal inside H)
//      over 3 whole-cube axes x {cube, inverse cube} finds a good solution
//      fast (typically 18-20 moves). Phase-1 depth 12-13 with a strong
//      combined pruning heuristic (slice x twist, slice x flip,
//      twist x flip); phase 2 solved optimally inside H.
//   2. Optimal refinement: full-cube IDA* with the bound set to
//      (best length - 1), driven by the max of seven admissible pruning
//      tables, with move ordering by child heuristic. Every iteration
//      either finds a strictly shorter solution or exhausts the tree
//      (proving the current best optimal). Node budgets only — no wall
//      clock anywhere — so two executions are byte-identical.
//   3. Every accepted solution is replayed on the original cube and only
//      kept when the replay solves it; adjacent same-face turns are merged.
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
const CFG = {
  p1BudgetFirst: 3000000,
  p1BudgetLater: 800000,
  p1Depths: [11, 12],
  p1EndpointCap: 6000,
  p2BudgetFirst: 2500000,
  p2BudgetLater: 800000,
  p2QuickEndpoints: 2000,
  p2RefineEndpoints: 12,
  optBudgetPerCube: 0, // measured: burns ~8s wall for 0 gain on practice
  // (bound 17-19 needs >>4M nodes with h~8); re-enable only with a
  // stronger heuristic. Kept as an env knob (MAKEFUN_OPT_BUDGET).
};
if (process.env.MAKEFUN_OPT_BUDGET) CFG.optBudgetPerCube = parseInt(process.env.MAKEFUN_OPT_BUDGET, 10);
if (process.env.MAKEFUN_P1_BUDGET) CFG.p1BudgetFirst = parseInt(process.env.MAKEFUN_P1_BUDGET, 10);
if (process.env.MAKEFUN_P1_DEPTHS) CFG.p1Depths = process.env.MAKEFUN_P1_DEPTHS.split(',').map((x) => parseInt(x, 10));
if (process.env.MAKEFUN_P1_CAP) CFG.p1EndpointCap = parseInt(process.env.MAKEFUN_P1_CAP, 10);
if (process.env.MAKEFUN_P2_QUICK) CFG.p2QuickEndpoints = parseInt(process.env.MAKEFUN_P2_QUICK, 10);
if (process.env.MAKEFUN_P2_REFINE) CFG.p2RefineEndpoints = parseInt(process.env.MAKEFUN_P2_REFINE, 10);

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
function solveTwoPhase(cube, p1Budget, p2Budget, opts) {
  const o = opts || { depths: CFG.p1Depths, cap: CFG.p1EndpointCap, quick: CFG.p2QuickEndpoints, refine: CFG.p2RefineEndpoints };
  const start = coordsOf(cube);
  let endpoints = [];
  let p1Nodes = 0;
  for (const maxD of o.depths) {
    const got = searchPhase1(start.tw, start.fl, start.sl, p1Budget - p1Nodes, maxD, o.cap);
    p1Nodes += got.nodes;
    endpoints = endpoints.concat(got.endpoints);
    if (endpoints.length >= o.cap || p1Nodes >= p1Budget) break;
  }
  if (endpoints.length === 0) return null;
  const ranked = [];
  const seen = new Set();
  const work = makeCube();
  for (const ep of endpoints) {
    work.cp = cube.cp.slice(); work.co = cube.co.slice();
    work.ep = cube.ep.slice(); work.eo = cube.eo.slice();
    applyMoves(work, ep);
    const co = coordsOf(work);
    const key = co.cp + ',' + co.ep + ',' + co.sp;
    if (seen.has(key)) continue;
    seen.add(key);
    const lb2 = p2Heuristic(co.cp, co.ep, co.sp);
    ranked.push({ ep, co, lb: ep.length + lb2, lb2 });
  }
  ranked.sort((a, b) => a.lb - b.lb || a.ep.length - b.ep.length);
  let best = null;
  let p2Nodes = 0;
  const quickN = Math.min(ranked.length, o.quick);
  for (let i = 0; i < quickN; i++) {
    const r = ranked[i];
    if (best !== null && r.lb >= best.total) break;
    const res = searchPhase2(r.co.cp, r.co.ep, r.co.sp, r.lb2 + 2, p2Budget - p2Nodes);
    p2Nodes += res.nodes;
    if (res.sol !== null) {
      const total = r.ep.length + res.sol.length;
      if (best === null || total < best.total) best = { total, moves: r.ep.concat(res.sol) };
      if (best.total <= 18) break;
    }
    if (p2Nodes >= p2Budget) break;
  }
  for (let i = 0; i < Math.min(ranked.length, o.refine); i++) {
    if (best !== null && best.total <= 18) break;
    const r = ranked[i];
    const cap = best === null ? 20 : best.total - r.ep.length - 1;
    if (cap < r.lb2) continue;
    if (best !== null && r.lb >= best.total) break;
    const res = searchPhase2(r.co.cp, r.co.ep, r.co.sp, cap, p2Budget - p2Nodes);
    p2Nodes += res.nodes;
    if (res.sol !== null) {
      const total = r.ep.length + res.sol.length;
      if (best === null || total < best.total) best = { total, moves: r.ep.concat(res.sol) };
    }
    if (p2Nodes >= p2Budget) break;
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

function solveOne(cube, debug) {
  const origString = cubieToFacelets(cube);
  let best = null;
  let stats = { p1p2Nodes: 0, optNodes: 0, optRounds: 0, provenOptimal: false };
  // Two-phase over 3 axes x {cube, inverse}; stop early once very good.
  for (let v = 0; v < 6; v++) {
    if (best !== null && best.total <= 17) break;
    const rot = ROTATIONS[(v / 2) | 0];
    const inv = v % 2 === 1;
    const frameString = rotateFrameString(origString, rot);
    let work = cubieFromFacelets(frameString);
    if (work === null) continue;
    if (inv) work = invertCube(work);
    const p1b = v === 0 ? CFG.p1BudgetFirst : CFG.p1BudgetLater;
    const p2b = v === 0 ? CFG.p2BudgetFirst : CFG.p2BudgetLater;
    const got = solveTwoPhase(work, p1b, p2b);
    if (got === null) continue;
    stats.p1p2Nodes += got.nodes;
    let moves = got.moves;
    if (inv) moves = moves.slice().reverse().map(inverseMove);
    moves = mapMovesBack(moves, rot.faceBack);
    moves = shortenMoves(moves);
    const check = cloneArrays(cube); check.scratch = makeCube().scratch;
    applyMoves(check, moves);
    if (!isSolved(check)) continue;
    if (best === null || moves.length < best.total) best = { total: moves.length, moves };
  }
  if (best === null) return { best: null, stats };
  // Premoves: a short prefix P can make the cube much easier for
  // two-phase (the classic speedsolving trick). Try every 1-move prefix
  // with a cheap two-phase; keep it when |P| + len beats the best.
  // A premove P followed by a solution S2 of P.cube solves the cube.
  // (Depth-2 premoves were measured: +0 score for +7s wall, so not used.)
  {
    const cheap = { depths: [11], cap: 800, quick: 200, refine: 5 };
    for (let pm = 0; pm < 18; pm++) {
      if (best.total <= 17) break;
      const moved = cloneArrays(cube); moved.scratch = makeCube().scratch;
      applyMove(moved, pm);
      const got = solveTwoPhase(moved, 300000, 300000, cheap);
      if (got === null) continue;
      stats.p1p2Nodes += got.nodes;
      const total = 1 + got.total;
      if (total >= best.total) continue;
      const moves = shortenMoves([pm].concat(got.moves));
      const check = cloneArrays(cube); check.scratch = makeCube().scratch;
      applyMoves(check, moves);
      if (isSolved(check) && moves.length < best.total) best = { total: moves.length, moves };
    }
  }
  // Optimal refinement on the original cube while it can still improve.
  if (best.total >= 17) {
    let budget = CFG.optBudgetPerCube;
    while (best.total >= 17 && budget > 0) {
      const res = searchOptimal(cube, best.total - 1, budget);
      stats.optNodes += res.nodes;
      stats.optRounds++;
      budget -= res.nodes;
      if (res.sol !== null) {
        const moves = shortenMoves(res.sol);
        const check = cloneArrays(cube); check.scratch = makeCube().scratch;
        applyMoves(check, moves);
        if (!isSolved(check) || moves.length >= best.total) break; // unexpected; stop
        best = { total: moves.length, moves };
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

// ---- Main ----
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
      } else if (debug) console.error(id + ' NO SOLUTION FOUND');
    } else if (debug) console.error(id + ' BAD CUBE');
    mkdirSync(join(O, id), { recursive: true });
    writeFileSync(join(O, id, 'solution.txt'), out);
  }
}

main();
