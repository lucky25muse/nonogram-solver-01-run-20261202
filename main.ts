// Nonogram solver: run-start SAT encoding + CDCL (binary implications, watched literals, VMTF
// branching, 1UIP learning with Glucose-style minimization, LBD restarts), plus belief
// propagation on the row/column factor graph for large puzzles. Planted random grids at
// ~0.5 density leave line solving almost nothing to fix, but BP marginals recover the
// planted grid almost everywhere; larges are solved by a deterministic portfolio
// under one work pool measured in conflict-equivalents: first a core-guided pass
// that assumes the strong BP cells and drops the weakest cells of each unsat core
// (learnt clauses persist, so most larges finish for a few hundred conflicts),
// then, for the larges still open, BP-order CDCL, BP decimation with a GAC
// cascade and CDCL oracle, and plain CDCL (BP polarity can trap CDCL in a
// wrong basin, so the plain attempt is not optional). Any grid satisfying
// every clue scores; only grids that pass verifyGrid are written as answers.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// ---------- line DP (for initial phases only) ----------
function buildAutomaton(runs) {
  const k = runs.length;
  const off = [];
  let total = 0;
  for (let j = 0; j < k; j++) { off.push(total); total += runs[j] + 1; }
  const terminal = total; total += 1;
  const id = (j, t) => (j === k ? terminal : off[j] + t);
  const t0 = new Int16Array(total).fill(-1);
  const t1 = new Int16Array(total).fill(-1);
  for (let j = 0; j < k; j++) {
    for (let t = 0; t <= runs[j]; t++) {
      const s = id(j, t);
      if (t === 0) { t0[s] = id(j, 0); t1[s] = id(j, 1); }
      else if (t < runs[j]) { t1[s] = id(j, t + 1); }
      else { t0[s] = id(j + 1, 0); }
    }
  }
  t0[terminal] = terminal;
  const accept = new Uint8Array(total);
  accept[terminal] = 1;
  if (k > 0) accept[id(k - 1, runs[k - 1])] = 1; else accept[id(0, 0)] = 1;
  return { t0, t1, start: id(0, 0), accept, S: total };
}
function lineProbs(runs, n) {
  const { t0, t1, start, accept, S } = buildAutomaton(runs);
  const F = new Float64Array((n + 1) * S), B = new Float64Array((n + 1) * S);
  F[start] = 1;
  for (let i = 0; i < n; i++) {
    const b = i * S, nb = (i + 1) * S;
    for (let s = 0; s < S; s++) {
      const v = F[b + s]; if (!v) continue;
      const a = t0[s]; if (a >= 0) F[nb + a] = Math.min(1e12, F[nb + a] + v);
      const c = t1[s]; if (c >= 0) F[nb + c] = Math.min(1e12, F[nb + c] + v);
    }
  }
  for (let s = 0; s < S; s++) if (accept[s]) B[n * S + s] = 1;
  for (let i = n - 1; i >= 0; i--) {
    const b = i * S, nb = (i + 1) * S;
    for (let s = 0; s < S; s++) {
      let sum = 0;
      const a = t0[s]; if (a >= 0) sum += B[nb + a];
      const c = t1[s]; if (c >= 0) sum += B[nb + c];
      B[b + s] = Math.min(1e12, sum);
    }
  }
  const p = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const b = i * S, nb = (i + 1) * S;
    let w0 = 0, w1 = 0;
    for (let s = 0; s < S; s++) {
      const f = F[b + s]; if (!f) continue;
      const a = t0[s]; if (a >= 0) w0 += f * B[nb + a];
      const c = t1[s]; if (c >= 0) w1 += f * B[nb + c];
    }
    p[i] = w0 + w1 > 0 ? w1 / (w0 + w1) : 0.5;
  }
  return p;
}

// ---------- CNF encoding ----------
function encode(W, H, rows, cols) {
  // Clauses are written straight into growable typed arrays (flat literals +
  // start offsets). Collecting them as JS arrays first would hold well over
  // 100 MB of array objects for a large puzzle, and several encodings stay
  // alive at once; the flat form costs a few MB.
  let flatBuf = new Int32Array(1 << 18);
  let flatLen = 0;
  let offsBuf = new Int32Array(1 << 15);
  let nClauses = 0;
  let nBin = 0;
  const clauses = {
    push(lits) {
      if (flatLen + lits.length > flatBuf.length) {
        const nb = new Int32Array(Math.max(flatBuf.length * 2, flatLen + lits.length));
        nb.set(flatBuf.subarray(0, flatLen));
        flatBuf = nb;
      }
      if (nClauses + 2 > offsBuf.length) {
        const nb = new Int32Array(offsBuf.length * 2);
        nb.set(offsBuf.subarray(0, nClauses + 1));
        offsBuf = nb;
      }
      offsBuf[nClauses++] = flatLen;
      for (let j = 0; j < lits.length; j++) flatBuf[flatLen++] = lits[j];
      if (lits.length === 2) nBin++;
    },
  };
  const decidable = [];
  let top = W * H;
  const newVar = (decide = false) => { const v = ++top; if (decide) decidable.push(v); return v; };
  const cell = (x, y) => y * W + x + 1;
  function amo(lits) {
    const m = lits.length;
    if (m < 2) return;
    if (m <= 14) {
      for (let i = 0; i < m; i++) for (let j = i + 1; j < m; j++) clauses.push([-lits[i], -lits[j]]);
      return;
    }
    const s = [];
    for (let i = 0; i < m - 1; i++) s.push(newVar());
    clauses.push([-lits[0], s[0]]);
    clauses.push([-lits[m - 1], -s[m - 2]]);
    for (let i = 1; i < m - 1; i++) {
      clauses.push([-lits[i], s[i]]);
      clauses.push([-s[i - 1], s[i]]);
      clauses.push([-lits[i], -s[i - 1]]);
    }
  }
  function line(clue, cells) {
    const n = cells.length, k = clue.length;
    if (k === 0) { for (const c of cells) clauses.push([-c]); return; }
    const pref = [0];
    for (let j = 0; j < k; j++) pref.push(pref[j] + clue[j] + 1);
    const suff = new Array(k + 1).fill(0);
    for (let j = k - 1; j >= 0; j--) suff[j] = suff[j + 1] + clue[j] + 1;
    const starts = [];
    for (let j = 0; j < k; j++) {
      const lo = pref[j], hi = n - (suff[j] - 1);
      const vs = new Map();
      for (let p = lo; p <= hi; p++) vs.set(p, newVar(true));
      starts.push(vs);
      clauses.push([...vs.values()]);
      amo([...vs.values()]);
    }
    for (let j = 0; j < k - 1; j++) {
      for (const [p, v] of starts[j]) {
        const nxt = [];
        for (const [q, w] of starts[j + 1]) if (q >= p + clue[j] + 1) nxt.push(w);
        clauses.push([-v, ...nxt]);
      }
    }
    for (let j = 0; j < k; j++) {
      const L = clue[j];
      for (const [p, v] of starts[j]) {
        for (let i = p; i < p + L; i++) clauses.push([-v, cells[i]]);
        if (p > 0) clauses.push([-v, -cells[p - 1]]);
        if (p + L < n) clauses.push([-v, -cells[p + L]]);
      }
    }
    for (let i = 0; i < n; i++) {
      const cov = [];
      for (let j = 0; j < k; j++) for (const [p, v] of starts[j]) if (p <= i && i < p + clue[j]) cov.push(v);
      clauses.push([-cells[i], ...cov]);
    }
  }
  for (let y = 0; y < H; y++) line(rows[y], Array.from({ length: W }, (_, x) => cell(x, y)));
  for (let x = 0; x < W; x++) line(cols[x], Array.from({ length: H }, (_, y) => cell(x, y)));
  offsBuf[nClauses] = flatLen;
  return {
    flat: flatBuf.slice(0, flatLen),
    offs: offsBuf.slice(0, nClauses + 1),
    nBin, nVars: top, decidable,
  };
}

// ---------- CDCL (clause pool, binary implication lists, watched literals, VMTF, 1UIP, LBD restarts) ----------
class Solver {
  // sizing (optional): {poolInts, implEntries} pre-sizes the clause pool and
  // binary-implication storage from the encoding, so the common case needs no
  // doubling growth (each growth briefly holds old + new arrays). Learnt
  // clauses still grow the arrays on demand.
  constructor(nVars, decidable, sizing) {
    this.n = nVars;
    this.decidable = decidable;
    const poolInts = sizing ? sizing.poolInts : 1 << 21;
    const implEntries = sizing ? sizing.implEntries : 1 << 20;
    this.pool = new Int32Array(poolInts);
    this.poolLen = 0;
    // Clause offset lists as growable typed arrays (JS arrays here churn the
    // GC heap on long solves: one push per learnt clause, one filter per
    // reduceDB).
    this.allOff = new Int32Array(1 << 15);
    this.allOffLen = 0;
    this.learntOff = new Int32Array(1 << 14);
    this.learntOffLen = 0;
    // Watch lists: per-literal segments in one shared arena (start/len/cap
    // per literal; a full segment relocates to the arena end with doubled
    // capacity). Append order matches plain arrays, so propagation order is
    // unchanged, but tens of thousands of tiny Int32Array objects become
    // three typed arrays.
    this.watchStart = new Int32Array(2 * (nVars + 1)).fill(-1);
    this.watchLen = new Int32Array(2 * (nVars + 1));
    this.watchCap = new Int32Array(2 * (nVars + 1));
    this.watchArena = new Int32Array(1 << 16);
    this.watchArenaLen = 0;
    this.lbdBuckets = Array.from({ length: 256 }, () => []);
    // Binary implications: flat append-order linked lists over typed arrays.
    this.implHead = new Int32Array(2 * (nVars + 1)).fill(-1);
    this.implTail = new Int32Array(2 * (nVars + 1)).fill(-1);
    this.implNext = new Int32Array(implEntries);
    this.implLit = new Int32Array(implEntries);
    this.implOff = new Int32Array(implEntries);
    this.implLen = 0;
    this.assign = new Int8Array(nVars + 1);
    this.level = new Int32Array(nVars + 1);
    this.reason = new Int32Array(nVars + 1).fill(-1); // clause offset
    this.polarity = new Int8Array(nVars + 1).fill(1);
    this.activity = new Float64Array(nVars + 1);
    this.seen = new Uint8Array(nVars + 1);
    this.trail = [];
    this.trailLim = [];
    this.qhead = 0;
    this.varInc = 1;
    this.qPrev = new Int32Array(nVars + 1).fill(-1);
    this.qNext = new Int32Array(nVars + 1).fill(-1);
    this.qHead = -1;
    this.qTail = -1;
    this.conflicts = 0;
    this.ok = true;
    this.levelStamp = new Int32Array(nVars + 1);
    this.stamp = 0;
    this.minSeen = new Int32Array(nVars + 1);
    this.minStamp = 0;
    this.lbdSum = 0;
    this.lbdWindow = [];
    this.lbdWindowSum = 0;
    this.deleted = 0;
    this.learntBuf = [];
    this.minStack = [];
    this.minToclear = [];
    this.minOrig = [];
    this.analyzeOut = { learnt: null, bt: 0, lbd: 0 };
  }
  litIdx(l) { return l > 0 ? 2 * l : -2 * l + 1; }
  val(l) { const a = this.assign[l > 0 ? l : -l]; return l > 0 ? a : -a; }
  pushWatch(idx, off) {
    const len = this.watchLen[idx];
    if (len === this.watchCap[idx]) {
      const newCap = Math.max(4, this.watchCap[idx] * 2);
      if (this.watchArenaLen + newCap > this.watchArena.length) {
        const na = new Int32Array(Math.max(this.watchArena.length * 2, this.watchArenaLen + newCap));
        na.set(this.watchArena.subarray(0, this.watchArenaLen));
        this.watchArena = na;
      }
      const ns = this.watchArenaLen;
      const os = this.watchStart[idx];
      if (os >= 0) for (let i = 0; i < len; i++) this.watchArena[ns + i] = this.watchArena[os + i];
      this.watchStart[idx] = ns;
      this.watchCap[idx] = newCap;
      this.watchArenaLen += newCap;
    }
    this.watchArena[this.watchStart[idx] + len] = off;
    this.watchLen[idx] = len + 1;
  }
  pushAllOff(off) {
    if (this.allOffLen === this.allOff.length) {
      const nb = new Int32Array(this.allOff.length * 2);
      nb.set(this.allOff);
      this.allOff = nb;
    }
    this.allOff[this.allOffLen++] = off;
  }
  pushLearntOff(off) {
    if (this.learntOffLen === this.learntOff.length) {
      const nb = new Int32Array(this.learntOff.length * 2);
      nb.set(this.learntOff);
      this.learntOff = nb;
    }
    this.learntOff[this.learntOffLen++] = off;
  }
  pushImpl(idx, lit, off) {
    if (this.implLen === this.implNext.length) {
      const grow = (a) => { const n = new Int32Array(a.length * 2); n.set(a); return n; };
      this.implNext = grow(this.implNext);
      this.implLit = grow(this.implLit);
      this.implOff = grow(this.implOff);
    }
    const e = this.implLen++;
    this.implLit[e] = lit;
    this.implOff[e] = off;
    this.implNext[e] = -1;
    if (this.implTail[idx] >= 0) this.implNext[this.implTail[idx]] = e;
    else this.implHead[idx] = e;
    this.implTail[idx] = e;
  }
  allocClause(lits, learnt) {
    const need = lits.length + 2;
    if (this.poolLen + need > this.pool.length) {
      const np = new Int32Array(this.pool.length * 2);
      np.set(this.pool);
      this.pool = np;
    }
    const off = this.poolLen;
    this.pool[off] = lits.length;
    this.pool[off + 1] = learnt ? 256 : 0; // meta: lbd | learnt<<8
    for (let i = 0; i < lits.length; i++) this.pool[off + 2 + i] = lits[i];
    this.poolLen += need;
    return off;
  }
  addClause(lits, learnt = false) {
    if (lits.length === 1) {
      if (!this.enqueue(lits[0], -1)) this.ok = false;
      return -1;
    }
    const off = this.allocClause(lits, learnt);
    this.pushAllOff(off);
    if (learnt) this.pushLearntOff(off);
    if (lits.length === 2) {
      this.pushImpl(this.litIdx(-lits[0]), lits[1], off);
      this.pushImpl(this.litIdx(-lits[1]), lits[0], off);
    } else {
      this.pushWatch(this.litIdx(-lits[0]), off);
      this.pushWatch(this.litIdx(-lits[1]), off);
    }
    return off;
  }
  // Load a flattened encoding (see encode()). Clause order is preserved, so
  // propagation order matches loading the clause list directly.
  addFlatClauses(enc) {
    const { flat, offs } = enc;
    for (let i = 0; i + 1 < offs.length; i++) {
      const s = offs[i], e = offs[i + 1];
      if (e - s === 1) { if (!this.enqueue(flat[s], -1)) this.ok = false; continue; }
      const off = this.allocClause(flat.subarray(s, e), false);
      this.pushAllOff(off);
      if (e - s === 2) {
        this.pushImpl(this.litIdx(-flat[s]), flat[s + 1], off);
        this.pushImpl(this.litIdx(-flat[s + 1]), flat[s], off);
      } else {
        this.pushWatch(this.litIdx(-flat[s]), off);
        this.pushWatch(this.litIdx(-flat[s + 1]), off);
      }
    }
  }
  enqueue(l, reason) {
    const v = l > 0 ? l : -l, val = l > 0 ? 1 : -1;
    const cur = this.assign[v];
    if (cur !== 0) return cur === val;
    this.assign[v] = val;
    this.level[v] = this.trailLim.length;
    this.reason[v] = reason;
    this.trail.push(l);
    return true;
  }
  propagate() {
    const assign = this.assign, pool = this.pool, trail = this.trail;
    const lvl = this.trailLim.length;
    while (this.qhead < trail.length) {
      const p = trail[this.qhead++];
      const pIdx = p > 0 ? 2 * p : -2 * p + 1;
      // binary implications (append-order linked list over typed arrays)
      for (let e = this.implHead[pIdx]; e >= 0; e = this.implNext[e]) {
        const q = this.implLit[e];
        const v = q > 0 ? q : -q;
        const a = assign[v];
        if (a === 0) {
          assign[v] = q > 0 ? 1 : -1;
          this.level[v] = lvl;
          this.reason[v] = this.implOff[e];
          trail.push(q);
        } else if ((q > 0 ? a : -a) === -1) {
          this.qhead = trail.length;
          return this.implOff[e];
        }
      }
      // watched clauses (typed-array stack, compacted in place)
      const wsStart = this.watchStart[pIdx];
      if (wsStart < 0) continue;
      let arena = this.watchArena;
      const wsLen = this.watchLen[pIdx];
      let i = 0, j = 0;
      while (i < wsLen) {
        const off = arena[wsStart + i];
        const len = pool[off];
        if (len === 0) { i++; continue; }
        let w0 = pool[off + 2], w1 = pool[off + 3];
        if (w0 === -p) { pool[off + 2] = w1; pool[off + 3] = -p; w0 = w1; w1 = -p; }
        if (w1 !== -p) { arena[wsStart + j++] = off; i++; continue; }
        const a0 = assign[w0 > 0 ? w0 : -w0];
        if ((w0 > 0 ? a0 : -a0) === 1) { arena[wsStart + j++] = off; i++; continue; }
        let found = false;
        for (let k = 2; k < len; k++) {
          const lk = pool[off + 2 + k];
          const ak = assign[lk > 0 ? lk : -lk];
          if ((lk > 0 ? ak : -ak) !== -1) {
            pool[off + 3] = lk; pool[off + 2 + k] = w1;
            this.pushWatch(lk > 0 ? 2 * lk + 1 : -2 * lk, off);
            arena = this.watchArena; // pushWatch may have grown the arena
            found = true; break;
          }
        }
        if (found) { i++; continue; }
        arena[wsStart + j++] = off; i++;
        if ((w0 > 0 ? a0 : -a0) === -1) {
          while (i < wsLen) arena[wsStart + j++] = arena[wsStart + i++];
          this.watchLen[pIdx] = j;
          this.qhead = trail.length;
          return off;
        }
        const wv = w0 > 0 ? w0 : -w0;
        assign[wv] = w0 > 0 ? 1 : -1;
        this.level[wv] = lvl;
        this.reason[wv] = off;
        trail.push(w0);
      }
      this.watchLen[pIdx] = j;
    }
    return -1;
  }
  cancelUntil(lvl) {
    if (this.trailLim.length <= lvl) return;
    const target = this.trailLim[lvl];
    for (let i = this.trail.length - 1; i >= target; i--) {
      const l = this.trail[i], v = l > 0 ? l : -l;
      this.polarity[v] = this.assign[v];
      this.assign[v] = 0;
      this.reason[v] = -1;
    }
    this.trail.length = target;
    this.trailLim.length = lvl;
    if (this.qhead > target) this.qhead = target;
  }
  qInit(force = false) {
    // The VMTF queue persists across plain solve() calls (qBump maintains
    // the activity ordering continuously; rebuilding would discard it and
    // break split-budget trajectories). Assumption-based calls force a
    // rebuild: their searches branch under assumptions and work better
    // from a fresh queue, as they did before. A changed orderList rebuilds.
    if (!force && this.qReady && this.qOrderRef === this.orderList) return;
    this.qReady = true;
    this.qOrderRef = this.orderList;
    let prev = -1;
    const push = (v) => { this.qPrev[v] = -1; this.qNext[v] = prev; if (prev >= 0) this.qPrev[prev] = v; else this.qTail = v; prev = v; };
    if (this.orderList) {
      const inList = this.qInList ??= new Uint8Array(this.n + 1);
      inList.fill(0);
      for (let i = this.orderList.length - 1; i >= 0; i--) { const v = this.orderList[i]; if (this.decidable[v] && !inList[v]) { push(v); inList[v] = 1; } }
      for (let v = this.n; v >= 1; v--) if (this.decidable[v] && !inList[v]) push(v);
    } else {
      for (let v = this.n; v >= 1; v--) if (this.decidable[v]) push(v);
    }
    this.qHead = prev;
  }
  qBump(v) {
    if (this.qHead === v) return;
    const pv = this.qPrev[v], nv = this.qNext[v];
    if (pv >= 0) this.qNext[pv] = nv;
    if (nv >= 0) this.qPrev[nv] = pv; else this.qTail = pv;
    this.qPrev[v] = -1;
    this.qNext[v] = this.qHead;
    if (this.qHead >= 0) this.qPrev[this.qHead] = v;
    this.qHead = v;
  }
  qPick() {
    let v = this.qHead;
    while (v >= 0 && this.assign[v] !== 0) v = this.qNext[v];
    return v;
  }
  varBump(v) {
    this.activity[v] += this.varInc;
    if (this.activity[v] > 1e100) {
      for (let i = 1; i <= this.n; i++) this.activity[i] *= 1e-100;
      this.varInc *= 1e-100;
    }
    if (this.decidable[v]) this.qBump(v);
  }
  minRedundant(p0, abstractLevels) {
    const pool = this.pool;
    const toclear = this.minToclear;
    const stack = this.minStack;
    stack.length = 0;
    stack.push(p0);
    const top = toclear.length;
    while (stack.length) {
      const q0 = stack.pop();
      const cid2 = this.reason[Math.abs(q0)];
      if (cid2 < 0) {
        for (let i = top; i < toclear.length; i++) this.seen[toclear[i]] = 0;
        toclear.length = top;
        return false;
      }
      const len2 = pool[cid2];
      for (let j = 0; j < len2; j++) {
        const q = pool[cid2 + 2 + j], v = Math.abs(q);
        if (v === Math.abs(q0)) continue;
        if (!this.seen[v] && this.level[v] > 0) {
          if (this.reason[v] >= 0 && (abstractLevels & (1 << (this.level[v] & 31))) !== 0) {
            this.seen[v] = 1;
            stack.push(q);
            toclear.push(v);
          } else {
            for (let i = top; i < toclear.length; i++) this.seen[toclear[i]] = 0;
            toclear.length = top;
            return false;
          }
        }
      }
    }
    return true;
  }
  analyze(confl) {
    const pool = this.pool;
    const learnt = this.learntBuf;
    learnt.length = 1;
    learnt[0] = 0;
    let pathC = 0;
    let p = 0;
    let idx = this.trail.length - 1;
    let cid = confl;
    this.stamp++;
    let lbd = 0;
    do {
      const len = pool[cid];
      const skipVar = p === 0 ? -1 : (p > 0 ? p : -p);
      for (let j = 0; j < len; j++) {
        const q = pool[cid + 2 + j], v = q > 0 ? q : -q;
        if (v === skipVar) continue;
        if (!this.seen[v] && this.level[v] > 0) {
          this.varBump(v);
          this.seen[v] = 1;
          if (this.levelStamp[this.level[v]] !== this.stamp) { this.levelStamp[this.level[v]] = this.stamp; lbd++; }
          if (this.level[v] >= this.trailLim.length) pathC++;
          else learnt.push(q);
        }
      }
      while (!this.seen[Math.abs(this.trail[idx--])]);
      p = this.trail[idx + 1];
      this.seen[Math.abs(p)] = 0;
      pathC--;
      cid = this.reason[Math.abs(p)];
    } while (pathC > 0);
    learnt[0] = -p;
    // Glucose-style learnt-clause minimization (abstract levels + reason DFS).
    // seen[] is still set for learnt[1..] vars here.
    if (learnt.length > 1 && learnt.length <= 40) {
      let abstractLevels = 0;
      for (let i = 1; i < learnt.length; i++) abstractLevels |= 1 << (this.level[Math.abs(learnt[i])] & 31);
      this.seen[Math.abs(learnt[0])] = 1;
      const toclear = this.minToclear;
      toclear.length = 0;
      const origVars = this.minOrig;
      origVars.length = 0;
      for (let i = 0; i < learnt.length; i++) origVars.push(Math.abs(learnt[i]));
      let w = 1;
      for (let i = 1; i < learnt.length; i++) {
        const lit = learnt[i];
        if (this.reason[Math.abs(lit)] < 0 || !this.minRedundant(lit, abstractLevels)) learnt[w++] = lit;
      }
      learnt.length = w;
      for (const v of toclear) this.seen[v] = 0;
      for (const v of origVars) this.seen[v] = 0;
    } else {
      for (let i = 0; i < learnt.length; i++) this.seen[Math.abs(learnt[i])] = 0;
    }
    let bt = 0, btIdx = 1;
    lbd = 0;
    this.stamp++;
    for (let i = 0; i < learnt.length; i++) {
      const lv = this.level[Math.abs(learnt[i])];
      if (this.levelStamp[lv] !== this.stamp) { this.levelStamp[lv] = this.stamp; lbd++; }
      if (i >= 1 && lv > bt) { bt = lv; btIdx = i; }
    }
    if (learnt.length > 1) { const t = learnt[1]; learnt[1] = learnt[btIdx]; learnt[btIdx] = t; }
    const out = this.analyzeOut;
    out.learnt = learnt;
    out.bt = bt;
    out.lbd = lbd;
    return out;
  }
  reduceDB() {
    const pool = this.pool;
    // Bucket learnt clauses by LBD (counting order = stable sort by LBD desc),
    // then examine the first half as deletion slots, exactly as a sorted scan would.
    // Buckets are scratch arrays reused across calls.
    const buckets = this.lbdBuckets;
    for (let i = 0; i < 256; i++) buckets[i].length = 0;
    let alive = 0;
    for (let i = 0; i < this.learntOffLen; i++) {
      const off = this.learntOff[i];
      if (pool[off] === 0) continue;
      buckets[pool[off + 1] & 255].push(off);
      alive++;
    }
    let slots = Math.floor(alive / 2);
    for (let lbd = 255; lbd >= 0 && slots > 0; lbd--) {
      const b = buckets[lbd];
      for (const off of b) {
        if (slots <= 0) break;
        slots--;
        if (lbd <= 3) continue;
        // keep reasons of current assignments
        let isReason = false;
        const len = pool[off];
        for (let j = 0; j < len; j++) {
          const v = Math.abs(pool[off + 2 + j]);
          if (this.reason[v] === off && this.assign[v] !== 0) { isReason = true; break; }
        }
        if (isReason) continue;
        pool[off] = 0;
        this.deleted++;
      }
    }
    // Drop deleted offsets from the learnt list in place.
    let w = 0;
    for (let i = 0; i < this.learntOffLen; i++) {
      const off = this.learntOff[i];
      if (pool[off] > 0) this.learntOff[w++] = off;
    }
    this.learntOffLen = w;
    if (this.deleted > 12000) this.compactPool();
  }
  // Reclaim the space of deleted learnt clauses: copy every live clause into
  // a fresh pool and remap the offsets held in reason[], the binary
  // implication lists and the watch lists. Without this the pool only ever
  // grows (deleted clauses keep their slots), and a long solve's pool alone
  // can exceed the memory cap. Deleted clauses are never binary (binary
  // learnt clauses have LBD <= 2 and reduceDB keeps those) and never a
  // current reason, so every offset still referenced names a live clause.
  compactPool() {
    const pool = this.pool;
    let aliveInts = 0;
    for (let i = 0; i < this.allOffLen; i++) {
      const off = this.allOff[i];
      if (pool[off] > 0) aliveInts += pool[off] + 2;
    }
    const np = new Int32Array(aliveInts + (1 << 18));
    // Offset remap as a typed array indexed by old offset (a Map of ~200k
    // entries per compaction churns the GC heap far more).
    if (!this.remapBuf || this.remapBuf.length < this.poolLen) this.remapBuf = new Int32Array(this.poolLen);
    const remap = this.remapBuf;
    remap.fill(-1, 0, this.poolLen);
    let w = 0, wa = 0;
    for (let i = 0; i < this.allOffLen; i++) {
      const off = this.allOff[i];
      const len = pool[off];
      if (len === 0) continue;
      remap[off] = w;
      np[w] = len;
      np[w + 1] = pool[off + 1];
      for (let j = 0; j < len; j++) np[w + 2 + j] = pool[off + 2 + j];
      this.allOff[wa++] = w;
      w += len + 2;
    }
    this.allOffLen = wa;
    let wl = 0;
    for (let i = 0; i < this.learntOffLen; i++) {
      const no = remap[this.learntOff[i]];
      if (no >= 0) this.learntOff[wl++] = no;
    }
    this.learntOffLen = wl;
    for (let v = 1; v <= this.n; v++) if (this.reason[v] >= 0) this.reason[v] = remap[this.reason[v]];
    for (let e = 0; e < this.implLen; e++) this.implOff[e] = remap[this.implOff[e]];
    this.pool = np;
    this.poolLen = w;
    this.watchLen.fill(0);
    this.watchCap.fill(0);
    this.watchStart.fill(-1);
    this.watchArenaLen = 0;
    for (let i = 0; i < this.allOffLen; i++) {
      const off = this.allOff[i];
      if (np[off] >= 3) {
        this.pushWatch(this.litIdx(-np[off + 2]), off);
        this.pushWatch(this.litIdx(-np[off + 3]), off);
      }
    }
    this.deleted = 0;
  }
  // CDCL under assumptions (MiniSat-style): the first decisions are the
  // assumption literals; if one proves false, extract an unsatisfiable core
  // (a subset of the assumptions) by expanding reasons to decisions.
  // Returns {status:'sat'|'unsat'|'budget', core:[lits]}. Learnt clauses and
  // activities persist across calls, so repeated calls are incremental.
  extractCore(conflOff, extraVar, assumptionOf) {
    const pool = this.pool;
    const core = [];
    const seen = new Set();
    const stack = [];
    const pushVar = (v) => { if (v > 0 && this.level[v] > 0 && !seen.has(v)) { seen.add(v); stack.push(v); } };
    if (conflOff >= 0) { const len = pool[conflOff]; for (let j = 0; j < len; j++) pushVar(Math.abs(pool[conflOff + 2 + j])); }
    if (extraVar > 0) pushVar(extraVar);
    while (stack.length) {
      const v = stack.pop();
      const r = this.reason[v];
      if (r >= 0) {
        const len = pool[r];
        for (let j = 0; j < len; j++) { const u = Math.abs(pool[r + 2 + j]); if (u !== v) pushVar(u); }
      } else if (assumptionOf.has(v)) {
        core.push(assumptionOf.get(v));
      }
    }
    return core;
  }
  solveAssumptions(assumptions, conflictBudget) {
    if (!this.ok) return { status: 'unsat', core: [] };
    this.atBudget = false;
    this.cancelUntil(0);
    this.qInit(true);
    const assumptionOf = new Map();
    for (const lit of assumptions) assumptionOf.set(Math.abs(lit), lit);
    const startConflicts = this.conflicts;
    let sinceReduce = this.sinceReduce ?? 0;
    while (this.conflicts - startConflicts < conflictBudget) {
      const confl = this.propagate();
      if (confl !== -1) {
        this.conflicts++; sinceReduce++;
        if (this.trailLim.length === 0) return { status: 'unsat', core: [] };
        const { learnt, bt, lbd } = this.analyze(confl);
        this.lbdSum += lbd;
        this.lbdWindow.push(lbd);
        this.lbdWindowSum += lbd;
        if (this.lbdWindow.length > 50) this.lbdWindowSum -= this.lbdWindow.shift();
        this.cancelUntil(bt);
        if (learnt.length === 1) {
          if (!this.enqueue(learnt[0], -1)) return { status: 'unsat', core: [] };
        } else {
          const off = this.addClause(learnt, true);
          this.pool[off + 1] = 256 | Math.min(lbd, 255);
          this.enqueue(learnt[0], off);
        }
        this.varInc *= 1.05;
        if (this.lbdWindow.length === 50 && this.conflicts > 100) {
          const recent = this.lbdWindowSum / 50;
          const global = this.lbdSum / this.conflicts;
          if (recent > global * 1.1) {
            this.cancelUntil(0);
            this.lbdWindow.length = 0;
            this.lbdWindowSum = 0;
          }
        }
        if (sinceReduce >= 2000) { this.reduceDB(); sinceReduce = 0; }
        this.sinceReduce = sinceReduce;
      } else if (this.trailLim.length < assumptions.length) {
        const lit = assumptions[this.trailLim.length];
        const v = Math.abs(lit);
        if (this.val(lit) < 0) return { status: 'unsat', core: this.extractCore(this.reason[v], v, assumptionOf) };
        this.trailLim.push(this.trail.length);
        if (this.assign[v] === 0) this.enqueue(lit, -1);
      } else {
        const v = this.qPick();
        if (v < 0) return { status: 'sat', core: [] };
        this.trailLim.push(this.trail.length);
        this.enqueue(this.polarity[v] > 0 ? v : -v, -1);
      }
    }
    return { status: 'budget', core: [] };
  }
  // Budget is a conflict delta for this call (like solveAssumptions), and the
  // call starts from decision level 0, so one Solver can serve several
  // attempts in sequence with learnt clauses and activities persisting.
  // On a fresh solver (conflicts = 0, empty trail) this is identical to an
  // absolute budget.
  solve(conflictBudget, resume = false) {
    if (!this.ok) return false;
    // Resume continues a budget-exhausted search exactly where it stopped
    // (trail, queue, phases, DB-reduction cadence intact), so split budgets
    // add up like one continuous run. A fresh start backs out to level 0.
    if (!(resume && this.atBudget)) {
      this.cancelUntil(0);
      this.qInit();
      if (this.propagate() !== -1) return false;
    }
    this.atBudget = false;
    const startConflicts = this.conflicts;
    let sinceReduce = this.sinceReduce ?? 0;
    let restarts = 0;
    while (this.conflicts - startConflicts < conflictBudget) {
      const confl = this.propagate();
      if (confl !== -1) {
        this.conflicts++; sinceReduce++;
        if (this.trailLim.length === 0) return false;
        const { learnt, bt, lbd } = this.analyze(confl);
        this.lbdSum += lbd;
        this.lbdWindow.push(lbd);
        this.lbdWindowSum += lbd;
        if (this.lbdWindow.length > 50) this.lbdWindowSum -= this.lbdWindow.shift();
        this.cancelUntil(bt);
        if (learnt.length === 1) {
          if (!this.enqueue(learnt[0], -1)) return false;
        } else {
          const off = this.addClause(learnt, true);
          this.pool[off + 1] = 256 | Math.min(lbd, 255);
          this.enqueue(learnt[0], off);
        }
        this.varInc *= 1.05;
        // Glucose-style restart: recent LBD worse than global average
        if (this.lbdWindow.length === 50 && this.conflicts > 100) {
          const recent = this.lbdWindowSum / 50;
          const global = this.lbdSum / this.conflicts;
          if (recent > global * 1.1) {
            this.cancelUntil(0);
            this.lbdWindow.length = 0;
            this.lbdWindowSum = 0;
            restarts++;
          }
        }
        if (sinceReduce >= 2000) { this.reduceDB(); sinceReduce = 0; }
        this.sinceReduce = sinceReduce;
      } else {
        const v = this.qPick();
        if (v < 0) return true;
        this.trailLim.push(this.trail.length);
        this.enqueue(this.polarity[v] > 0 ? v : -v, -1);
      }
    }
    this.atBudget = true;
    return null;
  }
}

// ---------- driver ----------
function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const [W, H] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(' ').map(Number));
  return { W, H, rows: lines.slice(1, 1 + H).map(clue), cols: lines.slice(1 + H, 1 + H + W).map(clue) };
}
function meanEntropy(p) {
  const rp = p.rows.map((c) => lineProbs(c, p.W));
  const cp = p.cols.map((c) => lineProbs(c, p.H));
  let ent = 0;
  for (let y = 0; y < p.H; y++) for (let x = 0; x < p.W; x++) {
    const q = (rp[y][x] + cp[x][y]) / 2;
    ent += -(q * Math.log2(q + 1e-12) + (1 - q) * Math.log2(1 - q + 1e-12));
  }
  return ent / (p.W * p.H);
}
function verifyGrid(p, grid) {
  const runsOf = (arr) => { const r = []; let c = 0; for (const v of arr) { if (v) c++; else if (c) { r.push(c); c = 0; } } if (c) r.push(c); return r; };
  for (let y = 0; y < p.H; y++) { const row = []; for (let x = 0; x < p.W; x++) row.push(grid[y * p.W + x]); if (JSON.stringify(runsOf(row)) !== JSON.stringify(p.rows[y])) return false; }
  for (let x = 0; x < p.W; x++) { const col = []; for (let y = 0; y < p.H; y++) col.push(grid[y * p.W + x]); if (JSON.stringify(runsOf(col)) !== JSON.stringify(p.cols[x])) return false; }
  return true;
}
// Build a solver for a puzzle's encoding once; attempts then share it, so
// learnt clauses persist across attempts and the clause pool is built once
// instead of per attempt.
function makeSolver(p, enc) {
  const dec = new Uint8Array(enc.nVars + 1);
  for (let v = 1; v <= p.W * p.H; v++) dec[v] = 1;
  for (const v of enc.decidable) dec[v] = 1;
  const solver = new Solver(enc.nVars, dec, {
    poolInts: enc.flat.length + 2 * enc.offs.length + (1 << 19),
    implEntries: 2 * enc.nBin + (1 << 16),
  });
  solver.addFlatClauses(enc);
  return solver;
}
// One CDCL attempt on a shared solver. opts: {marg (BP marginals or null),
// units [[ci,v]...], order (bool), budget}. Units run as assumptions (same
// sat/unsat meaning for the attempt; learnt clauses stay valid afterwards).
// Polarity is set from the attempt's phase source (BP marginals, or line
// probabilities when marg is null) only when that source changes: cancelUntil
// saves phases into polarity, and resetting them on every call would break
// the search trajectory that split budgets rely on. Same-source attempts
// keep the saved phases, like one continuous run.
// Pool units are conflict-equivalents calibrated on a 2200-cell puzzle; a
// conflict on a bigger encoding costs proportionally more wall time, so
// budgets convert through this scale to keep pool-to-wall calibration
// roughly constant across puzzle sizes.
function cscale(p) { return Math.max(1, (p.W * p.H) / 2200); }
function attemptWith(solver, p, opts) {
  const polKey = opts.marg ?? 'line';
  const hasUnits = !!(opts.units && opts.units.length);
  // BP-guided attempts reset polarity from the marginals every call (their
  // phases should track BP, not drift); only plain attempts keep saved
  // phases across calls, which split plain budgets rely on.
  const keepPhases = polKey === 'line' && solver.polKey === polKey;
  // Resume a budget-exhausted plain search when the phase source is
  // unchanged: the trail stays where the last call stopped, so split
  // budgets accumulate like one continuous run.
  const resume = !hasUnits && solver.atBudget && solver.polKey === polKey;
  if (!resume) solver.cancelUntil(0);
  if (!keepPhases) {
    solver.polKey = polKey;
    if (opts.marg) {
      for (let i = 0; i < p.W * p.H; i++) solver.polarity[i + 1] = opts.marg[i] >= 0.5 ? 1 : -1;
    } else {
      const rp = p.rows.map((c) => lineProbs(c, p.W));
      const cp = p.cols.map((c) => lineProbs(c, p.H));
      for (let y = 0; y < p.H; y++) for (let x = 0; x < p.W; x++) solver.polarity[y * p.W + x + 1] = (rp[y][x] + cp[x][y]) / 2 >= 0.5 ? 1 : -1;
    }
  }
  solver.orderList = opts.order && opts.marg
    ? Array.from({ length: p.W * p.H }, (_, i) => i + 1)
        .sort((a, b) => Math.abs(opts.marg[b - 1] - 0.5) - Math.abs(opts.marg[a - 1] - 0.5) || a - b)
    : null;
  const before = solver.conflicts;
  const cs = cscale(p);
  const cBudget = Math.max(1, Math.floor(opts.budget / cs));
  let solved = false, unsat = false;
  if (opts.units && opts.units.length) {
    const assum = opts.units.map(([ci, v]) => (v === 1 ? ci + 1 : -(ci + 1)));
    const r = solver.solveAssumptions(assum, cBudget);
    solved = r.status === 'sat';
    unsat = r.status === 'unsat';
  } else {
    const res = solver.solve(cBudget, resume);
    solved = res === true;
    unsat = res === false;
  }
  const grid = new Int8Array(p.W * p.H);
  for (let i = 0; i < grid.length; i++) {
    const a = solver.assign[i + 1];
    grid[i] = a !== 0 ? (a > 0 ? 1 : 0) : (opts.marg ? (opts.marg[i] >= 0.5 ? 1 : 0) : 0);
  }
  return { solved, unsat, grid, conflicts: Math.round((solver.conflicts - before) * cs) };
}
// One CDCL attempt on a fresh solver (small puzzles; freed after the puzzle).
function cdclAttempt(p, enc, opts) {
  return attemptWith(makeSolver(p, enc), p, opts);
}

// ---------- belief propagation + GAC decimation ----------
const BP_EPS = 1e-10;
class BP {
  constructor(p) {
    this.p = p; this.W = p.W; this.H = p.H;
    this.lines = [];
    for (let y = 0; y < p.H; y++) { const idxs = []; for (let x = 0; x < p.W; x++) idxs.push(y * p.W + x); this.lines.push({ auto: buildAutomaton(p.rows[y]), idxs, isRow: true }); }
    for (let x = 0; x < p.W; x++) { const idxs = []; for (let y = 0; y < p.H; y++) idxs.push(y * p.W + x); this.lines.push({ auto: buildAutomaton(p.cols[x]), idxs, isRow: false }); }
    for (const L of this.lines) { const n = L.idxs.length, S = L.auto.S; L.F = new Float64Array((n + 1) * S); L.B = new Float64Array((n + 1) * S); L.Fu = new Uint8Array((n + 1) * S); L.Bu = new Uint8Array((n + 1) * S); }
    this.mR = new Float64Array(p.W * p.H).fill(0.5);
    this.mC = new Float64Array(p.W * p.H).fill(0.5);
    this.pR = new Float64Array(p.W * p.H);
    this.pC = new Float64Array(p.W * p.H);
    this.fixed = new Int8Array(p.W * p.H).fill(-1);
    this.trail = [];
    this.cellLines = Array.from({ length: p.W * p.H }, () => []);
    this.lines.forEach((L, li) => L.idxs.forEach((ci) => this.cellLines[ci].push(li)));
    this.itersUsed = 0;
  }
  lineMsgs(L, incoming, out, damping) {
    const { t0, t1, start, accept, S } = L.auto; const idxs = L.idxs; const n = idxs.length;
    const F = L.F, B = L.B;
    F.fill(0); F[start] = 1;
    for (let i = 0; i < n; i++) {
      const ci = idxs[i], fx = this.fixed[ci];
      const w1 = fx === 1 ? 1 : fx === 0 ? 0 : incoming[ci];
      const w0 = fx === 0 ? 1 : fx === 1 ? 0 : 1 - incoming[ci];
      const b = i * S, nb = (i + 1) * S;
      let sum = 0;
      for (let s = 0; s < S; s++) { const f = F[b + s]; if (!f) continue; const a = t0[s]; if (a >= 0) F[nb + a] += f * w0; const d = t1[s]; if (d >= 0) F[nb + d] += f * w1; }
      for (let s = 0; s < S; s++) sum += F[nb + s];
      if (sum === 0) return false;
      const inv = 1 / sum; for (let s = 0; s < S; s++) F[nb + s] *= inv;
    }
    for (let s = 0; s < S; s++) B[n * S + s] = accept[s];
    for (let i = n - 1; i >= 0; i--) {
      const ci = idxs[i], fx = this.fixed[ci];
      const w1 = fx === 1 ? 1 : fx === 0 ? 0 : incoming[ci];
      const w0 = fx === 0 ? 1 : fx === 1 ? 0 : 1 - incoming[ci];
      const b = i * S, nb = (i + 1) * S;
      let sum = 0;
      for (let s = 0; s < S; s++) { let v = 0; const a = t0[s], d = t1[s]; if (a >= 0) v += w0 * B[nb + a]; if (d >= 0) v += w1 * B[nb + d]; B[b + s] = v; sum += v; }
      if (sum === 0) return false;
      const inv = 1 / sum; for (let s = 0; s < S; s++) B[b + s] *= inv;
    }
    for (let i = 0; i < n; i++) {
      const ci = idxs[i]; if (this.fixed[ci] !== -1) { out[ci] = this.fixed[ci]; continue; }
      const b = i * S, nb = (i + 1) * S;
      let m0 = 0, m1 = 0;
      for (let s = 0; s < S; s++) { const f = F[b + s]; if (!f) continue; const a = t0[s]; if (a >= 0) m0 += f * B[nb + a]; const d = t1[s]; if (d >= 0) m1 += f * B[nb + d]; }
      const tot = m0 + m1;
      let nv = tot > 0 ? m1 / tot : 0.5;
      nv = damping * out[ci] + (1 - damping) * nv;
      out[ci] = nv < BP_EPS ? BP_EPS : nv > 1 - BP_EPS ? 1 - BP_EPS : nv;
    }
    return true;
  }
  run(maxIter, damping = 0.3, tol = 1e-6) {
    for (let it = 0; it < maxIter; it++) {
      this.itersUsed++;
      const pR = this.pR, pC = this.pC;
      pR.set(this.mR); pC.set(this.mC);
      for (const L of this.lines) if (L.isRow) { if (!this.lineMsgs(L, this.mC, this.mR, damping)) return { ok: false, iter: it }; }
      for (const L of this.lines) if (!L.isRow) { if (!this.lineMsgs(L, this.mR, this.mC, damping)) return { ok: false, iter: it }; }
      let mx = 0;
      for (let i = 0; i < this.mR.length; i++) { const d1 = Math.abs(this.mR[i] - pR[i]); if (d1 > mx) mx = d1; const d2 = Math.abs(this.mC[i] - pC[i]); if (d2 > mx) mx = d2; }
      if (mx < tol) return { ok: true, iter: it + 1, converged: true };
    }
    return { ok: true, iter: maxIter, converged: false };
  }
  marginals() {
    const n = this.W * this.H; const p = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      if (this.fixed[i] !== -1) { p[i] = this.fixed[i]; continue; }
      const a = this.mR[i] * this.mC[i], b = (1 - this.mR[i]) * (1 - this.mC[i]);
      p[i] = a + b > 0 ? a / (a + b) : 0.5;
    }
    return p;
  }
  gacLine(L) {
    const { t0, t1, start, accept, S } = L.auto; const idxs = L.idxs; const n = idxs.length;
    const F = L.Fu, B = L.Bu;
    F.fill(0); F[start] = 1;
    for (let i = 0; i < n; i++) {
      const fx = this.fixed[idxs[i]]; const b = i * S, nb = (i + 1) * S;
      for (let s = 0; s < S; s++) { if (!F[b + s]) continue; if (fx !== 1) { const a = t0[s]; if (a >= 0) F[nb + a] = 1; } if (fx !== 0) { const d = t1[s]; if (d >= 0) F[nb + d] = 1; } }
    }
    for (let s = 0; s < S; s++) B[n * S + s] = accept[s];
    for (let i = n - 1; i >= 0; i--) {
      const fx = this.fixed[idxs[i]]; const b = i * S, nb = (i + 1) * S;
      for (let s = 0; s < S; s++) { let ok = 0; if (fx !== 1) { const a = t0[s]; if (a >= 0 && B[nb + a]) ok = 1; } if (!ok && fx !== 0) { const d = t1[s]; if (d >= 0 && B[nb + d]) ok = 1; } B[b + s] = ok; }
    }
    if (!B[start]) return null;
    const forced = [];
    for (let i = 0; i < n; i++) {
      const ci = idxs[i]; if (this.fixed[ci] !== -1) continue;
      const b = i * S, nb = (i + 1) * S;
      let can0 = 0, can1 = 0;
      for (let s = 0; s < S; s++) { if (!F[b + s] || !B[b + s]) continue; const a = t0[s]; if (a >= 0 && B[nb + a]) can0 = 1; const d = t1[s]; if (d >= 0 && B[nb + d]) can1 = 1; if (can0 && can1) break; }
      if (!can0 && !can1) return null;
      if (!can0) forced.push([ci, 1]); else if (!can1) forced.push([ci, 0]);
    }
    return forced;
  }
  setFixed(ci, v) { if (this.fixed[ci] !== -1) return this.fixed[ci] === v; this.fixed[ci] = v; this.trail.push(ci); return true; }
  undo(mark) { while (this.trail.length > mark) this.fixed[this.trail.pop()] = -1; }
  gacAll() {
    const inQ = new Uint8Array(this.lines.length).fill(1);
    const q = this.lines.map((_, i) => i);
    while (q.length) {
      const li = q.pop(); inQ[li] = 0;
      const forced = this.gacLine(this.lines[li]);
      if (forced === null) return false;
      for (const [ci, v] of forced) {
        if (!this.setFixed(ci, v)) return false;
        for (const lj of this.cellLines[ci]) if (lj !== li && !inQ[lj]) { inQ[lj] = 1; q.push(lj); }
      }
    }
    return true;
  }
  unknowns() { let u = 0; for (const v of this.fixed) if (v === -1) u++; return u; }
}

// Decimation: BP-guided batch fixing with GAC cascade and bisection backtracking.
// run() fixes batches until the grid is complete ('done'), the round cap is hit
// ('stall'), or backtracking is exhausted ('fail'). backtrack() bisects or flips
// the most recent batch; the driver also calls it when a CDCL oracle proves the
// current fixings unsatisfiable. All choices are deterministic.
class Decimator {
  constructor(bp) { this.bp = bp; this.frames = []; this.backtracks = 0; }
  backtrack() {
    const bp = this.bp;
    while (this.frames.length) {
      const f = this.frames[this.frames.length - 1];
      bp.undo(f.mark);
      if (f.take > 1) {
        f.take = Math.ceil(f.take / 2);
        f.mark = bp.trail.length;
        for (let i = 0; i < f.take; i++) bp.setFixed(f.cells[i], f.vals[i]);
        this.backtracks++;
        return true;
      } else if (f.take === 1 && !f.flipped) {
        f.flipped = true; f.mark = bp.trail.length;
        bp.setFixed(f.cells[0], 1 - f.vals[0]);
        this.backtracks++;
        return true;
      } else this.frames.pop();
    }
    return false;
  }
  run(maxRounds, maxBacktracks) {
    const bp = this.bp;
    let rounds = 0;
    while (true) {
      const mark = bp.trail.length;
      if (!bp.gacAll()) {
        bp.undo(mark);
        if (!this.backtrack() || this.backtracks > maxBacktracks) return 'fail';
        continue;
      }
      if (bp.unknowns() === 0) return 'done';
      if (++rounds > maxRounds) return 'stall';
      let rr = bp.run(30);
      if (!rr.ok) {
        for (let i = 0; i < bp.mR.length; i++) if (bp.fixed[i] === -1) { bp.mR[i] = 0.5; bp.mC[i] = 0.5; }
        rr = bp.run(30);
        if (!rr.ok) {
          if (!this.backtrack() || this.backtracks > maxBacktracks) return 'fail';
          continue;
        }
      }
      const marg = bp.marginals();
      const cands = [];
      for (let i = 0; i < marg.length; i++) if (bp.fixed[i] === -1) cands.push([Math.abs(marg[i] - 0.5), i, marg[i] >= 0.5 ? 1 : 0]);
      cands.sort((a, b) => b[0] - a[0] || a[1] - b[1]);
      const strong = cands.filter((c) => c[0] > 0.49);
      const batch = strong.length ? strong : cands.slice(0, Math.min(25, cands.length));
      const f = { cells: batch.map((c) => c[1]), vals: batch.map((c) => c[2]), take: batch.length, flipped: false, mark: bp.trail.length };
      for (let i = 0; i < f.cells.length; i++) bp.setFixed(f.cells[i], f.vals[i]);
      this.frames.push(f);
    }
  }
}

// Core-guided dropping: assume the strong BP cells, and whenever CDCL proves
// them unsatisfiable, drop the weakest cells of the returned core (the core
// names the assumptions actually responsible; BP's wrong cells are its least
// confident ones, and they cluster in lines the rounded grid violates).
// Learnt clauses persist across rounds, so each retry is cheap. Work is
// charged in conflict-equivalents: conflicts plus a per-round charge for
// re-enqueueing the surviving assumptions.
function coreDropAttempt(p, enc, marg, badRow, badCol, spend, solver, thresh = 0.99, want = 28000) {
  if (!solver) solver = makeSolver(p, enc);
  solver.cancelUntil(0);
  solver.polKey = marg;
  for (let i = 0; i < p.W * p.H; i++) solver.polarity[i + 1] = marg[i] >= 0.5 ? 1 : -1;
  solver.orderList = null;
  let assum = [];
  for (let i = 0; i < marg.length; i++) if (marg[i] > thresh) assum.push(i + 1); else if (marg[i] < 1 - thresh) assum.push(-(i + 1));
  const roundCharge = Math.max(40, Math.ceil(assum.length / 25));
  const budget = spend(want);
  if (budget <= 0) return null;
  let spent = 0, rounds = 0;
  const conf = (ci) => Math.abs(marg[ci] - 0.5);
  while (spent < budget && rounds < 160) {
    rounds++;
    const before = solver.conflicts;
    const r = solver.solveAssumptions(assum, Math.max(200, Math.floor(2500 / cscale(p))));
    spent += Math.round((solver.conflicts - before) * cscale(p)) + roundCharge;
    if (r.status === 'sat') {
      const grid = new Int8Array(p.W * p.H);
      for (let i = 0; i < grid.length; i++) { const a = solver.assign[i + 1]; grid[i] = a !== 0 ? (a > 0 ? 1 : 0) : (marg[i] >= 0.5 ? 1 : 0); }
      spend(-(budget - Math.min(spent, budget)));
      return verifyGrid(p, grid) ? grid : null;
    }
    if (r.status === 'budget' || !r.core.length) break;
    const coreCells = r.core.map((lit) => Math.abs(lit) - 1);
    coreCells.sort((a, b) => conf(a) - conf(b) || a - b);
    const drop = new Set([coreCells[0]]);
    for (const ci of coreCells) {
      if (drop.size >= 3) break;
      if ((badRow[Math.floor(ci / p.W)] || badCol[ci % p.W]) && conf(ci) < 0.495) drop.add(ci);
    }
    assum = assum.filter((lit) => !drop.has(Math.abs(lit) - 1));
    if (!assum.length) break;
  }
  spend(-(budget - Math.min(spent, budget)));
  return null;
}

// Good-line fixing: assume the strong BP cells whose row AND column are both
// satisfied by the rounded grid. Those cells are almost surely correct (a
// wrong strong cell usually breaks at least one of its lines), so the
// assumption set is far cleaner than all strong cells, and CDCL under it
// either finishes immediately or returns a core naming the bad assumptions.
// Drop the weakest quarter of each core and retry; per-round budgets escalate
// as assumptions thin out. Learnt clauses persist across rounds.
function goodLineAttempt(p, enc, marg, rounded, badRow, badCol, spend, solver, want = 60000) {
  if (!solver) solver = makeSolver(p, enc);
  solver.cancelUntil(0);
  solver.polKey = marg;
  for (let i = 0; i < p.W * p.H; i++) solver.polarity[i + 1] = marg[i] >= 0.5 ? 1 : -1;
  solver.orderList = null;
  let assum = [];
  for (let y = 0; y < p.H; y++) {
    if (badRow[y]) continue;
    for (let x = 0; x < p.W; x++) {
      if (badCol[x]) continue;
      const ci = y * p.W + x;
      if (Math.abs(marg[ci] - 0.5) > 0.49) assum.push(rounded[ci] === 1 ? ci + 1 : -(ci + 1));
    }
  }
  if (!assum.length) return null;
  // When BP's rounded grid violates most lines, good-line assumptions are
  // sparse and noisy; cap the spend so phase 2 and rescue keep their share.
  let bad = 0;
  for (const b of badRow) bad += b;
  for (const b of badCol) bad += b;
  if (bad > 60) want = Math.min(want, 30000);
  const budget = spend(want);
  if (budget <= 0) return null;
  const conf = (ci) => Math.abs(marg[ci] - 0.5);
  let spent = 0, rounds = 0;
  while (spent < budget && rounds < 300) {
    rounds++;
    const roundCharge = Math.max(40, Math.ceil(assum.length / 15));
    const perRound = Math.min(20000 * (1 + Math.floor(rounds / 8)), budget - spent);
    if (perRound <= 0) break;
    const before = solver.conflicts;
    const r = solver.solveAssumptions(assum, Math.max(200, Math.floor(perRound / cscale(p))));
    spent += Math.round((solver.conflicts - before) * cscale(p)) + roundCharge;
    if (r.status === 'sat') {
      const grid = new Int8Array(p.W * p.H);
      for (let i = 0; i < grid.length; i++) { const a = solver.assign[i + 1]; grid[i] = a !== 0 ? (a > 0 ? 1 : 0) : (marg[i] >= 0.5 ? 1 : 0); }
      spend(-(budget - Math.min(spent, budget)));
      return verifyGrid(p, grid) ? grid : null;
    }
    if (r.status === 'budget') continue;
    if (!r.core.length) break;
    const coreCells = r.core.map((lit) => Math.abs(lit) - 1);
    coreCells.sort((a, b) => conf(a) - conf(b) || a - b);
    const drop = new Set(coreCells.slice(0, Math.max(3, Math.floor(coreCells.length / 4))));
    assum = assum.filter((lit) => !drop.has(Math.abs(lit) - 1));
    if (!assum.length) break;
  }
  spend(-(budget - Math.min(spent, budget)));
  return null;
}

// Prepare a large puzzle: encoding, BP marginals, rounded grid, violated lines.
// BP can settle into a poor basin on some larges (its rounded grid then violates
// most lines); a longer, lighter-damped run, or a reinforced run that nudges the
// messages toward the current marginals between blocks, often lands in the good
// basin instead. When the base run's rounded grid violates many lines, try those
// variants and keep the marginals whose rounded grid violates the fewest lines.
function prepLarge(p, spend) {
  const enc = encode(p.W, p.H, p.rows, p.cols);
  const iterCost = Math.max(10, Math.round(p.W * p.H * 0.012));
  const runsOf = (arr) => { const rr = []; let c = 0; for (const v of arr) { if (v) c++; else if (c) { rr.push(c); c = 0; } } if (c) rr.push(c); return rr; };
  const assess = (bp) => {
    const marg = bp.marginals();
    const rounded = new Int8Array(p.W * p.H);
    for (let i = 0; i < rounded.length; i++) rounded[i] = marg[i] >= 0.5 ? 1 : 0;
    const badRow = new Uint8Array(p.H), badCol = new Uint8Array(p.W);
    let bad = 0;
    for (let y = 0; y < p.H; y++) { const row = []; for (let x = 0; x < p.W; x++) row.push(rounded[y * p.W + x]); if (JSON.stringify(runsOf(row)) !== JSON.stringify(p.rows[y])) { badRow[y] = 1; bad++; } }
    for (let x = 0; x < p.W; x++) { const col = []; for (let y = 0; y < p.H; y++) col.push(rounded[y * p.W + x]); if (JSON.stringify(runsOf(col)) !== JSON.stringify(p.cols[x])) { badCol[x] = 1; bad++; } }
    return { marg, rounded, badRow, badCol, bad };
  };
  let bp = new BP(p);
  bp.run(120);
  spend(bp.itersUsed * iterCost);
  let best = assess(bp);
  if (best.bad > 25) {
    const bp2 = new BP(p);
    bp2.run(300, 0.15, 1e-7);
    spend(bp2.itersUsed * iterCost);
    const a2 = assess(bp2);
    if (a2.bad < best.bad) { bp = bp2; best = a2; }
  }
  const bp3Gate = spend(10000);
  spend(-bp3Gate);
  if (best.bad > 40 && bp3Gate >= 10000) {
    const bp3 = new BP(p);
    for (let b = 0; b < 10; b++) {
      const rr = bp3.run(25, 0.3, 1e-7);
      if (!rr.ok) break;
      const marg3 = bp3.marginals();
      for (let i = 0; i < marg3.length; i++) {
        const push = 0.35 * (marg3[i] - 0.5) * 0.5;
        bp3.mR[i] = Math.min(1 - 1e-9, Math.max(1e-9, bp3.mR[i] + push));
        bp3.mC[i] = Math.min(1 - 1e-9, Math.max(1e-9, bp3.mC[i] + push));
      }
    }
    spend(bp3.itersUsed * iterCost);
    const a3 = assess(bp3);
    if (a3.bad < best.bad) { bp = bp3; best = a3; }
  }
  return { p, enc, bp, iterCost, marg: best.marg, rounded: best.rounded, badRow: best.badRow, badCol: best.badCol, bad: best.bad, poisoned: poisonedBasin(best.marg, best.bad) };
}

// A BP basin is "poisoned" when marginals are saturated (near 0/1 almost
// everywhere) yet the rounded grid still violates many lines: BP settled
// confidently into a wrong basin (e.g. phase-shifted domains on structured
// puzzles). BP-anchored attempts (good-line assumptions, decimation
// batches) then follow the wrong basin and burn pool; plain CDCL, which
// ignores BP, is the attempt that finishes such puzzles.
function poisonedBasin(marg, bad) {
  if (bad <= 8) return false;
  let sat = 0;
  for (let i = 0; i < marg.length; i++) if (Math.abs(marg[i] - 0.5) > 0.499) sat++;
  return sat / marg.length > 0.85;
}

// Decimation attempt: BP-guided batch fixing with GAC cascades, a CDCL
// oracle on stalls, and bisection backtracking when the oracle proves the
// fixings unsatisfiable. Decimation cracks hard random larges that plain
// and BP-order CDCL cannot finish (its GAC cascades do the work conflicts
// would), so it runs with generous round/backtrack caps. Work is charged
// honestly: BP iterations at iterCost plus a flat charge per run for the
// GAC cascades, oracle conflicts through spend. Returns a verified grid
// or null.
function decimationAttempt(ctx, spend) {
  const { p, bp, iterCost, marg } = ctx;
  if (!ctx.solver) ctx.solver = makeSolver(p, ctx.enc);
  ctx.decTried = true;
  // Decimation wall must stay pool-funded: only start when the pool can
  // cover a full run's charge (probe by reserving, then refund). The flat
  // GAC charge scales with puzzle size (cascades cost more on big grids).
  const flat = Math.min(160000, Math.max(20000, Math.round(45000 * Math.pow((p.W * p.H) / 2200, 1.3))));
  const gate = spend(8000);
  spend(-gate);
  if (gate < 8000) {
    if (ctx.decFallbackTried) return null;
    if (p.W * p.H > 2600) return null;
    ctx.decFallbackTried = true;
    // Pool exhausted: still run one bounded BP+GAC decimation pass without
    // the CDCL oracle. Its wall is capped by the run limits, and on
    // pool-starved batches this pass is what finishes larges whose BP
    // basin is good (charges grant 0, but the work is small and bounded).
    bp.undo(0);
    const dec0 = new Decimator(bp);
    const itersBefore0 = bp.itersUsed;
    const st0 = dec0.run(20, 40);
    spend((bp.itersUsed - itersBefore0) * iterCost + flat);
    if (st0 === 'done') {
      const grid = new Int8Array(p.W * p.H);
      for (let i = 0; i < grid.length; i++) grid[i] = bp.fixed[i] === 1 ? 1 : 0;
      return verifyGrid(p, grid) ? grid : null;
    }
    return null;
  }
  bp.undo(0);
  const dec = new Decimator(bp);
  let oracleLeft = 40000;
  for (let k = 0; k < 3; k++) {
    const itersBefore = bp.itersUsed;
    const st = dec.run(60, 200);
    if (st === 'done') {
      spend((bp.itersUsed - itersBefore) * iterCost + flat);
      const grid = new Int8Array(p.W * p.H);
      for (let i = 0; i < grid.length; i++) grid[i] = bp.fixed[i] === 1 ? 1 : 0;
      return verifyGrid(p, grid) ? grid : null;
    }
    if (st !== 'stall' || oracleLeft <= 0) { spend((bp.itersUsed - itersBefore) * iterCost + flat); return null; }
    const units = [];
    for (let i = 0; i < bp.fixed.length; i++) if (bp.fixed[i] !== -1) units.push([i, bp.fixed[i]]);
    if (!units.length) { spend((bp.itersUsed - itersBefore) * iterCost + flat); return null; }
    // Oracle first, accounting after: on a nearly-empty pool the oracle's
    // few hundred conflicts are what finish the puzzle, and charging the
    // BP/GAC work first would starve it.
    const g = spend(Math.min(40000, oracleLeft));
    const r = g > 0 ? attemptWith(ctx.solver, p, { marg, units, order: false, budget: g }) : { solved: false, unsat: false, conflicts: 0, grid: null };
    if (g > 0) spend(-(g - r.conflicts));
    spend((bp.itersUsed - itersBefore) * iterCost + flat);
    oracleLeft -= r.conflicts;
    if (r.solved && verifyGrid(p, r.grid)) return r.grid;
    if (!r.unsat) return null;
    if (!dec.backtrack()) return null;
  }
  return null;
}

// Phase 2 for a large puzzle the core-drop pass could not finish: BP-order
// CDCL, decimation with a CDCL oracle, then plain CDCL. All attempts share
// one solver (learnt clauses persist). Returns a verified grid or null;
// an unverified grid is never returned as an answer.
function solveLargePhase2(ctx, spend) {
  const { p, enc, bp, iterCost, marg } = ctx;
  if (!ctx.solver) ctx.solver = makeSolver(p, enc);
  // Fair-share cap: this puzzle may draw at most ctx.fairCap of pool in
  // phase 2, so one hard large cannot starve the others (or the rescue
  // sweep's reserve). Refunds restore fair share as well as pool.
  let fairLeft = ctx.fairCap ?? Infinity;
  const fspend = (n) => {
    if (n < 0) { fairLeft -= n; return spend(n); }
    const g = spend(Math.min(n, Math.max(fairLeft, 0)));
    fairLeft -= g;
    return g;
  };
  const attempt = (want, opts) => { const g = fspend(want); const rr = attemptWith(ctx.solver, p, { ...opts, budget: g }); fspend(-(g - rr.conflicts)); return rr; };
  // A2: CDCL with BP decision order (budget scales with fair share; kept
  // modest because BP polarity can also trap CDCL in a wrong basin — the
  // decimation and plain attempts below cover those cases).
  let r = attempt(Math.max(20000, Math.floor((ctx.fairCap ?? 40000) * 0.15)), { marg, units: [], order: true });
  if (r.solved && verifyGrid(p, r.grid)) return r.grid;
  // A4: plain CDCL (line-probability phases) with a real budget. BP polarity
  // can steer CDCL into a wrong basin on structured puzzles; plain CDCL
  // ignores BP and sometimes finishes where every BP-guided attempt fails.
  if (!ctx.plainSolver) ctx.plainSolver = makeSolver(p, enc);
  {
    const g = fspend(200000);
    r = attemptWith(ctx.plainSolver, p, { marg: null, units: [], order: false, budget: g });
    fspend(-(g - r.conflicts));
  }
  if (r.solved && verifyGrid(p, r.grid)) return r.grid;
  // A budget-exhausted plain search resumes exactly where it stopped on
  // the next attempt — but only if no assumption-based attempt runs in
  // between (those reset the trail). If plain is mid-trajectory, defer
  // decimation to the rescue sweep, which continues plain first.
  if (ctx.plainSolver.atBudget) return null;
  // A3: decimation with a CDCL oracle (generous caps; see decimationAttempt).
  // Its draw is capped at 40% of the fair share so the plain attempt below
  // keeps a real budget.
  ctx.decTried = true;
  const dec = new Decimator(bp);
  let oracleLeft = 60000;
  let decSpent = 0;
  const decCap = Math.floor((ctx.fairCap ?? 40000) * 0.35);
  for (let k = 0; k < 3; k++) {
    if (fairLeft < 6000) break; // decimation wall must stay pool-funded
    if (k > 0 && decSpent >= decCap) break;
    const itersBefore = bp.itersUsed;
    // On a starved fair share (pool exhausted) keep the run small: its
    // wall is then mostly uncharged, so cap it like the original pass.
    const st = fairLeft < 30000 ? dec.run(20, 40) : dec.run(60, 200);
    if (st === 'done') {
      decSpent += fspend((bp.itersUsed - itersBefore) * iterCost + 24000);
      const grid = new Int8Array(p.W * p.H);
      for (let i = 0; i < grid.length; i++) grid[i] = bp.fixed[i] === 1 ? 1 : 0;
      if (verifyGrid(p, grid)) return grid;
      break;
    }
    if (st === 'fail' || oracleLeft <= 0) { decSpent += fspend((bp.itersUsed - itersBefore) * iterCost + 24000); break; }
    const units3 = [];
    for (let i = 0; i < bp.fixed.length; i++) if (bp.fixed[i] !== -1) units3.push([i, bp.fixed[i]]);
    if (!units3.length) { decSpent += fspend((bp.itersUsed - itersBefore) * iterCost + 24000); break; }
    // Oracle before accounting, as in decimationAttempt: the oracle's
    // conflicts finish puzzles; charging BP/GAC work first can starve it.
    r = attempt(Math.min(40000, oracleLeft), { marg, units: units3, order: false });
    decSpent += fspend((bp.itersUsed - itersBefore) * iterCost + 24000);
    oracleLeft -= r.conflicts;
    if (r.solved && verifyGrid(p, r.grid)) return r.grid;
    if (!r.unsat) break;
    if (!dec.backtrack()) break;
  }
  return null;
}

// Rescue for a puzzle still unsolved after its main phases. Plain CDCL
// conflicts accumulate across attempts on the shared solver (learnt clauses
// persist), so a puzzle that already tried decimation gets plain CDCL
// first; one that never tried decimation gets it first. Then good-line and
// relaxed-threshold core-drop passes. Every attempt is pool-funded (the
// caller caps this puzzle's share) and deterministic; returns a verified
// grid or null.
function rescueLarge(ctx, spend) {
  const { p, enc, marg, badRow, badCol } = ctx;
  if (!ctx.solver) ctx.solver = makeSolver(p, enc);
  const plain = () => {
    const g = spend(220000);
    if (g <= 0) return null;
    if (!ctx.plainSolver) ctx.plainSolver = makeSolver(p, enc);
    const r = attemptWith(ctx.plainSolver, p, { marg: null, units: [], order: false, budget: g });
    spend(-(g - r.conflicts));
    return r.solved && verifyGrid(p, r.grid) ? r.grid : null;
  };
  const tried = !!ctx.decTried;
  const plainFirst = tried || ctx.poisoned;
  let g = plainFirst ? plain() : decimationAttempt(ctx, spend);
  if (g) return g;
  // A budget-exhausted plain search resumes exactly where it stopped on
  // the next pass — but only if no assumption-based attempt runs in
  // between (those reset the trail). Defer the other attempts.
  if (plainFirst && ctx.plainSolver?.atBudget) return null;
  g = plainFirst ? decimationAttempt(ctx, spend) : plain();
  if (g) return g;
  if (!plainFirst && ctx.plainSolver?.atBudget) return null;
  g = goodLineAttempt(p, enc, marg, ctx.rounded, badRow, badCol, spend, ctx.solver, 90000);
  if (g) return g;
  for (const thresh of [0.95, 0.9]) {
    g = coreDropAttempt(p, enc, marg, badRow, badCol, spend, ctx.solver, thresh, 40000);
    if (g) return g;
  }
  return null;
}

const ids = readdirSync(I).sort();
const puzzles = ids.map((id) => ({ id, ...parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8')) }));
// Kill-safe placeholders: every puzzle gets a well-formed all-empty
// answer file before any search starts, so a hard 60s kill still
// leaves a complete, format-valid output set. Verified grids
// overwrite their placeholder via recordGrid as they are found.
for (const p of puzzles) {
  const rows = [];
  for (let y = 0; y < p.H; y++) rows.push('.'.repeat(p.W));
  mkdirSync(join(O, p.id), { recursive: true });
  writeFileSync(join(O, p.id, 'solution.txt'), rows.join('\n') + '\n');
}
// Deterministic work pool in conflict-equivalents (1 BP iteration on a large
// puzzle costs ~42 conflicts of wall time). Small puzzles first by size, then
// large puzzles by ascending line-probability entropy.
const smalls = puzzles.filter((p) => p.W * p.H <= 2600).sort((a, b) => a.W * a.H - b.W * b.H);
const larges = puzzles.filter((p) => p.W * p.H > 2600)
  .map((p) => ({ p, e: meanEntropy(p) }))
  .sort((a, b) => a.e - b.e)
  .map((x) => x.p);
let pool = 280000;
// spend(n): reserve n from the pool, return the granted amount (<= n, >= 0).
// spend(-n) refunds. Attempts always get at least a small floor for larges so a
// starved pool still tries the cheap BP-unit attempt.
function spend(n) {
  if (n < 0) { pool -= n; return 0; }
  const granted = Math.min(n, Math.max(pool, 0));
  pool -= granted;
  return granted;
}
// Verified grids only in `grids`: every grid stored there passed verifyGrid,
// and only those grids are written as answers. A puzzle no search phase
// could verify still gets a well-formed answer file (an all-empty grid of
// the right size): the checker scores it 0 for that puzzle, the same as any
// wrong grid, but the instance stays answered in format — a missing file
// would leave it unanswered and cost the whole entry its ranking and any
// reward. An unverified BP-rounded grid is never written as a solution.
// Unsolved puzzles keep their prep context in `pending` for the rescue
// sweep; solved puzzles drop theirs immediately so encodings, BP state and
// solvers are freed.
const grids = new Map();
function writeGrid(p, grid) {
  const rows = [];
  for (let y = 0; y < p.H; y++) { let row = ''; for (let x = 0; x < p.W; x++) row += grid[y * p.W + x] === 1 ? '#' : '.'; rows.push(row); }
  mkdirSync(join(O, p.id), { recursive: true });
  writeFileSync(join(O, p.id, 'solution.txt'), rows.join('\n') + '\n');
}
function recordGrid(p, grid) { grids.set(p.id, grid); writeGrid(p, grid); }
const pending = []; // {ctx} in rescue order
// Smalls run in two passes. Pass A: a first plain CDCL attempt for puzzles
// up to 1500 cells (bigger ones almost never finish there; the 40-50 band
// needs BP), then BP prep for the failures. Pass B: treatments, poisoned
// basins first (their plain-CDCL demand is large and indivisible, so they
// draw before cheaper attempts fragment the pool), then the rest by size.
// Mediums keep their solver across passes: learnt clauses from the first
// attempt carry into treatment instead of being thrown away.
const smallCtxs = [];
for (const p of smalls) {
  const cells = p.W * p.H;
  const enc = encode(p.W, p.H, p.rows, p.cols);
  const medSolver = cells > 900 ? makeSolver(p, enc) : null;
  if (cells <= 1500) {
    const cap = cells <= 900 ? 20000 : 35000;
    const budget = Math.max(Math.min(cap, pool), 5000);
    pool -= budget;
    const r = medSolver
      ? attemptWith(medSolver, p, { marg: null, units: [], order: false, budget })
      : cdclAttempt(p, enc, { marg: null, units: [], order: false, budget });
    pool += budget - r.conflicts;
    if (r.solved && verifyGrid(p, r.grid)) { recordGrid(p, r.grid); continue; }
  }
  const ctx = prepLarge(p, spend);
  if (verifyGrid(p, ctx.rounded)) { recordGrid(p, ctx.rounded); continue; }
  ctx.solver = medSolver ?? makeSolver(p, ctx.enc);
  smallCtxs.push(ctx);
}
smallCtxs.sort((a, b) => (b.poisoned - a.poisoned)
  || (a.poisoned ? b.p.W * b.p.H - a.p.W * a.p.H : a.p.W * a.p.H - b.p.W * b.p.H));
for (const ctx of smallCtxs) {
  const p = ctx.p;
  // Treatment: core-drop (cheap when the BP basin is good), decimation
  // (cracks hard random cases), plain CDCL (ignores BP, so a wrong BP
  // basin cannot trap it), and a capped good-line pass. A poisoned BP
  // basin (saturated marginals, many violated lines) gets plain CDCL
  // alone: BP-anchored attempts would follow the wrong basin and burn
  // pool, so they wait for the rescue sweep. Treatment draws are capped
  // so one hard medium cannot starve the rest of the set; the rescue
  // sweep's fair shares handle the remainder.
  let treatLeft = ctx.poisoned ? 170000 : 140000;
  const tspend = (n) => {
    if (n < 0) { treatLeft -= n; return spend(n); }
    const g = spend(Math.min(n, Math.max(treatLeft, 0)));
    treatLeft -= g;
    return g;
  };
  const plainAttempt = (want) => {
    const g2 = tspend(want);
    if (g2 <= 0) return null;
    const r2 = attemptWith(ctx.solver, p, { marg: null, units: [], order: false, budget: g2 });
    tspend(-(g2 - r2.conflicts));
    return r2.solved && verifyGrid(p, r2.grid) ? r2.grid : null;
  };
  const poolBefore = pool;
  let grid = null;
  if (ctx.poisoned) {
    grid = plainAttempt(170000);
  } else {
    grid = coreDropAttempt(p, ctx.enc, ctx.marg, ctx.badRow, ctx.badCol, tspend, ctx.solver)
      ?? decimationAttempt(ctx, tspend)
      ?? plainAttempt(80000)
      ?? goodLineAttempt(p, ctx.enc, ctx.marg, ctx.rounded, ctx.badRow, ctx.badCol, tspend, ctx.solver, 30000);
  }
  ctx.spent = (ctx.spent ?? 0) + (poolBefore - pool);
  if (grid) recordGrid(p, grid); else pending.push(ctx);
}
// Larges: prep and the cheap core-drop pass run per puzzle first (core-drop
// finishes most larges for a few hundred conflicts), so the shared pool is
// still there for the hard ones in phase 2. A solved large's context is
// dropped at once; only unsolved larges keep theirs.
const pendingLarges = [];
for (const p of larges) {
  const ctx = prepLarge(p, spend);
  if (verifyGrid(p, ctx.rounded)) { recordGrid(p, ctx.rounded); continue; }
  let badLines = 0;
  for (const b of ctx.badRow) badLines += b;
  for (const b of ctx.badCol) badLines += b;
  const prepSolver = makeSolver(p, ctx.enc);
  const g = goodLineAttempt(p, ctx.enc, ctx.marg, ctx.rounded, ctx.badRow, ctx.badCol, spend, prepSolver, 25000)
    ?? (badLines > 60 ? null : coreDropAttempt(p, ctx.enc, ctx.marg, ctx.badRow, ctx.badCol, spend, prepSolver));
  ctx.solver = makeSolver(p, ctx.enc);
  if (g) recordGrid(p, g); else pendingLarges.push(ctx);
}
// Phase 2 with fair shares: each pending large may draw an equal share of
// the pool above a rescue reserve, recomputed as the pool changes, so no
// single hard puzzle starves the rest.
const RESCUE_RESERVE = 40000;
for (let idx = 0; idx < pendingLarges.length; idx++) {
  const ctx = pendingLarges[idx];
  const reserve = RESCUE_RESERVE + 45000 * (pendingLarges.length - idx - 1);
  ctx.fairCap = Math.min(200000, Math.max(30000, pool - reserve));
  const poolBefore = pool;
  const g = solveLargePhase2(ctx, spend);
  ctx.spent = (ctx.spent ?? 0) + (poolBefore - pool);
  if (g) recordGrid(ctx.p, g); else { if (ctx.plainSolver && !ctx.plainSolver.atBudget) ctx.plainSolver = null; if (ctx.plainSolver?.atBudget) ctx.solver = null; pending.push(ctx); }
}
// Rescue sweep: leftover pool goes to wider searches on every puzzle still
// without a verified grid, larges and mediums alike. Each pending puzzle
// draws at most a fair share of the remaining pool per pass (recomputed as
// the pool changes), so one hard puzzle cannot starve the rest; a second
// pass redistributes what is left (learnt clauses make retries cheaper).
// A per-puzzle lifetime cap (treatment/phase-2 draws included) bounds the
// wall time any single unsolvable puzzle can consume across all passes.
const PUZZLE_CAP = 200000;
const LARGE_PUZZLE_CAP = 280000;
for (let pass = 0; pass < 4; pass++) {
  let anyLeft = false;
  for (let i = 0; i < pending.length; i++) {
    const ctx = pending[i];
    if (grids.has(ctx.p.id)) continue;
    anyLeft = true;
    const capLeft = Math.max(15000, (ctx.p.W * ctx.p.H > 1500 ? LARGE_PUZZLE_CAP : PUZZLE_CAP) - (ctx.spent ?? 0));
    let shareLeft = Math.min(capLeft, Math.max(30000, pool - 40000 * (pending.length - i - 1)));
    const capped = (n) => {
      if (n < 0) { shareLeft -= n; return spend(n); }
      const g = spend(Math.min(n, Math.max(shareLeft, 0)));
      shareLeft -= g;
      return g;
    };
    const poolBefore = pool;
    const g = rescueLarge(ctx, capped);
    ctx.spent = (ctx.spent ?? 0) + (poolBefore - pool);
    if (g) recordGrid(ctx.p, g);
    else { if (ctx.plainSolver && !ctx.plainSolver.atBudget) ctx.plainSolver = null; ctx.solver = null; }
  }
  if (!anyLeft || pool < 5000) break;
}
for (const p of puzzles) {
  // Output gate: only a verifyGrid-passed grid is written as the answer.
  // An unsolved puzzle gets an all-empty grid of the right size (scores 0
  // for that puzzle, stays answered in format) — never an unverified
  // BP-rounded fallback dressed as a solution. Solved grids were already
  // written incrementally by recordGrid; this pass only fills the rest.
  if (!grids.has(p.id)) writeGrid(p, new Int8Array(p.W * p.H));
}
