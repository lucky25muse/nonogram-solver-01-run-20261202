// Nonogram solver: run-start SAT encoding + CDCL (binary implications, watched literals, VMTF
// branching, 1UIP learning with Glucose-style minimization, LBD restarts), plus belief
// propagation on the row/column factor graph for large puzzles. Planted random grids at
// ~0.5 density leave line solving almost nothing to fix, but BP marginals recover the
// planted grid almost everywhere; larges are solved by a deterministic portfolio
// under one work pool measured in conflict-equivalents: first a core-guided pass
// that assumes the strong BP cells and drops the weakest cells of each unsat core
// (learnt clauses persist, so most larges finish for a few hundred conflicts),
// then, for the larges still open, BP-order CDCL, BP decimation with a GAC
// cascade and CDCL oracle, and plain CDCL. Any grid satisfying every clue scores.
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
  const clauses = [];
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
  return { clauses, nVars: top, decidable };
}

// ---------- CDCL (clause pool, binary implication lists, watched literals, VSIDS, 1UIP, LBD restarts) ----------
class Solver {
  constructor(nVars, decidable) {
    this.n = nVars;
    this.decidable = decidable;
    this.pool = new Int32Array(1 << 21);
    this.poolLen = 0;
    this.allClauses = []; // offsets of len>=2 clauses
    // Watch lists: per-literal Int32Array stacks with manual lengths (append order
    // matches plain arrays, so propagation order is unchanged).
    this.watchData = new Array(2 * (nVars + 1));
    this.watchLen = new Int32Array(2 * (nVars + 1));
    // Binary implications: flat append-order linked lists over typed arrays.
    this.implHead = new Int32Array(2 * (nVars + 1)).fill(-1);
    this.implTail = new Int32Array(2 * (nVars + 1)).fill(-1);
    this.implNext = new Int32Array(1 << 20);
    this.implLit = new Int32Array(1 << 20);
    this.implOff = new Int32Array(1 << 20);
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
    this.learntClauses = [];
    this.learntBuf = [];
    this.minStack = [];
    this.minToclear = [];
    this.minOrig = [];
    this.analyzeOut = { learnt: null, bt: 0, lbd: 0 };
  }
  litIdx(l) { return l > 0 ? 2 * l : -2 * l + 1; }
  val(l) { const a = this.assign[l > 0 ? l : -l]; return l > 0 ? a : -a; }
  pushWatch(idx, off) {
    let data = this.watchData[idx];
    const len = this.watchLen[idx];
    if (!data) { data = new Int32Array(4); this.watchData[idx] = data; }
    if (len === data.length) {
      const nd = new Int32Array(len * 2);
      nd.set(data);
      this.watchData[idx] = nd;
      data = nd;
    }
    data[len] = off;
    this.watchLen[idx] = len + 1;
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
    this.allClauses.push(off);
    if (learnt) this.learntClauses.push(off);
    if (lits.length === 2) {
      this.pushImpl(this.litIdx(-lits[0]), lits[1], off);
      this.pushImpl(this.litIdx(-lits[1]), lits[0], off);
    } else {
      this.pushWatch(this.litIdx(-lits[0]), off);
      this.pushWatch(this.litIdx(-lits[1]), off);
    }
    return off;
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
      const ws = this.watchData[pIdx];
      if (!ws) continue;
      const wsLen = this.watchLen[pIdx];
      let i = 0, j = 0;
      while (i < wsLen) {
        const off = ws[i];
        const len = pool[off];
        if (len === 0) { i++; continue; }
        let w0 = pool[off + 2], w1 = pool[off + 3];
        if (w0 === -p) { pool[off + 2] = w1; pool[off + 3] = -p; w0 = w1; w1 = -p; }
        if (w1 !== -p) { ws[j++] = off; i++; continue; }
        const a0 = assign[w0 > 0 ? w0 : -w0];
        if ((w0 > 0 ? a0 : -a0) === 1) { ws[j++] = off; i++; continue; }
        let found = false;
        for (let k = 2; k < len; k++) {
          const lk = pool[off + 2 + k];
          const ak = assign[lk > 0 ? lk : -lk];
          if ((lk > 0 ? ak : -ak) !== -1) {
            pool[off + 3] = lk; pool[off + 2 + k] = w1;
            this.pushWatch(lk > 0 ? 2 * lk + 1 : -2 * lk, off);
            found = true; break;
          }
        }
        if (found) { i++; continue; }
        ws[j++] = off; i++;
        if ((w0 > 0 ? a0 : -a0) === -1) {
          while (i < wsLen) ws[j++] = ws[i++];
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
  qInit() {
    let prev = -1;
    const push = (v) => { this.qPrev[v] = -1; this.qNext[v] = prev; if (prev >= 0) this.qPrev[prev] = v; else this.qTail = v; prev = v; };
    if (this.orderList) {
      const inList = new Uint8Array(this.n + 1);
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
    if (learnt.length > 1) {
      let abstractLevels = 0;
      for (let i = 1; i < learnt.length; i++) abstractLevels |= 1 << (this.level[Math.abs(learnt[i])] & 31);
      this.seen[Math.abs(learnt[0])] = 1;
      const toclear = this.minToclear;
      toclear.length = 0;
      const stack = this.minStack;
      const redundant = (p0) => {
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
      };
      const origVars = this.minOrig;
      origVars.length = 0;
      for (let i = 0; i < learnt.length; i++) origVars.push(Math.abs(learnt[i]));
      let w = 1;
      for (let i = 1; i < learnt.length; i++) {
        const lit = learnt[i];
        if (this.reason[Math.abs(lit)] < 0 || !redundant(lit)) learnt[w++] = lit;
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
    const buckets = new Array(256);
    let alive = 0;
    for (const off of this.learntClauses) {
      if (pool[off] === 0) continue;
      const lbd = pool[off + 1] & 255;
      (buckets[lbd] ??= []).push(off);
      alive++;
    }
    let slots = Math.floor(alive / 2);
    for (let lbd = 255; lbd >= 0 && slots > 0; lbd--) {
      const b = buckets[lbd];
      if (!b) continue;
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
    this.learntClauses = this.learntClauses.filter((off) => pool[off] > 0);
    if (this.deleted > 4000) {
      // rebuild watch lists without deleted clauses
      this.watchLen.fill(0);
      for (const off of this.allClauses) {
        if (pool[off] >= 3) {
          this.pushWatch(this.litIdx(-pool[off + 2]), off);
          this.pushWatch(this.litIdx(-pool[off + 3]), off);
        }
      }
      this.deleted = 0;
    }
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
    this.cancelUntil(0);
    this.qInit();
    const assumptionOf = new Map();
    for (const lit of assumptions) assumptionOf.set(Math.abs(lit), lit);
    const startConflicts = this.conflicts;
    let sinceReduce = 0;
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
  solve(conflictBudget) {
    if (!this.ok) return false;
    this.qInit();
    if (this.propagate() !== -1) return false;
    let sinceReduce = 0;
    let restarts = 0;
    while (this.conflicts < conflictBudget) {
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
      } else {
        const v = this.qPick();
        if (v < 0) return true;
        this.trailLim.push(this.trail.length);
        this.enqueue(this.polarity[v] > 0 ? v : -v, -1);
      }
    }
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
function probGrid(p) {
  const rp = p.rows.map((c) => lineProbs(c, p.W));
  const cp = p.cols.map((c) => lineProbs(c, p.H));
  const g = new Int8Array(p.W * p.H);
  for (let y = 0; y < p.H; y++) for (let x = 0; x < p.W; x++) g[y * p.W + x] = (rp[y][x] + cp[x][y]) / 2 >= 0.5 ? 1 : 0;
  return g;
}
function verifyGrid(p, grid) {
  const runsOf = (arr) => { const r = []; let c = 0; for (const v of arr) { if (v) c++; else if (c) { r.push(c); c = 0; } } if (c) r.push(c); return r; };
  for (let y = 0; y < p.H; y++) { const row = []; for (let x = 0; x < p.W; x++) row.push(grid[y * p.W + x]); if (JSON.stringify(runsOf(row)) !== JSON.stringify(p.rows[y])) return false; }
  for (let x = 0; x < p.W; x++) { const col = []; for (let y = 0; y < p.H; y++) col.push(grid[y * p.W + x]); if (JSON.stringify(runsOf(col)) !== JSON.stringify(p.cols[x])) return false; }
  return true;
}
// One CDCL attempt. opts: {marg (BP marginals or null), units [[ci,v]...], order (bool), budget}
function cdclAttempt(p, enc, opts) {
  const dec = new Uint8Array(enc.nVars + 1);
  for (let v = 1; v <= p.W * p.H; v++) dec[v] = 1;
  for (const v of enc.decidable) dec[v] = 1;
  const solver = new Solver(enc.nVars, dec);
  if (opts.marg) {
    for (let i = 0; i < p.W * p.H; i++) solver.polarity[i + 1] = opts.marg[i] >= 0.5 ? 1 : -1;
    if (opts.order) {
      solver.orderList = Array.from({ length: p.W * p.H }, (_, i) => i + 1)
        .sort((a, b) => Math.abs(opts.marg[b - 1] - 0.5) - Math.abs(opts.marg[a - 1] - 0.5) || a - b);
    }
  } else {
    const rp = p.rows.map((c) => lineProbs(c, p.W));
    const cp = p.cols.map((c) => lineProbs(c, p.H));
    for (let y = 0; y < p.H; y++) for (let x = 0; x < p.W; x++) solver.polarity[y * p.W + x + 1] = (rp[y][x] + cp[x][y]) / 2 >= 0.5 ? 1 : -1;
  }
  for (const [ci, v] of opts.units) solver.addClause([v === 1 ? ci + 1 : -(ci + 1)]);
  for (const c of enc.clauses) solver.addClause(c);
  const res = solver.solve(opts.budget);
  const grid = new Int8Array(p.W * p.H);
  for (let i = 0; i < grid.length; i++) {
    const a = solver.assign[i + 1];
    grid[i] = a !== 0 ? (a > 0 ? 1 : 0) : (opts.marg ? (opts.marg[i] >= 0.5 ? 1 : 0) : 0);
  }
  return { solved: res === true, unsat: res === false, grid, conflicts: solver.conflicts };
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
      const pR = Float64Array.from(this.mR), pC = Float64Array.from(this.mC);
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
function coreDropAttempt(p, enc, marg, badRow, badCol, spend) {
  const dec = new Uint8Array(enc.nVars + 1);
  for (let v = 1; v <= p.W * p.H; v++) dec[v] = 1;
  for (const v of enc.decidable) dec[v] = 1;
  const solver = new Solver(enc.nVars, dec);
  for (let i = 0; i < p.W * p.H; i++) solver.polarity[i + 1] = marg[i] >= 0.5 ? 1 : -1;
  for (const c of enc.clauses) solver.addClause(c);
  let assum = [];
  for (let i = 0; i < marg.length; i++) if (marg[i] > 0.99) assum.push(i + 1); else if (marg[i] < 0.01) assum.push(-(i + 1));
  const roundCharge = Math.max(40, Math.ceil(assum.length / 25));
  const budget = spend(28000);
  if (budget <= 0) return null;
  let spent = 0, rounds = 0;
  const conf = (ci) => Math.abs(marg[ci] - 0.5);
  while (spent < budget && rounds < 160) {
    rounds++;
    const before = solver.conflicts;
    const r = solver.solveAssumptions(assum, 2500);
    spent += (solver.conflicts - before) + roundCharge;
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

// Prepare a large puzzle: encoding, BP marginals, rounded grid, violated lines.
// BP can settle into a poor basin on some larges (its rounded grid then violates
// most lines); a longer, lighter-damped run, or a reinforced run that nudges the
// messages toward the current marginals between blocks, often lands in the good
// basin instead. When the base run's rounded grid violates many lines, try those
// variants and keep the marginals whose rounded grid violates the fewest lines.
function prepLarge(p, spend) {
  const enc = encode(p.W, p.H, p.rows, p.cols);
  const iterCost = Math.max(10, Math.round(p.W * p.H * 0.0065));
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
  if (best.bad > 40) {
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
  return { p, enc, bp, iterCost, marg: best.marg, rounded: best.rounded, badRow: best.badRow, badCol: best.badCol };
}

// Phase 2 for a large puzzle the core-drop pass could not finish: BP-order
// CDCL, decimation with a CDCL oracle, then plain CDCL.
function solveLargePhase2(ctx, spend) {
  const { p, enc, bp, iterCost, marg, rounded } = ctx;
  const attempt = (want, opts) => { const g = spend(want); const rr = cdclAttempt(p, enc, { ...opts, budget: g }); spend(-(g - rr.conflicts)); return rr; };
  // A2: CDCL with BP decision order.
  let r = attempt(40000, { marg, units: [], order: true });
  if (r.solved && verifyGrid(p, r.grid)) return r.grid;
  // A3: decimation with a CDCL oracle: when the decimated fixings prove
  // unsatisfiable, bisect the last batch and continue. Decimation's GAC
  // cascades cost real time beyond its BP iterations, so each run is charged
  // a flat work amount on top of the iterations it used.
  const dec = new Decimator(bp);
  let oracleLeft = 40000;
  for (let k = 0; k < 3; k++) {
    const itersBefore = bp.itersUsed;
    const st = dec.run(20, 40);
    spend((bp.itersUsed - itersBefore) * iterCost + 12000);
    if (st === 'done') {
      const grid = new Int8Array(p.W * p.H);
      for (let i = 0; i < grid.length; i++) grid[i] = bp.fixed[i] === 1 ? 1 : 0;
      if (verifyGrid(p, grid)) return grid;
      break;
    }
    if (st === 'fail' || oracleLeft <= 0) break;
    const units3 = [];
    for (let i = 0; i < bp.fixed.length; i++) if (bp.fixed[i] !== -1) units3.push([i, bp.fixed[i]]);
    if (!units3.length) break;
    r = attempt(Math.min(30000, oracleLeft), { marg, units: units3, order: false });
    oracleLeft -= r.conflicts;
    if (r.solved && verifyGrid(p, r.grid)) return r.grid;
    if (!r.unsat) break;
    if (!dec.backtrack()) break;
  }
  // A4: plain CDCL (line-probability phases) as last resort.
  r = attempt(55000, { marg: null, units: [], order: false });
  if (r.solved && verifyGrid(p, r.grid)) return r.grid;
  return rounded;
}

const ids = readdirSync(I).sort();
const puzzles = ids.map((id) => ({ id, ...parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8')) }));
// Deterministic work pool in conflict-equivalents (1 BP iteration on a large
// puzzle costs ~42 conflicts of wall time). Small puzzles first by size, then
// large puzzles by ascending line-probability entropy.
const smalls = puzzles.filter((p) => p.W * p.H <= 2600).sort((a, b) => a.W * a.H - b.W * b.H);
const larges = puzzles.filter((p) => p.W * p.H > 2600)
  .map((p) => ({ p, e: meanEntropy(p) }))
  .sort((a, b) => a.e - b.e)
  .map((x) => x.p);
let pool = 175000;
// spend(n): reserve n from the pool, return the granted amount (<= n, >= 0).
// spend(-n) refunds. Attempts always get at least a small floor for larges so a
// starved pool still tries the cheap BP-unit attempt.
function spend(n) {
  if (n < 0) { pool -= n; return 0; }
  const granted = Math.min(n, Math.max(pool, 0));
  pool -= granted;
  return granted;
}
for (const p of smalls) {
  const cells = p.W * p.H;
  const cap = cells <= 900 ? 20000 : 35000;
  const budget = Math.max(Math.min(cap, pool), 5000);
  pool -= budget;
  const enc = encode(p.W, p.H, p.rows, p.cols);
  const r = cdclAttempt(p, enc, { marg: null, units: [], order: false, budget });
  pool += budget - r.conflicts;
  let grid = r.solved && verifyGrid(p, r.grid) ? r.grid : null;
  if (!grid) {
    // A medium puzzle plain CDCL could not finish gets the large-puzzle
    // treatment: BP marginals, the core-drop pass, then BP-order CDCL.
    const ctx = prepLarge(p, spend);
    grid = verifyGrid(p, ctx.rounded) ? ctx.rounded
      : coreDropAttempt(p, ctx.enc, ctx.marg, ctx.badRow, ctx.badCol, spend);
    if (!grid) {
      const g2 = spend(80000);
      const r2 = cdclAttempt(p, ctx.enc, { marg: ctx.marg, units: [], order: true, budget: g2 });
      spend(-(g2 - r2.conflicts));
      if (r2.solved && verifyGrid(p, r2.grid)) grid = r2.grid;
    }
    if (!grid) grid = probGrid(p);
  }
  const rows = [];
  for (let y = 0; y < p.H; y++) { let row = ''; for (let x = 0; x < p.W; x++) row += grid[y * p.W + x] === 1 ? '#' : '.'; rows.push(row); }
  mkdirSync(join(O, p.id), { recursive: true });
  writeFileSync(join(O, p.id, 'solution.txt'), rows.join('\n') + '\n');
}
// Larges in two phases: the cheap core-drop pass runs on every large first
// (it finishes most of them for a few hundred conflicts), so the shared pool
// is still there for the hard ones in phase 2.
const largeCtx = larges.map((p) => prepLarge(p, spend));
const largeGrids = new Map();
for (const ctx of largeCtx) {
  if (verifyGrid(ctx.p, ctx.rounded)) { largeGrids.set(ctx.p.id, ctx.rounded); continue; }
  const g = coreDropAttempt(ctx.p, ctx.enc, ctx.marg, ctx.badRow, ctx.badCol, spend);
  if (g) largeGrids.set(ctx.p.id, g);
}
for (const ctx of largeCtx) {
  if (largeGrids.has(ctx.p.id)) continue;
  largeGrids.set(ctx.p.id, solveLargePhase2(ctx, spend));
}
for (const p of larges) {
  const grid = largeGrids.get(p.id);
  const rows = [];
  for (let y = 0; y < p.H; y++) { let row = ''; for (let x = 0; x < p.W; x++) row += grid[y * p.W + x] === 1 ? '#' : '.'; rows.push(row); }
  mkdirSync(join(O, p.id), { recursive: true });
  writeFileSync(join(O, p.id, 'solution.txt'), rows.join('\n') + '\n');
}
