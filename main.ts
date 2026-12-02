// Nonogram solver via SAT: run-start encoding + CDCL (binary implications, watched literals, VMTF
// branching, 1UIP learning with Glucose-style minimization, LBD restarts).
// A set holds 10 puzzles; each solved puzzle is worth the same, so work is allocated small-first, then
// large puzzles by ascending line-probability entropy under one deterministic conflict pool with a
// per-large cap. Any grid satisfying every clue scores.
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
    for (let v = this.n; v >= 1; v--) {
      if (!this.decidable[v]) continue;
      this.qPrev[v] = -1;
      this.qNext[v] = prev;
      if (prev >= 0) this.qPrev[prev] = v; else this.qTail = v;
      prev = v;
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
function solvePuzzle(p, conflictBudget) {
  const { clauses, nVars, decidable } = encode(p.W, p.H, p.rows, p.cols);
  const dec = new Uint8Array(nVars + 1);
  for (let v = 1; v <= p.W * p.H; v++) dec[v] = 1;
  for (const v of decidable) dec[v] = 1;
  const solver = new Solver(nVars, dec);
  const rp = p.rows.map((c) => lineProbs(c, p.W));
  const cp = p.cols.map((c) => lineProbs(c, p.H));
  for (let y = 0; y < p.H; y++) for (let x = 0; x < p.W; x++) {
    solver.polarity[y * p.W + x + 1] = (rp[y][x] + cp[x][y]) / 2 >= 0.5 ? 1 : -1;
  }
  for (const c of clauses) solver.addClause(c);
  const res = solver.solve(conflictBudget);
  const grid = new Int8Array(p.W * p.H);
  for (let i = 0; i < p.W * p.H; i++) {
    const a = solver.assign[i + 1];
    if (a !== 0) grid[i] = a > 0 ? 1 : 0;
    else {
      const x = i % p.W, y = Math.floor(i / p.W);
      grid[i] = (rp[y][x] + cp[x][y]) / 2 >= 0.5 ? 1 : 0;
    }
  }
  return { solved: res === true, grid, conflicts: solver.conflicts };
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
const ids = readdirSync(I).sort();
const puzzles = ids.map((id) => ({ id, ...parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8')) }));
// Deterministic work budget: small puzzles first (by size), then large puzzles by
// ascending mean line-probability entropy (tighter constraints first), all sharing
// one conflict pool with a per-large cap so a tail instance cannot starve the rest.
const smalls = puzzles.filter((p) => p.W * p.H <= 2600).sort((a, b) => a.W * a.H - b.W * b.H);
const larges = puzzles.filter((p) => p.W * p.H > 2600)
  .map((p) => ({ p, e: meanEntropy(p) }))
  .sort((a, b) => a.e - b.e)
  .map((x) => x.p);
let pool = 250000;
for (const p of smalls.concat(larges)) {
  const cells = p.W * p.H;
  const cap = cells <= 900 ? 20000 : cells <= 2600 ? 25000 : 140000;
  const budget = Math.min(cap, pool);
  const eff = cells > 2600 ? Math.max(budget, 0) : Math.max(budget, 5000);
  const { grid, conflicts } = solvePuzzle(p, eff);
  pool -= conflicts;
  const rows = [];
  for (let y = 0; y < p.H; y++) {
    let row = '';
    for (let x = 0; x < p.W; x++) row += grid[y * p.W + x] === 1 ? '#' : '.';
    rows.push(row);
  }
  mkdirSync(join(O, p.id), { recursive: true });
  writeFileSync(join(O, p.id, 'solution.txt'), rows.join('\n') + '\n');
}
