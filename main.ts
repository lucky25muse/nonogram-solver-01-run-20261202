// Nonogram solver via SAT: run-start encoding + CDCL (watched literals, VSIDS, 1UIP learning, Luby restarts).
// A set holds 10 puzzles; each solved puzzle is worth the same, so time is allocated small-first and large
// puzzles share what remains. Any grid satisfying every clue scores.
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
    // sequential counter at-most-one
    const m = lits.length;
    if (m < 2) return;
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

// ---------- CDCL ----------
class Solver {
  constructor(nVars, decidable) {
    this.n = nVars;
    this.decidable = decidable;
    this.clauses = []; // Int32Array per clause; watched literals at [0],[1]
    this.learnt = []; // bool per clause
    this.lbd = [];
    this.cact = [];
    this.watches = Array.from({ length: 2 * (nVars + 1) }, () => []);
    this.assign = new Int8Array(nVars + 1); // 0 unassigned, 1 true, -1 false
    this.level = new Int32Array(nVars + 1);
    this.reason = new Int32Array(nVars + 1).fill(-1);
    this.polarity = new Int8Array(nVars + 1).fill(1);
    this.activity = new Float64Array(nVars + 1);
    this.seen = new Uint8Array(nVars + 1);
    this.trail = [];
    this.trailLim = [];
    this.qhead = 0;
    this.varInc = 1;
    this.claInc = 1;
    this.heap = [];
    this.heapPos = new Int32Array(nVars + 1).fill(-1);
    this.conflicts = 0;
    this.ok = true;
    this.levelStamp = new Int32Array(nVars + 1);
    this.stamp = 0;
    this.minSeen = new Int32Array(nVars + 1);
    this.minStamp = 0;
  }
  litIdx(l) { return l > 0 ? 2 * l : 2 * -l + 1; }
  val(l) { const a = this.assign[Math.abs(l)]; return a === 0 ? 0 : (l > 0 ? a : -a); }
  addClause(lits, learnt = false) {
    if (lits.length === 1) {
      if (!this.enqueue(lits[0], -1)) this.ok = false;
      return -1;
    }
    const c = Int32Array.from(lits);
    const id = this.clauses.length;
    this.clauses.push(c); this.learnt.push(learnt); this.lbd.push(0); this.cact.push(0);
    this.watches[this.litIdx(-c[0])].push(id);
    this.watches[this.litIdx(-c[1])].push(id);
    return id;
  }
  enqueue(l, reason) {
    const v = Math.abs(l), val = l > 0 ? 1 : -1;
    const cur = this.assign[v];
    if (cur !== 0) return cur === val;
    this.assign[v] = val;
    this.level[v] = this.trailLim.length;
    this.reason[v] = reason;
    this.trail.push(l);
    return true;
  }
  propagate() {
    const assign = this.assign, clauses = this.clauses, watches = this.watches, trail = this.trail;
    const valOf = (l) => { const a = assign[l > 0 ? l : -l]; return l > 0 ? a : -a; };
    while (this.qhead < trail.length) {
      const p = trail[this.qhead++];
      const ws = watches[p > 0 ? 2 * p : -2 * p + 1];
      let i = 0, j = 0;
      while (i < ws.length) {
        const cid = ws[i];
        const c = clauses[cid];
        if (!c) { i++; continue; }
        if (c[0] === -p) { c[0] = c[1]; c[1] = -p; }
        if (c[1] !== -p) { ws[j++] = cid; i++; continue; }
        if (valOf(c[0]) === 1) { ws[j++] = cid; i++; continue; }
        let found = false;
        for (let k = 2; k < c.length; k++) {
          if (valOf(c[k]) !== -1) {
            const tmp = c[1]; c[1] = c[k]; c[k] = tmp;
            const nl = c[1];
            watches[nl > 0 ? 2 * nl + 1 : -2 * nl].push(cid);
            found = true; break;
          }
        }
        if (found) { i++; continue; }
        ws[j++] = cid; i++;
        if (valOf(c[0]) === -1 || !this.enqueue(c[0], cid)) {
          while (i < ws.length) ws[j++] = ws[i++];
          ws.length = j;
          this.qhead = trail.length;
          return cid;
        }
      }
      ws.length = j;
    }
    return -1;
  }
  cancelUntil(lvl) {
    if (this.trailLim.length <= lvl) return;
    const target = this.trailLim[lvl];
    for (let i = this.trail.length - 1; i >= target; i--) {
      const l = this.trail[i], v = Math.abs(l);
      this.polarity[v] = this.assign[v];
      this.assign[v] = 0;
      this.reason[v] = -1;
      if (this.decidable[v]) this.heapInsert(v);
    }
    this.trail.length = target;
    this.trailLim.length = lvl;
    this.qhead = Math.min(this.qhead, target);
  }
  heapLess(a, b) { return this.activity[a] > this.activity[b]; }
  heapInsert(v) {
    if (this.heapPos[v] >= 0) return;
    let i = this.heap.length;
    this.heap.push(v); this.heapPos[v] = i;
    while (i > 0) {
      const par = (i - 1) >> 1;
      if (!this.heapLess(this.heap[i], this.heap[par])) break;
      this.heapSwap(i, par); i = par;
    }
  }
  heapSwap(i, j) {
    const a = this.heap[i], b = this.heap[j];
    this.heap[i] = b; this.heap[j] = a;
    this.heapPos[a] = j; this.heapPos[b] = i;
  }
  heapPop() {
    const top = this.heap[0];
    const last = this.heap.pop();
    this.heapPos[top] = -1;
    if (this.heap.length) {
      this.heap[0] = last; this.heapPos[last] = 0;
      let i = 0;
      for (;;) {
        let l = 2 * i + 1, r = l + 1, m = i;
        if (l < this.heap.length && this.heapLess(this.heap[l], this.heap[m])) m = l;
        if (r < this.heap.length && this.heapLess(this.heap[r], this.heap[m])) m = r;
        if (m === i) break;
        this.heapSwap(i, m); i = m;
      }
    }
    return top;
  }
  varBump(v) {
    this.activity[v] += this.varInc;
    if (this.activity[v] > 1e100) {
      for (let i = 1; i <= this.n; i++) this.activity[i] *= 1e-100;
      this.varInc *= 1e-100;
    }
    const pos = this.heapPos[v];
    if (pos >= 0) {
      let i = pos;
      while (i > 0) {
        const par = (i - 1) >> 1;
        if (!this.heapLess(this.heap[i], this.heap[par])) break;
        this.heapSwap(i, par); i = par;
      }
    }
  }
  analyze(confl) {
    const learnt = [0];
    let pathC = 0;
    let p = 0;
    let idx = this.trail.length - 1;
    let cid = confl;
    this.stamp++;
    let lbd = 0;
    do {
      const c = this.clauses[cid];
      if (this.learnt[cid]) this.cact[cid] += this.claInc;
      for (let j = p === 0 ? 0 : 1; j < c.length; j++) {
        const q = c[j], v = Math.abs(q);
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
    // Minimization: drop literals whose reasons are covered by the rest of the clause.
    const touched = [];
    if (learnt.length > 1) {
      const redundant = (lit) => {
        const mark = ++this.minStamp;
        const stack = [lit];
        const visited = [Math.abs(lit)];
        this.minSeen[Math.abs(lit)] = mark;
        while (stack.length) {
          const cur = stack.pop();
          const rc = this.reason[Math.abs(cur)];
          if (rc < 0) return false;
          const c = this.clauses[rc];
          for (let j = 1; j < c.length; j++) {
            const q = c[j], v = Math.abs(q);
            if (this.seen[v] || this.minSeen[v] === mark || this.level[v] === 0) continue;
            if (this.reason[v] >= 0) { this.minSeen[v] = mark; visited.push(v); stack.push(q); }
            else return false;
          }
        }
        for (const v of visited) { this.seen[v] = 1; touched.push(v); }
        return true;
      };
      let w = 1;
      for (let i = 1; i < learnt.length; i++) {
        if (!redundant(learnt[i])) learnt[w++] = learnt[i];
      }
      learnt.length = w;
    }
    for (let i = 1; i < learnt.length; i++) this.seen[Math.abs(learnt[i])] = 0;
    for (const v of touched) this.seen[v] = 0;
    // backtrack level: max level among learnt[1..]
    let bt = 0, btIdx = 1;
    for (let i = 1; i < learnt.length; i++) {
      const lv = this.level[Math.abs(learnt[i])];
      if (lv > bt) { bt = lv; btIdx = i; }
    }
    if (learnt.length > 1) { const t = learnt[1]; learnt[1] = learnt[btIdx]; learnt[btIdx] = t; }
    return { learnt, bt, lbd };
  }
  reduceDB() {
    const learntIds = [];
    for (let i = 0; i < this.clauses.length; i++) if (this.learnt[i] && this.clauses[i]) learntIds.push(i);
    learntIds.sort((a, b) => (this.lbd[b] - this.lbd[a]) || (this.cact[a] - this.cact[b]));
    const remove = Math.floor(learntIds.length / 2);
    for (let i = 0; i < remove; i++) {
      const cid = learntIds[i];
      if (this.lbd[cid] <= 2) continue;
      // don't delete reasons of current assignments
      const c = this.clauses[cid];
      if (this.reason[Math.abs(c[0])] === cid && this.val(c[0]) === 1) continue;
      this.clauses[cid] = null;
    }
    this.claInc *= 1.1;
  }
  solve(deadline, conflictBudget) {
    if (!this.ok) return false;
    for (let v = 1; v <= this.n; v++) if (this.assign[v] === 0 && this.decidable[v]) this.heapInsert(v);
    if (this.propagate() !== -1) return false;
    let lubyIdx = 1;
    const luby = (i) => {
      let k = 1;
      while ((1 << k) - 1 < i) k++;
      if (i === (1 << k) - 1) return 1 << (k - 1);
      return luby(i - (1 << (k - 1)) + 1);
    };
    let restartBudget = luby(lubyIdx++) * 50;
    let sinceRestart = 0;
    let sinceReduce = 0;
    while (this.conflicts < conflictBudget) {
      if ((this.conflicts & 511) === 0 && Date.now() > deadline) return null;
      const confl = this.propagate();
      if (confl !== -1) {
        this.conflicts++; sinceRestart++; sinceReduce++;
        if (this.trailLim.length === 0) return false;
        const { learnt, bt, lbd } = this.analyze(confl);
        this.cancelUntil(bt);
        if (learnt.length === 1) {
          if (!this.enqueue(learnt[0], -1)) return false;
        } else {
          const cid = this.addClause(learnt, true);
          this.lbd[cid] = lbd;
          this.enqueue(learnt[0], cid);
        }
        this.varInc *= 1.05;
        if (sinceRestart >= restartBudget) {
          this.cancelUntil(0);
          restartBudget = luby(lubyIdx++) * 50;
          sinceRestart = 0;
        }
        if (sinceReduce >= 2000) { this.reduceDB(); sinceReduce = 0; }
      } else {
        // decide
        let v = -1;
        while (this.heap.length) {
          const cand = this.heapPop();
          if (this.assign[cand] === 0) { v = cand; break; }
        }
        if (v < 0) return true;
        this.trailLim.push(this.trail.length);
        this.enqueue(this.polarity[v] > 0 ? v : -v, -1);
      }
    }
    return null; // budget exhausted
  }
}

// ---------- driver ----------
function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const [W, H] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(' ').map(Number));
  return { W, H, rows: lines.slice(1, 1 + H).map(clue), cols: lines.slice(1 + H, 1 + H + W).map(clue) };
}
function solvePuzzle(p, deadline) {
  const { clauses, nVars, decidable } = encode(p.W, p.H, p.rows, p.cols);
  const dec = new Uint8Array(nVars + 1);
  for (let v = 1; v <= p.W * p.H; v++) dec[v] = 1;
  for (const v of decidable) dec[v] = 1;
  const solver = new Solver(nVars, dec);
  // initial phases from line probabilities
  const rp = p.rows.map((c) => lineProbs(c, p.W));
  const cp = p.cols.map((c) => lineProbs(c, p.H));
  for (let y = 0; y < p.H; y++) for (let x = 0; x < p.W; x++) {
    solver.polarity[y * p.W + x + 1] = (rp[y][x] + cp[x][y]) / 2 >= 0.5 ? 1 : -1;
  }
  for (const c of clauses) solver.addClause(c);
  const res = solver.solve(deadline, 5000000);
  const grid = new Int8Array(p.W * p.H);
  for (let i = 0; i < p.W * p.H; i++) {
    const a = solver.assign[i + 1];
    if (a !== 0) grid[i] = a > 0 ? 1 : 0;
    else {
      const x = i % p.W, y = Math.floor(i / p.W);
      grid[i] = (rp[y][x] + cp[x][y]) / 2 >= 0.5 ? 1 : 0;
    }
  }
  return { solved: res === true, grid };
}

const ids = readdirSync(I).sort();
const puzzles = ids.map((id) => ({ id, ...parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8')) }));
puzzles.sort((a, b) => a.W * a.H - b.W * b.H);
const started = Date.now();
const TOTAL_MS = 54000;
for (let pi = 0; pi < puzzles.length; pi++) {
  const p = puzzles[pi];
  const cells = p.W * p.H;
  const remaining = puzzles.length - pi;
  const timeLeft = Math.max(0, TOTAL_MS - (Date.now() - started));
  const slice = cells <= 2600 ? Math.min(timeLeft, 15000) : Math.max(3000, timeLeft / remaining);
  const { grid } = solvePuzzle(p, Date.now() + slice);
  const rows = [];
  for (let y = 0; y < p.H; y++) {
    let row = '';
    for (let x = 0; x < p.W; x++) row += grid[y * p.W + x] === 1 ? '#' : '.';
    rows.push(row);
  }
  mkdirSync(join(O, p.id), { recursive: true });
  writeFileSync(join(O, p.id, 'solution.txt'), rows.join('\n') + '\n');
}
