"""Are the circuits' constraints complete?  A check that they leave one output per input.

A circuit with a constraint missing accepts a witness that no honest prover would give: the same inputs, other
outputs.  This script looks for such a witness in the circuits themselves.  `zk/src/export.rs` writes, per AIR, its
constraints and bus messages as expressions over the columns (taken from the AIR's `eval` by Plonky3's symbolic
builder, so nothing is modelled by hand), the tables, and honest rows.  For every row checked, z3 is asked for an
assignment of the row's columns that satisfies every constraint and lookup, agrees with the honest row on the inputs,
and differs from it in an output.  "unique" means there is none: for these inputs the constraints fix the outputs.

Inputs and outputs of a row:
  * a gadget on its own (the `export` tests of `fp32.rs`, `bf16_add.rs`, ...): the columns the test names;
  * an operation's AIR (`zk/tests/poc.rs`): the inputs are the values it reads from the commitments, what it receives
    on other buses, and what the row before hands it (the constraints between rows, with the row before as in the
    honest trace); the outputs are the values it writes to the commitments, what it sends on other buses, and what
    it hands to the next row.  On the bus of committed values an AIR sends what it reads and what it writes alike;
    the export names the streams (and indices) of the operation's outputs, and a message of the AIR writes if every
    value it sends over the trace is one of them.  The schedule of an operation's rows is preprocessed, so a prover
    cannot move a message to another row; with every row's outputs fixed by its inputs, the trace's are, row after
    row.  The first row has no row before it: a column that every row hands on unchanged (RMSNorm's r, fixed on
    its tail row) is given to it by the row after.

What it shows and what not.  Per row the answer is exact over the field (every equation is modulo the Goldilocks
prime, every column a field element, a lookup is membership in its table).  It is a statement about the rows checked,
not about all inputs: the gadgets' rows are chosen to cover their cases, the operations' rows are those of the test
statements (`--kinds 1`: one row of every kind, by the selectors of the schedule).  It says nothing about the honest
value being the right one; that is what the comparisons with the reference are for.  Not covered: the openings
(BLAKE3), whose soundness is the hash's.

How.  All arithmetic is over integers, with a multiple of the prime per equation that the columns' ranges bound.
Before the solver runs, values that a single constraint, a table lookup with a known key or a decomposition into
digits fixes are propagated.  Products of unknowns are written as case distinctions over a factor with few values (a
bit, or a column that a small table fixes, such as 2^shift); a column that only one constraint mentions, linearly, is
a hint (an inverse) and is eliminated exactly.  Intermediate values are pinned one by one, each by a proof of its
own, and the propagation goes on from there:
  * the result of one gadget that a large table decodes as the operand of the next: the system without that lookup
    (but with its columns' ranges) fixes it;
  * in a large row, a column that a part of the system fixes: the part starts with the constraints that mention the
    column and grows by the constraints that the solver's other witness breaks;
  * a column that links many lookups (the block FMA's maximum exponent): every other value the lookups allow it is
    refuted by propagation.
Every step only uses consequences of the constraints, so "unique" and "fixed" are proofs for the row.  "unknown" and
"UNSUPPORTED" mean that the solver or this encoding did not get through, not that another output exists; "OTHER" is
another output, with the witness.  `--without` leaves constraints out: the check must then find another output
wherever the constraint is needed.

    POC_ZK_EXPORT=/tmp/x cargo test --release export      (in zk/; writes /tmp/x/*.json)
    python research/constraint_uniqueness.py /tmp/x [--jobs N] [--only NAME] [--limit ROWS | --kinds N | --rows R,..]

needs z3-solver.
"""
import argparse
import glob
import itertools
import json
import multiprocessing
import os
import sys
import time

from z3 import And, If, Int, IntVal, Or, Solver, Sum, sat, unsat

Q = (1 << 64) - (1 << 32) + 1
SMALL = 4096                                                   # tables up to this size become a disjunction
EXPAND = 64                                                    # a factor with up to so many values is a case distinction
LOCAL = 48                                                     # the constraints of a local system, at most


def center(c):
    c %= Q
    return c - Q if c > Q // 2 else c


def padd(a, b, sign=1):
    out = dict(a)
    for m, c in b.items():
        v = (out.get(m, 0) + sign * c) % Q
        if v:
            out[m] = v
        else:
            out.pop(m, None)
    return out


def pmul(a, b):
    out = {}
    for m1, c1 in a.items():
        for m2, c2 in b.items():
            m = tuple(sorted(m1 + m2))
            v = (out.get(m, 0) + c1 * c2) % Q
            if v:
                out[m] = v
            else:
                out.pop(m, None)
    return out


def pconst(v):
    return {(): v % Q} if v % Q else {}


def const(p):
    """The value of a constant polynomial, else None."""
    if not p:
        return 0
    return p[()] if list(p) == [()] else None


def single(p):
    """(x, a, b) if p = a x + b for one unknown x, else None."""
    xs = [m for m in p if m]
    if len(xs) == 1 and len(xs[0]) == 1:
        return xs[0][0], p[xs[0]], p.get((), 0)
    return None


def value(p, row):
    total = 0
    for m, c in p.items():
        for x in m:
            c = c * row[x] % Q
        total += c
    return total % Q


class Air:
    def __init__(self, path):
        d = json.load(open(path))
        self.name, self.width, self.public = d["name"], d["width"], d["public"]
        self.nodes, self.messages = d["nodes"], d["messages"]
        self.inputs, self.outputs, self.rows, self.pre = d["inputs"], d["outputs"], d["rows"], d.get("pre", [])
        self.spec = d.get("committed")                         # which messages on the commitments' bus are outputs
        self.height = len(self.rows)
        self.constraints = [c for k, c in enumerate(d["constraints"]) if k not in DROP["constraints"]]
        self.messages = [m for k, m in enumerate(self.messages) if k not in DROP["lookups"]]
        self.tables, self.by_key, self.tops, self.writes = {}, {}, {}, {}
        for bus, t in d["tables"].items():
            w, e = t["width"], t["entries"]
            self.tables[bus] = [tuple(e[i:i + w]) for i in range(0, len(e), w)] if e else None      # None: 0..2^16
        # which nodes read the next row, and which the main trace at all
        self.next, self.main = [], []
        for n in self.nodes:
            kids = [k for k in n[1:] if n[0] in "+-*neg"]
            self.next.append(n[0] == "n" or any(self.next[k] for k in kids))
            self.main.append(n[0] in "vn" or any(self.main[k] for k in kids))
        self.linked = [c for c in self.constraints if self.next[c]]
        own = set(self.constraints) | {f for m in self.messages for f in m["fields"] + [m["count"]]}
        self.own_order, self.prev_order = self.reach(own), self.reach(self.linked)
        # a bus whose entries the AIR provides itself, from preprocessed columns: a table
        self.own = {m["bus"] for m in self.messages if m["bus"] not in d["tables"] and not any(self.main[f] for f in m["fields"])}
        for m in self.messages:
            if m["bus"] in self.own and not any(self.main[f] for f in m["fields"]):
                order = self.reach(m["fields"])
                entries = self.tables.setdefault(m["bus"], [])
                for r in range(self.height):
                    p = self.polys(order, r, "own", {})
                    entries.append(tuple(const(p[f]) for f in m["fields"]))
        for bus, entries in self.tables.items():
            if entries:
                index = {}
                for entry in entries:
                    index.setdefault(entry[0], []).append(entry)
                self.by_key[bus] = index

    def repeats(self, c):
        """Whether a constraint reads next.x - x for one column x (times selectors)."""
        cols = {(self.nodes[i][0], self.nodes[i][1]) for i in self.reach([c]) if self.nodes[i][0] in ("v", "n")}
        return len(cols) == 2 and len({i for _, i in cols}) == 1

    def reach(self, roots):
        seen, stack = set(), list(roots)
        while stack:
            i = stack.pop()
            if i not in seen:
                seen.add(i)
                if self.nodes[i][0] in ("+", "-", "*", "neg"):
                    stack.extend(self.nodes[i][1:])
        return sorted(seen)

    def polys(self, order, r, mode, known):
        """The nodes as polynomials in the unknown columns of row r: of row r's constraints ("own": the next row
        is the honest one) or of the constraints of the row before ("prev": that row is the honest one)."""
        h = self.height
        q = r if mode == "own" else (r - 1) % h
        out = {}
        for i in order:
            n = self.nodes[i]
            op = n[0]
            if op == "c":
                p = pconst(n[1])
            elif op in ("v", "n"):
                if (op == "v") == (mode == "own"):
                    p = pconst(known[n[1]]) if n[1] in known else {(n[1],): 1}
                else:
                    p = pconst(self.rows[(q + 1) % h if op == "n" else q][n[1]])
            elif op == "p":
                p = pconst(self.pre[q][n[1]])
            elif op == "pn":
                p = pconst(self.pre[(q + 1) % h][n[1]])
            elif op == "pub":
                p = pconst(self.public[n[1]])
            elif op == "first":
                p = pconst(q == 0)
            elif op == "last":
                p = pconst(q == h - 1)
            elif op == "trans":
                p = pconst(q != h - 1)
            elif op == "+":
                p = padd(out[n[1]], out[n[2]])
            elif op == "-":
                p = padd(out[n[1]], out[n[2]], -1)
            elif op == "*":
                p = pmul(out[n[1]], out[n[2]])
            else:
                p = padd({}, out[n[1]], -1)
            out[i] = p
        return out

    def top(self, bus, j):
        """One more than the largest value of a table's column."""
        if (bus, j) not in self.tops:
            self.tops[bus, j] = 1 + max(e[j] for e in self.tables[bus])
        return self.tops[bus, j]

    def candidates(self, bus, fields):
        """The table's entries that agree with the fields that are known."""
        key = const(fields[0])
        entries = self.by_key[bus].get(key, []) if key is not None else self.tables[bus]
        for j, p in enumerate(fields):
            c = const(p)
            if c is not None:
                entries = [e for e in entries if e[j] == c]
        return entries

    def committed_output(self, k):
        """Whether message k of the AIR, on the commitments' bus, writes an output of the operation: it does if
        every value it sends over the trace is one of the outputs (a message that reads what another element of
        the statement wrote also reads values that are no outputs here)."""
        s = self.spec
        if not s or self.messages[k]["bus"] != s["bus"]:
            return None
        if k not in self.writes:
            m = self.messages[k]
            order, names = self.reach(m["fields"][:2] + [m["count"]]), []
            for r in range(self.height):
                p = self.polys(order, r, "own", {})
                if value(p[m["count"]], self.rows[r]):
                    names.append((value(p[m["fields"][0]], self.rows[r]), value(p[m["fields"][1]], self.rows[r])))
            self.writes[k] = bool(names) and all(stream in s["streams"] and (s["ranges"] is None or any(lo <= index < hi for lo, hi in s["ranges"])) for stream, index in names)
        return self.writes[k]


class Unsupported(Exception):
    pass


def system(air, r, known):
    """Row r's system with `known` columns: (constraints, lookups, outputs as (polynomial, honest value))."""
    honest = air.rows[r]
    own = air.polys(air.own_order, r, "own", known)
    prev = air.polys(air.prev_order, r, "prev", known) if air.linked else {}
    cons = [own[c] for c in air.constraints if not air.next[c]] + [prev[c] for c in air.linked]
    outs = [(own[c], 0) for c in air.linked]                   # what the row hands to the next one
    if r == 0:
        # the first row has no row before it: a column that every row hands on unchanged (next.c = c, a value
        # fixed on another row, like RMSNorm's r) is given to it by the next row
        for c in air.linked:
            s = single(own[c])
            if s and air.repeats(c):
                cons.append(own[c])
    lookups = []
    for k, m in enumerate(air.messages):
        bus, fields, count = m["bus"], [own[f] for f in m["fields"]], own[m["count"]]
        if const(count) == 0:
            continue
        if bus in air.tables:
            if bus not in air.own or any(air.main[f] for f in m["fields"]):
                lookups.append((bus, fields, count))           # else: an entry the AIR provides
            continue
        if const(count) is None:
            raise Unsupported(f"the count of a message on {bus!r} depends on the witness")
        if all(const(p) is not None for p in fields):
            continue
        is_out = air.committed_output(k)
        if is_out is None:
            is_out = const(count) <= Q // 2                    # a send; a receive is an input
        pairs = [(p, value(p, honest)) for p in fields if const(p) is None]
        if is_out:
            outs += pairs
        else:
            cons += [padd(p, pconst(v), -1) for p, v in pairs]
    return cons, lookups, outs


def propagate(air, r, known):
    """Fixes what one constraint or one lookup with known fields fixes; returns the system left."""
    while True:
        cons, lookups, outs = system(air, r, known)
        new = {}
        # columns with a bound: limbs, bits and the keys of a table
        bound = {}
        for bus, fields, count in lookups:
            if const(count) is None:
                continue
            for j, p in enumerate(fields):
                s = single(p)
                if s and s[1] == 1 and s[2] == 0:
                    top = 1 << 16 if air.tables[bus] is None else air.top(bus, j)
                    bound[s[0]] = min(top, bound.get(s[0], top))
        for p in cons:
            if const(p) not in (None, 0):
                raise ValueError("a constraint fails on the inputs alone")
            s = single(p)
            if s:
                new[s[0]] = (-s[2] * pow(s[1], -1, Q)) % Q
                continue
            # digits: a_1 x_1 + ... + a_n x_n = C with 0 <= x_i < B_i and a_(i+1) >= a_i B_i, without wrap-around
            xs = [m for m in p if m]
            if len(xs) < 2 or any(len(m) != 1 or m[0] not in bound for m in xs):
                continue
            sign = 1 if center(p[xs[0]]) > 0 else -1
            digits = sorted((sign * center(p[m]), m[0]) for m in xs)
            if digits[0][0] <= 0:
                continue
            radix = all(a2 >= a1 * bound[x1] for (a1, x1), (a2, _) in zip(digits, digits[1:]))
            if not radix or digits[-1][0] * bound[digits[-1][1]] >= Q:
                continue
            rest = (-sign * p.get((), 0)) % Q
            for a, x in reversed(digits):
                new[x], rest = divmod(rest, a)
                if new[x] >= bound[x]:
                    raise ValueError("a constraint fails on the inputs alone")
            if rest:
                raise ValueError("a constraint fails on the inputs alone")
        for bus, fields, count in lookups:
            if const(count) is None:
                continue
            if air.tables[bus] is None:
                if const(fields[0]) is not None and const(fields[0]) >= 1 << 16:
                    raise ValueError("a range check fails on the inputs alone")
                continue
            entries = air.candidates(bus, fields)
            if not entries:
                raise ValueError("a lookup fails on the inputs alone")
            for j, p in enumerate(fields):
                s = single(p)
                values = {e[j] for e in entries}
                if s and len(values) == 1:
                    new[s[0]] = ((values.pop() - s[2]) * pow(s[1], -1, Q)) % Q
        if not new:
            return [p for p in cons if p], lookups, outs
        known.update(new)


def check(args):
    path, r, timeout = args
    t0 = time.time()
    try:
        verdict, note = check_row(AIRS[path], r, timeout)
    except Unsupported as e:
        verdict, note = "UNSUPPORTED", str(e)
    except ValueError as e:
        verdict, note = "BROKEN", str(e)
    return r, verdict, note, time.time() - t0


def check_row(air, r, timeout):
    honest = air.rows[r]
    known = {i: honest[i] for i in air.inputs}
    pinned = rounds = 0
    cons, lookups, _ = system(air, r, {})
    if any(value(p, honest) for p in cons) or not all(member(air, look, honest) for look in lookups):
        return "BROKEN", "the honest row does not satisfy the exported system"
    while True:
        cons, lookups, outs = propagate(air, r, known)
        for x, v in known.items():
            if v != honest[x]:
                return "BROKEN", f"column {x} propagates to {v}, the honest row has {honest[x]}"
        for p, v in outs:
            if const(p) not in (None, v):
                return "BROKEN", "an output is fixed to another value than the honest one"
        outs = [(p, v) for p, v in outs if const(p) is None]
        open_outputs = [o for o in air.outputs if o not in known]
        if not outs and not open_outputs:
            return "fixed", f"pinned {pinned}" if pinned else ""
        problem = Problem(air, cons, lookups, outs, timeout)
        if rounds < 8 and len(problem.unknowns()) > 100:
            # a large system: a column that links many table lookups (a maximum of exponents) is pinned if
            # the propagation refutes every other value the lookups allow it; else the columns that a small
            # part of the system fixes are (what follows from a part follows from all)
            rounds += 1
            new = problem.probe(r, known, honest) or problem.local(honest)
            if new:
                known.update(new)
                pinned += len(new)
                continue
        # an intermediate value that a large table decodes, or that is multiplied with another unknown: it is
        # pinned if the constraints before it fix it (checked without what waits for it), and the search goes on
        waiting = problem.waiting()
        if not waiting:
            break
        problem.encode(final=False)
        new = {x: honest[x] for x in waiting if problem.differs([(problem.var(x), honest[x])]) == unsat}
        if not new:
            if problem.pending:
                raise Unsupported(f"a lookup in {problem.pending[0][0]!r} whose key the constraints before it do not fix")
            break
        known.update(new)
        pinned += len(new)

    problem.encode(final=True)
    results = [(problem.reduced(p), v) for p, v in outs] + [(problem.var(o), honest[o]) for o in open_outputs]
    first = problem.agrees(results)
    if first != sat:
        return ("BROKEN", "the honest outputs do not satisfy the system") if first == unsat else ("unknown", "honest outputs")
    verdict = problem.differs(results)
    note = " ".join(sorted(problem.flags) + ([f"pinned {pinned}"] if pinned else []))
    if verdict == unsat:
        return "unique", note
    if verdict == sat:
        model = problem.solver.model()
        diff = {x: (honest[x], model.eval(v, model_completion=True).as_long()) for x, v in sorted(problem.zv.items())}
        return "OTHER", " ".join(f"c{x}:{a}->{b}" for x, (a, b) in diff.items() if a != b)
    return "unknown", note


def member(air, look, row):
    bus, fields, count = look
    if value(count, row) == 0:
        return True
    values = tuple(value(p, row) for p in fields)
    return values[0] < 1 << 16 if air.tables[bus] is None else values in air.by_key[bus].get(values[0], [])


class Problem:
    """A row's system for the solver."""

    def __init__(self, air, cons, lookups, outs, timeout, hints=None):
        self.air, self.cons, self.lookups, self.timeout = air, cons, lookups, timeout
        # the unknowns: bits, columns with few values (fixed by a small table), limbs, hints, the rest
        self.dom, self.limbs, self.pending = {}, set(), []
        uses, in_msg = {}, set()
        for k, p in enumerate(cons):
            keys = sorted(p)
            if len(keys) == 2 and len(keys[0]) == 1 and keys[1] == (keys[0][0],) * 2 and (p[keys[0]] + p[keys[1]]) % Q == 0:
                self.dom[keys[0][0]] = {0, 1}
            for m in p:
                for x in m:
                    uses.setdefault(x, set()).add(k)
        for p, _ in outs:
            in_msg.update(x for m in p for x in m)
        for look in lookups:
            bus, fields, count = look
            for p in fields + [count]:
                in_msg.update(x for m in p for x in m)
            if const(count) is None:
                continue
            if air.tables[bus] is None:
                s = single(fields[0])
                if s and s[1] == 1 and s[2] == 0:
                    self.limbs.add(s[0])
                continue
            entries = air.candidates(bus, fields)
            if len(entries) > SMALL:
                self.pending.append(look)
                continue
            for j, p in enumerate(fields):
                s = single(p)
                if s:
                    values = {((e[j] - s[2]) * pow(s[1], -1, Q)) % Q for e in entries}
                    self.dom[s[0]] = self.dom[s[0]] & values if s[0] in self.dom else values
        self.hints = {}
        for x, ks in uses.items():
            if len(ks) == 1 and x not in in_msg and x not in air.outputs and x not in self.dom and (hints is None or x in hints):
                k = next(iter(ks))
                if all(m.count(x) <= 1 for m in cons[k]):
                    self.hints.setdefault(k, x)                # one hint per constraint

    def wide(self, m):
        return [x for x in m if len(self.dom.get(x, ())) not in range(1, EXPAND + 1)]

    def few(self, m):
        return sorted({x for x in m if 0 < len(self.dom.get(x, ())) <= EXPAND})

    def unknowns(self):
        return sorted({x for p in self.cons for m in p for x in m} | {x for _, fields, count in self.lookups for p in fields + [count] for m in p for x in m})

    def holds(self, k, row):
        """Whether constraint k holds on a row, for some value of its hint."""
        p, hint = self.cons[k], self.hints.get(k)
        if hint is None:
            return value(p, row) == 0
        a = {tuple(x for x in m if x != hint): c for m, c in p.items() if hint in m}
        return value(a, row) != 0 or value({m: c for m, c in p.items() if hint not in m}, row) == 0

    def local(self, honest, only=None):
        """The columns that a part of the system fixes.  The part starts with the constraints and lookups that
        mention the column; while it admits another value, the constraints that this other witness breaks (with
        the honest values outside the part) join it."""
        by_var, look_var = {}, {}
        for k, p in enumerate(self.cons):
            for x in {x for m in p for x in m}:
                by_var.setdefault(x, set()).add(k)
        for j, (_, fields, count) in enumerate(self.lookups):
            for x in {x for p in fields + [count] for m in p for x in m}:
                look_var.setdefault(x, set()).add(j)
        skipped = {k for k, p in enumerate(self.cons) if any(len([x for x in self.wide(m) if x != self.hints.get(k)]) > 1 for m in p)}
        waits = {j for j, look in enumerate(self.lookups) if look in self.pending}
        pins, start = {}, time.time()
        for x in ([only] if only is not None else self.unknowns()):
            if only is None and (x in self.hints.values() or len(by_var.get(x, ())) > 12 or time.time() - start > 120):
                continue
            cons, looks = set(by_var.get(x, ())) - skipped, set(look_var.get(x, ())) - waits
            for _ in range(6 if only is None else 150):
                # a hint of the part is one of the whole system: a column that only one constraint of all mentions
                part = Problem(self.air, [self.cons[k] for k in sorted(cons)], [self.lookups[j] for j in sorted(looks)], [], 2 if only is None else 20, set(self.hints.values()))
                part.encode(final=False)
                verdict = part.differs([(part.var(x), honest[x])])
                if verdict == unsat:
                    pins[x] = honest[x]
                if verdict != sat:
                    break
                row, model = list(honest), part.solver.model()
                for y, v in part.zv.items():
                    row[y] = model.eval(v, model_completion=True).as_long()
                more_c = [k for k in range(len(self.cons)) if k not in cons and k not in skipped and not self.holds(k, row)]
                more_l = [j for j in range(len(self.lookups)) if j not in looks and j not in waits and not member(self.air, self.lookups[j], row)]
                if not more_c and not more_l:
                    break                                      # another value that the whole system admits
                cons.update(more_c[:6])
                looks.update(more_l[:6])
        return pins

    def probe(self, r, known, honest):
        """Pins the column with the most constraints a x + b y + c = 0 to columns y of few values, if the
        propagation refutes every other value that these constraints allow it."""
        allowed = {}
        for p in self.cons:
            xs = [m for m in p if m]
            if len(xs) != 2 or any(len(m) != 1 for m in xs):
                continue
            for (x,), (y,) in (xs, xs[::-1]):
                if x not in self.dom and x not in self.limbs and 1 < len(self.dom.get(y, ())) <= 1024:
                    inverse = pow(p[(x,)], -1, Q)
                    allowed.setdefault(x, []).append({(-p.get((), 0) - p[(y,)] * v) * inverse % Q for v in self.dom[y]})
        if not allowed:
            return {}
        x = max(allowed, key=lambda x: len(allowed[x]))
        if len(allowed[x]) < 3:
            return {}
        left = []
        for v in sorted(set.intersection(*allowed[x])):
            try:
                propagate(self.air, r, {**known, x: v})
                left.append(v)
            except ValueError:
                pass
        return {x: honest[x]} if left == [honest[x]] else {}

    def waiting(self):
        """The columns to pin: single fields of the lookups that wait, factors of products of two unknowns."""
        out = []
        for bus, fields, count in self.pending:
            out += [s[0] for s in map(single, fields) if s]
        for k, p in enumerate(self.cons):
            for m in p:
                if len(self.wide(m)) > 1:
                    out += [x for x in self.wide(m) if x != self.hints.get(k)]
        return sorted(set(out))

    def var(self, x):
        if x not in self.zv:
            self.zv[x] = v = Int(f"c{x}")
            if x in self.dom:
                values = sorted(self.dom[x])
                if values[-1] - values[0] + 1 == len(values):
                    self.solver.add(v >= values[0], v <= values[-1])
                else:
                    self.solver.add(Or([v == a for a in values]))
            else:
                self.solver.add(v >= 0, v < (1 << 16 if x in self.limbs else Q))
        return self.zv[x]

    def span(self, x):
        """The least and the largest value of a column."""
        if x in self.dom:
            return min(self.dom[x]), max(self.dom[x])
        return 0, (1 << 16) - 1 if x in self.limbs else Q - 1

    def linear(self, p):
        """The polynomial's value as an integer expression (equal to it modulo Q), with bounds on it."""
        terms, lo, hi = [], 0, 0
        for m, c in p.items():
            few, wide = self.few(m), self.wide(m)
            if len(wide) > 1:
                self.flags.add("nonlinear")
                t, top = IntVal(center(c)), abs(center(c))
                for x in m:
                    t, top = t * self.var(x), top * self.span(x)[1]
                terms.append(t)
                lo, hi = lo - top, hi + top
                continue
            least, most = self.span(wide[0]) if wide else (1, 1)
            ends = [0] if few else []
            for combo in itertools.product(*[sorted(self.dom[x]) for x in few]):
                val = c
                for x, a in zip(few, combo):
                    val = val * pow(a, m.count(x), Q) % Q
                if val:
                    val = center(val)
                    body = IntVal(val) * self.var(wide[0]) if wide else IntVal(val)
                    terms.append(If(And([self.var(x) == a for x, a in zip(few, combo)]), body, 0) if few else body)
                    ends += [val * least, val * most]
            lo, hi = lo + min(ends, default=0), hi + max(ends, default=0)
        return (Sum(terms) if terms else IntVal(0)), lo, hi

    def multiple(self, lo, hi):
        """k Q for an integer k with lo <= k Q <= hi."""
        first, last = -(-lo // Q), hi // Q
        if first >= last:
            return IntVal(first * Q)
        k = Int(f"k{next(self.fresh)}")
        self.solver.add(k >= first, k <= last)
        return k * Q

    def is_zero(self, p):
        e, lo, hi = self.linear(p)
        return e == self.multiple(lo, hi)

    def reduced(self, p):
        """The polynomial's value as a field element: in [0, Q)."""
        s = single(p)
        if s and s[1] == 1 and s[2] == 0:
            return self.var(s[0])
        e, lo, hi = self.linear(p)
        v = Int(f"r{next(self.fresh)}")
        self.solver.add(v >= 0, v < Q, e == v + self.multiple(lo - Q + 1, hi))
        return v

    def encode(self, final):
        """The system; before the final one without the lookups that wait and the products of two unknowns
        (fewer constraints: what follows from them follows from all)."""
        air = self.air
        self.solver = Solver()
        self.solver.set("timeout", self.timeout * 1000)
        self.zv, self.flags, self.fresh = {}, set(), itertools.count()
        for k, p in enumerate(self.cons):
            hint = self.hints.get(k)
            if not final and any(len([x for x in self.wide(m) if x != hint]) > 1 for m in p):
                continue
            if hint is not None:                               # A h + B = 0 for some h: A != 0, or A = B = 0
                a = {tuple(x for x in m if x != hint): c for m, c in p.items() if hint in m}
                b = {m: c for m, c in p.items() if hint not in m}
                self.solver.add(Or(self.reduced(a) != 0, self.is_zero(b)))
            else:
                self.solver.add(self.is_zero(p))
        for look in self.lookups:
            bus, fields, count = look
            if air.tables[bus] is None:
                s = single(fields[0])
                if s and s[0] in self.limbs and s[2] == 0 and 0 < s[1] < Q >> 17:
                    member = self.var(s[0]) * s[1] < 1 << 16   # a shifted limb: no wrap-around
                else:
                    member = self.reduced(fields[0]) < 1 << 16
            elif look in self.pending:
                if final:
                    raise Unsupported(f"a lookup in {bus!r} with an unknown key")
                for j, p in enumerate(fields):                 # of a lookup that waits, its columns' ranges stay
                    s = single(p)
                    if s and s[1] == 1 and s[2] == 0 and const(count) is not None:
                        self.solver.add(self.var(s[0]) < air.top(bus, j))
                continue
            else:
                entries = air.candidates(bus, fields)
                free = [j for j, p in enumerate(fields) if const(p) is None]
                values = [self.reduced(fields[j]) for j in free]
                member = Or([And([v == e[j] for v, j in zip(values, free)]) for e in entries])
            self.solver.add(member if const(count) is not None else Or(self.reduced(count) == 0, member))

    def agrees(self, results):
        self.solver.push()
        self.solver.add(And([x == v for x, v in results]))
        verdict = self.solver.check()
        self.solver.pop()
        return verdict

    def differs(self, results):
        self.solver.push()
        self.solver.add(Or([x != v for x, v in results]))
        verdict = self.solver.check()
        if verdict != sat:
            self.solver.pop()
        return verdict


AIRS = {}
DROP = {"constraints": set(), "lookups": set()}                # --without: the self-test of this check


def kinds(air, per_kind):
    """`per_kind` rows of every kind of row: rows that differ in a selector (a preprocessed column of bits) of
    theirs or of the row before, the first and the last of each kind."""
    selectors = [c for c in range(len(air.pre[0])) if all(row[c] in (0, 1) for row in air.pre)] if air.pre else []
    groups = {}
    for r in range(air.height):
        key = tuple(air.pre[r][c] for c in selectors) + tuple(air.pre[r - 1][c] for c in selectors)
        groups.setdefault(key, []).append(r)
    rows = set()
    for members in groups.values():
        step = max(1, (len(members) - 1) // max(1, per_kind - 1))
        rows.update(members[::step][:per_kind] if per_kind > 1 else members[:1])
        if per_kind > 1:
            rows.add(members[-1])
    return sorted(rows)


def sample(air, limit):
    """The rows to check: all, or `limit` of those that send or receive a value, spread over the trace."""
    if not limit or air.height <= limit:
        return list(range(air.height))
    counts = [m["count"] for m in air.messages if m["bus"] not in air.tables]
    order = air.reach(counts)
    active = [r for r in range(air.height) if any(const(p) != 0 for p in map(air.polys(order, r, "own", {}).get, counts))]
    rows = active or list(range(air.height))
    if len(rows) <= limit:
        return rows
    step = (len(rows) - 1) / (limit - 1)
    return sorted({rows[round(i * step)] for i in range(limit)})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--only")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--timeout", type=int, default=120)
    ap.add_argument("--kinds", type=int, default=0, help="rows of every kind of row (by the selectors) instead of --limit")
    ap.add_argument("--rows", default="", help="these rows instead of a sample, e.g. 0,128,255")
    ap.add_argument("--without", default="", help="constraints (by place in eval) and lookups (L and place) to leave out, "
                    "e.g. 30,L7: the check must then find another output where the constraint is needed")
    a = ap.parse_args()
    for k in filter(None, a.without.split(",")):
        DROP["lookups" if k[0] == "L" else "constraints"].add(int(k.lstrip("L")))
    paths = sorted(p for p in glob.glob(os.path.join(a.dir, "*.json")) if not a.only or a.only in os.path.basename(p))
    bad = 0
    for path in paths:
        t = time.time()
        AIRS[path] = air = Air(path)
        rows = [int(r) for r in a.rows.split(",")] if a.rows else kinds(air, a.kinds) if a.kinds else sample(air, a.limit)
        tally, slowest = {}, 0
        with multiprocessing.Pool(a.jobs) as pool:
            for r, verdict, note, seconds in pool.imap_unordered(check, [(path, r, a.timeout) for r in rows], chunksize=1):
                tally[verdict] = tally.get(verdict, 0) + 1
                slowest = max(slowest, seconds)
                if verdict not in ("unique", "fixed") or note or a.kinds or a.rows:
                    print(f"  {air.name} row {r}: {verdict} {note[:600]}  ({seconds:.0f} s)", flush=True)
        bad += sum(n for v, n in tally.items() if v not in ("unique", "fixed"))
        print(f"{air.name}: {len(rows)} of {air.height} rows, {len(air.constraints)} constraints, {len(air.messages)} messages: "
              + ", ".join(f"{n} {v}" for v, n in sorted(tally.items())) + f"  ({time.time() - t:.0f} s, a row at most {slowest:.0f} s)", flush=True)
        del AIRS[path]
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
