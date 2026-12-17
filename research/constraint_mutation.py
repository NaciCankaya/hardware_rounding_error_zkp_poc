"""Mutation testing of an AIR's own constraints: each is removed in turn, and a test must fail.

    python research/constraint_mutation.py [--then NAME ...] FILE "HEAD" [FILE "HEAD" ...] [-- TEST ARGS]

For every block named by its first line, as in the file (`impl ... Air<AB> for X`, or a gadget's
`pub fn eval<...>`), the mutants are the statements of the block that are constraints of its own: a line with an `assert_*` call on the builder or a `range_check` (commented
out), and each `checked_value` (replaced by `limbs_value`: the value of the limbs without their range lookups). The
gadgets' constraints (fma.rs, ex2.rs, ...) are in their own modules and not mutated here. For each mutant the crate's
tests named by TEST ARGS run (default: the `tests` modules of splitkv.rs and combine.rs), then, if none fails,
the integration tests named by --then in turn (default: tests/splitkv.rs); the mutant is caught if one fails. The file is restored after every mutant.

Run from the repository root, with the Rust toolchain on PATH (cargo runs in zk/, release, `--test-threads=1`).
"""
import re
import subprocess
import sys

ASSERT = re.compile(r"\bbuilder\b.*\.assert_\w+\(")
CHECKED = re.compile(r"checked_value::<AB>\(builder, (&[\w.\[\]]+), \d+\)")


def body(lines, head):
    """The line range of the impl block that starts with the line `head`."""
    start = next(i for i, l in enumerate(lines) if l.strip().startswith(head))
    depth, seen = 0, False
    for i in range(start, len(lines)):
        depth += lines[i].count("{") - lines[i].count("}")
        seen |= "{" in lines[i]
        if seen and depth == 0:
            return start, i + 1
    raise ValueError(head)


def mutants(lines, head):
    a, b = body(lines, head)
    for i in range(a, b):
        line = lines[i]
        if line.lstrip().startswith("//"):
            continue
        if ASSERT.search(line) or line.lstrip().startswith("range_check::<AB>("):
            yield i, line.strip(), line[:len(line) - len(line.lstrip())] + "// MUTANT " + line.lstrip()
        for m in CHECKED.finditer(line):
            yield i, m.group(0), line[:m.start()] + f"crate::range::limbs_value::<AB>({m.group(1)})" + line[m.end():]


def run(args):
    r = subprocess.run(["cargo", "test", "--release"] + args, cwd="zk", capture_output=True, text=True)
    out = r.stdout + r.stderr
    if "error[" in out or "error: could not compile" in out:
        return "does not compile"
    return "caught" if r.returncode != 0 else "passes"


def main(argv):
    tests = ["--lib", "--", "--test-threads=1", "splitkv::tests", "combine::tests"]
    then = []
    while argv[:1] == ["--then"]:
        then.append(argv[1])
        argv = argv[2:]
    then = then or ["splitkv"]
    if "--" in argv:
        k = argv.index("--")
        argv, tests = argv[:k], argv[k + 1:]
    targets = list(zip(argv[0::2], argv[1::2]))
    total = {}
    for path, head in targets:
        original = open(path).read()
        lines = original.split("\n")
        found = list(mutants(lines, head))
        caught = 0
        for i, what, new in found:
            mutated = lines[:i] + [new] + lines[i + 1:]
            try:
                open(path, "w").write("\n".join(mutated))
                verdict = run(tests)
                for name in then:
                    if verdict != "passes":
                        break
                    verdict = run(["--test", name, "--", "--test-threads=1"])
                    verdict = f"caught by tests/{name}.rs" if verdict == "caught" else verdict
            finally:
                open(path, "w").write(original)
            caught += verdict.startswith("caught")
            print(f"{head.split(' for ')[-1]}: line {i + 1}: {what[:110]}: {verdict}", flush=True)
        total[head] = (len(found), caught)
    run(["--lib", "--no-run"])
    for head, (n, c) in total.items():
        print(f"{head.split(' for ')[-1]}: {n} removed in turn, {c} caught")


if __name__ == "__main__":
    main(sys.argv[1:])
