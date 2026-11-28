import json, sys, glob
files = sorted(glob.glob("finger_*.json"), key = lambda f: int(f.split("_")[1].split(".")[0]))
base = json.load(open(files[0]))
for f in files[1:]:
    other = json.load(open(f))
    wdiff = [k for k in base["weights"] if base["weights"][k] != other["weights"].get(k)]
    line = [f, f"weights differing: {len(wdiff)} {wdiff[:4]}"]
    for mode in ("triton", "eager"):
        a, b = base[mode]["visits"], other[mode]["visits"]
        first = next(((v, n) for v in range(len(a)) for n in a[v] if a[v][n] != b[v][n]), None)
        if first:
            v, n = first
            names = [k for k in a[v] if a[v][k] != b[v][k]]
            line.append(f"{mode}: first diff visit {v}: {names} e.g. {n} {a[v][n][0]:.6f} vs {b[v][n][0]:.6f}")
        else:
            line.append(f"{mode}: identical")
    print(" | ".join(line))
