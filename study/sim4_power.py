import itertools, random, math
def perm_p(a, b):
    x = a + b; n = len(a); tot = sum(x); obs = abs(sum(a) * len(b) - (tot - sum(a)) * n)
    c = k = 0
    for idx in itertools.combinations(range(len(x)), n):
        s = sum(x[i] for i in idx); k += 1
        if abs(s * len(b) - (tot - s) * n) >= obs: c += 1
    return c / k
def power(n, gap, sd, reps, rng, binom=False, base=60):
    r = 0
    for _ in range(reps):
        if binom:
            a = [sum(rng.random() < (base + gap) / 240 for _ in range(240)) for _ in range(n)]
            b = [sum(rng.random() < base / 240 for _ in range(240)) for _ in range(n)]
        else:
            a = [round(rng.gauss(base + gap, sd)) for _ in range(n)]
            b = [round(rng.gauss(base, sd)) for _ in range(n)]
        if perm_p(a, b) <= 0.05: r += 1
    return r / reps
rng = random.Random(20261225)
# lower bounds of the two-sided p-value: 2 / ways with groups of the same size, 1 / ways with different sizes
# (the two directions are then not mirror images). Ties among the totals can raise the smallest p that is possible.
print('p is never below: 3v3', 2/math.comb(6,3), '4v4', 2/math.comb(8,4), '5v5', 2/math.comb(10,5), '4v3', 1/math.comb(7,3), '5v4', 1/math.comb(9,4))
for n, reps in ((4, 4000), (5, 1500)):
    for sd in (5, 6, 7):
        print(n, 'per arm, SD', sd, {g: round(power(n, g, sd, reps, rng), 2) for g in (0, 10, 13, 15, 20, 30)})
