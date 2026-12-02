"""Reproduce Table 1 of Meng et al. (J. Phys.: Condens. Matter 24, 314214, 2012): graphene/Ir(111) hexagonal
on hexagonal cells, from coprime pairs (z1, z2) of Eisenstein integers (Lemma 7). Criterion of the
table: side L_G = 2.4612 sqrt(N1) < 25 A, |L_Ir - L_G| < 0.2 A, angle of graphene to Ir(111) in [0, 30] deg."""
import cmath, math
w = cmath.exp(2j * math.pi / 3)
lg, li = 2.4612, 2.715

def gcd_e(a, b):                       # Euclid in Z[w] (norm-Euclidean); a, b as (x, y) meaning x + y w
    def c(z): return z[0] + z[1] * w
    def frm(q):                        # nearest element of Z[w] to complex q
        y = q.imag / w.imag; x = q.real - y * w.real
        best = None
        for X in (math.floor(x), math.ceil(x)):
            for Y in (math.floor(y), math.ceil(y)):
                d = abs(q - (X + Y * w))
                if best is None or d < best[0]: best = (d, (X, Y))
        return best[1]
    while abs(c(b)) > 1e-9:
        q = frm(c(a) / c(b)); r = c(a) - c(q) * c(b)
        y = round(r.imag / w.imag); x = round(r.real - y * w.real)
        a, b = b, (x, y)
    return abs(c(a)) ** 2

R = 12
els = [(x, y) for x in range(-R, R + 1) for y in range(-R, R + 1) if (x, y) != (0, 0)]
rows = {}
for tol in (0.2, 0.221):
    found = {}
    for z1 in els:
        L1 = lg * abs(z1[0] + z1[1] * w)
        if L1 >= 25: continue
        for z2 in els:
            L2 = li * abs(z2[0] + z2[1] * w)
            if abs(L2 - L1) > tol: continue
            if round(gcd_e(z1, z2)) != 1: continue
            ang = math.degrees(cmath.phase((z1[0] + z1[1] * w) / (z2[0] + z2[1] * w))) % 60
            if ang > 30 + 1e-9: continue
            key = (round(abs(z1[0] + z1[1] * w) ** 2), round(abs(z2[0] + z2[1] * w) ** 2), round(ang, 4))
            found[key] = (round(L1, 2), round(L2, 2))
    rows[tol] = found
    print(f'|L_Ir - L_G| <= {tol}: {len(found)} configurations with angle in [0, 30]')
for k in sorted(rows[0.221], key=lambda k: rows[0.221][k][0]):
    print(k, rows[0.221][k], f'L_Ir - L_G = {li * math.sqrt(k[1]) - lg * math.sqrt(k[0]):+.4f} A')

# Meng Table 1, rows as printed: (N_G, N_Ir): angles of graphene to Ir(111)
MENG = {(4, 3): [30], (9, 7): [19.11], (16, 13): [13.90], (19, 16): [23.41], (25, 21): [10.89], (31, 25): [8.95],
        (37, 31): [16.34, 25.77], (43, 36): [7.59], (52, 43): [6.31, 21.49], (63, 52): [5.21, 27.00],
        (73, 61): [20.51, 27.85], (75, 61): [3.67], (76, 63): [4.31, 17.48], (79, 64): [17.00], (81, 67): [12.22],
        (91, 75): [3.00, 24.79], (91, 76): [3.58, 9.59, 18.20, 28.62], (93, 76): [2.36, 15.54],
        (97, 79): [1.70, 27.70], (100, 81): [0], (103, 84): [1.07, 20.72]}
meng = {(k[0], k[1], a) for k, v in MENG.items() for a in v}
print('Meng: rows', len(MENG), 'angles', len(meng))
ours = rows[0.221]
def match(k):
    return any(m[0] == k[0] and m[1] == k[1] and abs(m[2] - k[2]) < 0.01 for m in meng)
for k in sorted(ours):
    L1, L2 = ours[k]
    d = li * math.sqrt(k[1]) - lg * math.sqrt(k[0])
    if not match(k):
        print('ours, not in Meng:', k, f'Delta = {d:+.3f} A')
for m in sorted(meng):
    if not any(k[0] == m[0] and k[1] == m[1] and abs(k[2] - m[2]) < 0.01 for k in ours):
        print('Meng, not in ours:', m)

# The same list from the package's enumeration (not from the Eisenstein search above): isotropic matches with
# graphene cells n1 <= 103 (L_G < 25 A), spectral tolerance 5% (above every |Delta| / L_G of the table), then the
# length criterion of the table applied to them.
if __name__ == '__main__':
    import os, sys
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
    from supercell_count.core import enumerate_matches, cell_area
    G, IR = (lg, lg, 120.0), (li, li, 120.0)
    a1 = cell_area(*G)
    enum = set()
    for x in enumerate_matches(G, IR, 0.05, 103.5 * a1):
        if not x.isotropic:
            continue
        n1 = round(x.area / a1)
        n2 = round(abs(x.N[0][0] * x.N[1][1] - x.N[0][1] * x.N[1][0]))
        if abs(li * math.sqrt(n2) - lg * math.sqrt(n1)) > 0.221:
            continue
        ang = (-x.theta) % 60
        if ang > 30 + 1e-9:
            continue
        enum.add((n1, n2, round(ang, 4)))
    eis = set(rows[0.221])
    print(f'package enumeration: {len(enum)} configurations; same set as the Eisenstein search: {enum == eis}')
    if enum != eis:
        print('  only in enumeration:', sorted(enum - eis))
        print('  only in Eisenstein search:', sorted(eis - enum))
