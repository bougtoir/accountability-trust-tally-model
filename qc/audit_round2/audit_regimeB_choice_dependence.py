"""Auditor check: is every M/O choice that differs between smooth and indicator payoffs flagged in REGIME_B_GRID.csv?
Usage: python3 audit_regimeB_choice_dependence.py <REGIME_B_GRID.csv>"""
import csv, collections, sys
rows = list(csv.DictReader(open(sys.argv[1])))
key = lambda r: (r['pledges'], r['d0'], r['beta'], r['arm'], r['B'], r['delta_p_next'])
d = collections.defaultdict(dict)
for r in rows: d[key(r)][r['payoff']] = r
diff = [k for k, v in d.items() if v['smooth']['choice'] != v['indicator']['choice']]
unflag_arm = [k for k in diff if d[k]['smooth']['arm_sign_payoff_dependent'] != 'True']
unflag = [k for k in unflag_arm if d[k]['smooth']['payoff_dependent_BOTH_vs_single'] != 'True']
print('grid keys', len(d), '; choice differs between payoffs:', len(diff))
print('choice differs but arm_sign_payoff_dependent False:', len(unflag_arm))
print('choice differs and BOTH flags False:', len(unflag))
for k in unflag[:8]:
    s, i = d[k]['smooth'], d[k]['indicator']
    print(k, 'smooth Delta', s['Delta'], 'D', s['D'], s['choice'], '| indicator Delta', i['Delta'], 'D', i['D'], i['choice'], '| flags', s['payoff_dependent_BOTH_vs_single'], s['arm_sign_payoff_dependent'])
print(collections.Counter((k[0], k[3]) for k in unflag).most_common(12))
if 'choice_payoff_dependent' in rows[0]:
    # round 2: the new column must equal the auditor's own comparison on both payoff rows of every key
    bad = [k for k, v in d.items() for pf in ('smooth', 'indicator')
           if (v[pf]['choice_payoff_dependent'] == 'True') != (v['smooth']['choice'] != v['indicator']['choice'])]
    print('round2: keys where choice_payoff_dependent disagrees with auditor recomputation:', len(bad), bad[:5])
    still = [k for k in diff if d[k]['smooth']['choice_payoff_dependent'] != 'True' and d[k]['smooth']['arm_sign_payoff_dependent'] != 'True' and d[k]['smooth']['payoff_dependent_BOTH_vs_single'] != 'True']
    print('round2: payoff-dependent choices with no flag of any kind:', len(still))
    # recompute Delta and choice independently of theory.py (closed forms), both payoffs
    import math
    def L(x): return 0.0 if x == -math.inf else 1/(1+math.exp(-x))
    def I(x): return 1.0 if x > 0 else (0.5 if x == 0 else 0.0)
    def xA(s, d0, b, at, au): return d0 + at*b*(s-1) + ((math.log(s) if s > 0 else -math.inf) if au else 0.0)
    AR = {'BASE': (0, 0), 'TRUST_ONLY': (1, 0), 'TAU_ONLY': (0, 1), 'BOTH': (1, 1)}
    def dist(name, which):
        if name == 'P6_lottery': return [(0.5, 1.0)] if which == 'M' else [(0.0, 0.5), (1.0, 0.5)]
        _, m, o = name.split('_'); return [(float(m if which == 'M' else o), 1.0)]
    nbad = 0
    for r in rows:
        d0, b = float(r['d0']), float(r['beta']); at, au = AR[r['arm']]; pi = L if r['payoff'] == 'smooth' else I
        E = lambda w: sum(q*pi(xA(s, d0, b, at, au)) for s, q in dist(r['pledges'], w))
        Dl = E('M') - E('O'); ch = 'M' if -float(r['B']) + float(r['delta_p_next'])*Dl >= 0 else 'O'
        nbad += abs(Dl - float(r['Delta'])) > 1e-9 or ch != r['choice']
    print('round2: grid rows whose Delta/choice disagree with auditor closed form:', nbad)
