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
