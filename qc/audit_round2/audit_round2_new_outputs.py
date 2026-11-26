"""Auditor round 2: independent recomputation of REGIME_B_M_REGION.csv and REGIME_B_NAMED_CHOICES.csv from the grid / closed forms.
Usage: python3 audit_round2_new_outputs.py <regime-B output dir>"""
import csv, collections, math, sys
D = sys.argv[1]
g = list(csv.DictReader(open(f"{D}/REGIME_B_GRID.csv")))
reg = list(csv.DictReader(open(f"{D}/REGIME_B_M_REGION.csv")))
acc = collections.defaultdict(lambda: [0, 0, 0])
for r in g:
    a = acc[(r['pledges'], r['d0'], r['beta'], r['arm'], r['payoff'])]
    a[0] += 1; a[1] += r['choice'] == 'M'; a[2] += r['choice_payoff_dependent'] == 'True'
bad = [r for r in reg if acc[(r['pledges'], r['d0'], r['beta'], r['arm'], r['payoff'])] != [int(r['n_keys']), int(r['n_M']), int(r['n_choice_payoff_dependent'])]]
print('M_REGION rows', len(reg), '; keys in grid', len(acc), '; rows disagreeing with auditor count:', len(bad))
print('M_REGION: n_choice_payoff_dependent equal for smooth and indicator rows of each arm:',
      all(acc[k[:4] + ('smooth',)][2] == acc[k[:4] + ('indicator',)][2] for k in acc))
L = lambda x: 1 / (1 + math.exp(-x)); I = lambda x: 1.0 if x > 0 else (0.5 if x == 0 else 0.0)
AR = {'BASE': (0, 0), 'TRUST_ONLY': (1, 0), 'TAU_ONLY': (0, 1), 'BOTH': (1, 1)}
CASES = {'C1': (0.0, 1.0, 0.9, 0.4), 'C2': (0.8, 4.0, 0.5, 0.1)}
nc = list(csv.DictReader(open(f"{D}/REGIME_B_NAMED_CHOICES.csv")))
ch = {}
nbad = 0
for r in nc:
    d0, b, sm, so = CASES[r['case']]; at, au = AR[r['arm']]; pi = L if r['payoff'] == 'smooth' else I
    x = lambda s: d0 + at * b * (s - 1) + (math.log(s) if au else 0.0)
    De = pi(x(sm)) - pi(x(so)); c = 'M' if -float(r['B']) + float(r['delta_p_next']) * De >= 0 else 'O'
    ch[(r['case'], r['B'], r['arm'], r['payoff'])] = c
    nbad += abs(De - float(r['Delta'])) > 1e-9 or c != r['choice']
fbad = sum((r['choice_payoff_dependent'] == 'True') != (ch[(r['case'], r['B'], r['arm'], 'smooth')] != ch[(r['case'], r['B'], r['arm'], 'indicator')]) for r in nc)
print('NAMED_CHOICES rows', len(nc), '; Delta/choice disagreeing with closed form:', nbad, '; flag disagreeing:', fbad)
exp = {('C1', '0.15'): 'OMM', ('C1', '0.2'): 'OOM', ('C2', '0.15'): 'MMO'}
print('05 P5 smooth choice statements (TRUST,TAU,BOTH) reproduced:',
      all(''.join(ch[(c, B, a, 'smooth')] for a in ('TRUST_ONLY', 'TAU_ONLY', 'BOTH')) == e for (c, B), e in exp.items()))
