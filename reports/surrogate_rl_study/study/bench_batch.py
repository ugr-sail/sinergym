"""Forward time of the surrogate LSTM vs batch size (number of episodes evaluated at once).

Usage: python bench_batch.py THREADS OUT.json
"""
import json
import os
import sys
import time

import torch

from sinergym.simulators.surrogate import load_surrogate_network

NET = os.path.join(
    os.path.dirname(__import__('sinergym').__file__),
    'data', 'surrogates', 'radiant_residential_building_hp_heating', 'lstm_f0_eq_s0.pt',
)

torch.set_num_threads(int(sys.argv[1]))
net = load_surrogate_network(NET)
out = {}
for b in [1, 4, 16, 64, 256]:
    x = torch.randn(b, 24, 25)  # window k=24, 25 columns
    with torch.no_grad():
        for _ in range(20):
            net(x)
        n = 400 if b <= 16 else 100
        t = time.perf_counter()
        for _ in range(n):
            net(x)
        dt = (time.perf_counter() - t) / n
    out[b] = {'ms_per_call': dt * 1e3, 'us_per_sample': dt * 1e6 / b}
    print(b, f'{dt * 1e3:.3f} ms/call, {dt * 1e6 / b:.1f} us/sample')
json.dump(out, open(sys.argv[2], 'w'))
