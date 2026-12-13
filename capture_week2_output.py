from pathlib import Path
import numpy as np
from week2 import read_record, windows, td_features

p = Path('tmp/pdfs')
p.mkdir(parents=True, exist_ok=True)
x, starts = read_record(Path('data/source/data/a_30 extor.csv'))
start = int(starts[1])
segment = x[start + 1500:start + 3500]
w = windows(segment)
f = np.stack([td_features(v) for v in w])
lines = ['Python execution | a_30 extor.csv | trial #01',
         f'sampling_rate = 1000 Hz', 'segment_start = mark + 1500 samples',
         f'segment.shape = {segment.shape}', f'windows.shape = {w.shape}',
         f'features.shape = {f.shape}',
         f'window_start_offsets = {list(range(0, 1801, 100))}',
         f'finite_features = {np.isfinite(f).all()}']
(p / 'window_output.txt').write_text('\n'.join(lines), encoding='utf-8')
print('\n'.join(lines))
