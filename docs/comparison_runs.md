This detects everything correctly, but a lot of false positives (4/4, 75 FP):
- delta encoding
- no zero-dm
- no channel mitigation
- no veto dm

This detects everything correctly, but a lot of false positives (4/4, 71 FP):
- delta encoding
- no zero-dm
- channel mitigation (8192 window size, 5 sigma)
- no veto dm

This misses a low DM pulse, but many less false positives (3/4, 27 FP):
- delta encoding
- zero-dm (threhold 3)
- channel mitigation (8192 window size, 5 sigma)
- no veto dm

This misses a low DM pulse, but many less false positives (3/4, 27 FP):
- delta encoding
- no zero-dm
- channel mitigation (8192 window size, 5 sigma)
- veto dm (100ms, 500 DM)
