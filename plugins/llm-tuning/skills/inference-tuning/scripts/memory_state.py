"""Does this PC's memory flip between a fast and a slow state while idle? (Windows or Linux, needs numpy)

  python memory_state.py watch 60                       one fresh process per second times a one-core memory copy and plain arithmetic
  python memory_state.py hold fast --split 16.7         wait for the fast state, print OK, then keep one core busy so that it stays (Ctrl+C ends it)

Run `watch` on an idle PC with no model loaded. Two separate groups of copy times with unchanged arithmetic = two memory states.
`hold` needs a limit in ms between the groups; `watch` suggests one. --probe-core and --hold-core pick the cores (hold on an efficiency core).
Start `hold`, wait for OK, then start the server, and keep `hold` running."""
import argparse, json, os, subprocess, sys, time
import numpy as np

def pin(core):
    if core is None: return
    if os.name == 'nt':
        import ctypes
        k = ctypes.WinDLL('kernel32'); k.GetCurrentProcess.restype = ctypes.c_void_p; k.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        if not k.SetProcessAffinityMask(k.GetCurrentProcess(), 1 << core): sys.exit(f'cannot pin to core {core}')
    else: os.sched_setaffinity(0, {core})

def buffers(): return np.ones(256 << 20, np.uint8), np.zeros(64 << 20, np.uint8)
def copy_ms(b, c):
    best = 1e9
    for _ in range(3):
        t = time.perf_counter()
        for i in range(4): np.copyto(c, b[i * c.size:(i + 1) * c.size])
        best = min(best, time.perf_counter() - t)
    return best * 1000
def arith_ms():
    t = time.perf_counter(); x = 0
    for i in range(1_000_000): x = (x * 31 + i) & 0xffffffff
    return (time.perf_counter() - t) * 1000

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument('mode', choices=['watch', 'hold', 'probe']); p.add_argument('what', nargs='?', default='60'); p.add_argument('--split', type=float)
p.add_argument('--probe-core', type=int, default=4); p.add_argument('--hold-core', type=int); a = p.parse_args()

if a.mode == 'probe':
    pin(a.probe_core); print(json.dumps([copy_ms(*buffers()), arith_ms()]))
elif a.mode == 'watch':
    t0 = time.time(); R = []
    while time.time() - t0 < float(a.what):
        s = time.time() - t0; r = json.loads(subprocess.run([sys.executable, os.path.abspath(__file__), 'probe', '--probe-core', str(a.probe_core)], capture_output=True, text=True, check=True).stdout)
        R.append(r); print(f'{s:5.0f} s   copy {r[0]:6.1f} ms   arithmetic {r[1]:5.0f} ms', flush=True); time.sleep(.3)
    v = sorted(r[0] for r in R); k = max(2, len(v) // 10); cut = [(v[i + 1] / v[i], i) for i in range(k - 1, len(v) - k)]      # both groups hold at least 10% of the samples
    g, i = max(cut) if cut else (1, 0); lo, hi = v[:i + 1], v[i + 1:]
    if g > 1.05: print(f'TWO STATES: {len(lo)} samples near {np.median(lo):.1f} ms, {len(hi)} near {np.median(hi):.1f} ms (x{np.median(hi) / np.median(lo):.2f}); use --split {(v[i] + v[i + 1]) / 2:.1f}')
    else: print(f'one state seen: {v[0]:.1f} to {v[-1]:.1f} ms. It may be frozen by a busy program, or this PC does not flip.')
else:
    if a.what not in ('fast', 'slow') or not a.split: sys.exit('usage: hold fast|slow --split MS')
    pin(a.probe_core); b, c = buffers(); t0 = time.time(); n = 0
    while True:
        v = copy_ms(b, c); n += 1
        if ('slow' if v > a.split else 'fast') == a.what: break
        if time.time() - t0 > 180: sys.exit(f'state {a.what} not seen in 180 s; is a program keeping the PC busy?')
        time.sleep(1)                                                                                                       # the state only changes while the PC idles
    del b, c; pin(a.hold_core); print(f'OK {a.what} ({v:.1f} ms, try {n}); holding', flush=True)
    try:
        while True: pass
    except KeyboardInterrupt: pass
