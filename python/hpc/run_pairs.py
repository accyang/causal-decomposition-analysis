# -*- coding: utf-8 -*-
"""Run the original causal decomposition on many pairs on one GPU - a shard of
a larger job (one process per GPU).

    python run_pairs.py pairs.npz out_dir [--rnoise 0.35] [--ne 1000]
                        [--shard I --nshards N] [--chunk 64] [--device 0]

pairs.npz: arrays a (P, n) and b (P, n) - pair p is (a[p], b[p]), series 1
first - and optionally id (P,). All pairs in one file have the same length;
use one file per length. Pairs p with p % N == I belong to shard I.

Output: out_dir/shard_I.npz with id, cm (P_I, numImf-1, 4) and, as a
convenience, a one-number summary per pair: the IMF with the largest
abs12 + abs21 (imf) and its reading (dirn: +1 for 1 -> 2, -1 for 2 -> 1, 0
when both absolute strengths are below the 0.05 floor). The summary is not
part of the published method; cm is. Pairs are processed in chunks of --chunk and
written after every chunk, so a job cut by the time limit resumes where it
stopped when resubmitted.
"""
import argparse, os, sys, time
import numpy as np
try:
    from causaldecomp import gpu
except ImportError:                    # running from a checkout, not installed
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from causaldecomp import gpu


def call(cm, floor=0.05):
    tot = cm[:, 2] + cm[:, 3]
    i = int(np.argmax(tot))
    if cm[i, 2] < floor and cm[i, 3] < floor:
        return 0, i + 1
    return (1 if cm[i, 0] > 0.5 else -1), i + 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('pairs'); ap.add_argument('out')
    ap.add_argument('--rnoise', type=float, default=0.35)
    ap.add_argument('--ne', type=int, default=1000)
    ap.add_argument('--shard', type=int, default=int(os.environ.get('SLURM_PROCID', 0)))
    ap.add_argument('--nshards', type=int, default=int(os.environ.get('SLURM_NTASKS', 1)))
    ap.add_argument('--chunk', type=int, default=64)
    ap.add_argument('--device', type=int, default=0)
    a = ap.parse_args()
    Z = np.load(a.pairs)
    A, B = Z['a'], Z['b']
    ids = Z['id'] if 'id' in Z.files else np.arange(len(A))
    mine = np.arange(len(A))[a.shard::a.nshards]
    os.makedirs(a.out, exist_ok=True)
    fn = os.path.join(a.out, f'shard_{a.shard}.npz')
    done_id, done_cm = [], []
    if os.path.exists(fn):                                    # resume
        with np.load(fn) as R:                                # closed before it is replaced
            done_id, done_cm = list(R['id']), list(R['cm'])
    todo = [p for p in mine if ids[p] not in set(done_id)]
    cu = gpu.device(a.device)
    print(f'noise: {gpu.E.noise_source(A.shape[1] * a.ne)}', flush=True)
    print(f'shard {a.shard}/{a.nshards} on {cu.name}: {len(todo)} of {len(mine)} pairs to do, n = {A.shape[1]}', flush=True)
    t0 = time.time()
    for c0 in range(0, len(todo), a.chunk):
        blk = todo[c0:c0 + a.chunk]
        cms = gpu.causal_decomposition_batch([(A[p], B[p]) for p in blk], a.rnoise, a.ne, dev=a.device)
        done_id += [ids[p] for p in blk]; done_cm += cms
        calls = np.array([call(c) for c in done_cm])
        tmp = fn + '.tmp.npz'
        np.savez(tmp, id=np.array(done_id), cm=np.stack(done_cm), dirn=calls[:, 0], imf=calls[:, 1],
                 rnoise=a.rnoise, ne=a.ne)
        os.replace(tmp, fn)
        print(f'  {len(done_id)}/{len(mine)} pairs, {time.time() - t0:.0f} s', flush=True)


if __name__ == '__main__':
    main()
