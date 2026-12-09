"""Shortest Path Blitz solver.

Reads the single case in /input/<id>.in and writes exact answers to
/output/<id>.out. Strategy, chosen from the case shape:
- packed-key heap Dijkstra per distinct source (edge and heap entries
  are single ints: weight<<15|node, distance<<15|node), stopping once
  every target of that source is settled;
- cyclic-bucket Dial when all weights are small (<=128);
- bounded bidirectional Dijkstra per distinct pair when there are few
  pairs or queries repeat heavily, with an SSSP fallback if a search
  exceeds its pop budget;
- dict distances when there are many sources with small reach.
Parsing uses the standard library JSON C scanner over the digit grid,
which is much faster than splitting and converting token by token.
"""
from os import listdir
from sys import argv
from _heapq import heappush, heappop
from _bisect import insort_right as insort
from _json import make_scanner


class _Ctx:
    object_hook = None
    object_pairs_hook = None
    parse_int = int
    parse_float = float
    parse_constant = float
    strict = True
    memo = {}


_scan = make_scanner(_Ctx())
INF = 1 << 62


def solve(data):
    text = data.decode()
    nums = _scan('[' + text[:-1].replace(' ', ',').replace('\n', ',') + ']', 0)[0]
    n, m, q = nums[0], nums[1], nums[2]
    base = 3 + 3 * m
    ans = [-1] * q
    if m == 0:
        it = iter(nums[3:])
        for i, (a, b) in enumerate(zip(it, it)):
            if a == b:
                ans[i] = 0
        return ans
    pair_mode = q <= 3000 or q > 3 * n
    adj = [[] for _ in range(n)]
    radj = [[] for _ in range(n)] if pair_mode else None
    it = iter(nums[3:base])
    if pair_mode:
        for u, v, w in zip(it, it, it):
            adj[u].append(w << 15 | v)
            radj[v].append(w << 15 | u)
        pairs = {}
        it = iter(nums[base:])
        for i, (a, b) in enumerate(zip(it, it)):
            k = a << 15 | b
            e = pairs.get(k)
            if e is None:
                pairs[k] = [i]
            else:
                e.append(i)
        if len(pairs) <= 2500:
            return run_pairs(adj, radj, pairs, ans, n)
        groups = {}
        for k, idxs in pairs.items():
            e = groups.get(k >> 15)
            if e is None:
                groups[k >> 15] = idxs[:]
            else:
                e.extend(idxs)
    else:
        for u, v, w in zip(it, it, it):
            adj[u].append(w << 15 | v)
        groups = {}
        it = iter(nums[base:])
        for i, (a, b) in enumerate(zip(it, it)):
            e = groups.get(a)
            if e is None:
                groups[a] = [i]
            else:
                e.append(i)
    maxw = max(nums[5:base:3])
    many_sources = len(groups) > 40
    if m * 2 < 3 * n and max(map(len, adj)) <= 64:
        sssp = dijk_sorted
    elif m * 5 > 9 * n:
        sssp = dijk_list_skip
    else:
        sssp = dijk_list
    for src, idxs in groups.items():
        tgts = set(nums[base + 2 * i + 1] for i in idxs)
        if maxw <= 128:
            dist = dial(adj, n, src, tgts, maxw)
        elif many_sources:
            dist = dijk_dict(adj, src, tgts)
            for i in idxs:
                d = dist.get(nums[base + 2 * i + 1])
                if d is not None:
                    ans[i] = d
            continue
        else:
            dist = sssp(adj, n, src, tgts)
        for i in idxs:
            d = dist[nums[base + 2 * i + 1]]
            if d < INF:
                ans[i] = d
    return ans


def dijk_list(adj, n, s, tgts):
    # state: 0 unseen, 1 target, 2 settled, 3 settled target
    dist = [INF] * n
    dist[s] = 0
    heap = [s]
    state = bytearray(n)
    rem = len(tgts)
    for t in tgts:
        state[t] = 1
    push = heappush
    pop = heappop
    while heap:
        key = pop(heap)
        u = key & 32767
        st = state[u]
        if st > 1:
            continue
        state[u] = st + 2
        d = key >> 15
        if st:
            rem -= 1
            if not rem:
                break
        for e in adj[u]:
            v = e & 32767
            nd = d + (e >> 15)
            if nd < dist[v]:
                dist[v] = nd
                push(heap, nd << 15 | v)
    return dist


def dijk_list_skip(adj, n, s, tgts):
    # denser graphs: many relaxations land on settled nodes, skip them early
    dist = [INF] * n
    dist[s] = 0
    heap = [s]
    state = bytearray(n)
    rem = len(tgts)
    for t in tgts:
        state[t] = 1
    push = heappush
    pop = heappop
    while heap:
        key = pop(heap)
        u = key & 32767
        st = state[u]
        if st > 1:
            continue
        state[u] = st + 2
        d = key >> 15
        if st:
            rem -= 1
            if not rem:
                break
        for e in adj[u]:
            v = e & 32767
            if state[v] > 1:
                continue
            nd = d + (e >> 15)
            if nd < dist[v]:
                dist[v] = nd
                push(heap, nd << 15 | v)
    return dist


def dijk_sorted(adj, n, s, tgts):
    # chain-like graphs keep a tiny frontier: a sorted list beats a heap
    dist = [INF] * n
    dist[s] = 0
    heap = [s]
    state = bytearray(n)
    rem = len(tgts)
    for t in tgts:
        state[t] = 1
    while heap:
        key = heap.pop(0)
        u = key & 32767
        st = state[u]
        if st > 1:
            continue
        state[u] = st + 2
        d = key >> 15
        if st:
            rem -= 1
            if not rem:
                break
        for e in adj[u]:
            v = e & 32767
            if state[v] > 1:
                continue
            nd = d + (e >> 15)
            if nd < dist[v]:
                dist[v] = nd
                insort(heap, nd << 15 | v)
    return dist


def dijk_dict(adj, s, tgts):
    dist = {s: 0}
    heap = [s]
    settled = set()
    rem = len(tgts)
    push = heappush
    pop = heappop
    get = dist.get
    while heap:
        key = pop(heap)
        u = key & 32767
        if u in settled:
            continue
        settled.add(u)
        d = key >> 15
        if u in tgts:
            rem -= 1
            if not rem:
                break
        for e in adj[u]:
            v = e & 32767
            nd = d + (e >> 15)
            if nd < get(v, INF):
                dist[v] = nd
                push(heap, nd << 15 | v)
    return dist


def dial(adj, n, s, tgts, maxw):
    width = maxw + 1
    buckets = [[] for _ in range(width)]
    dist = [INF] * n
    dist[s] = 0
    state = bytearray(n)
    rem = len(tgts)
    for t in tgts:
        state[t] = 1
    buckets[0].append(s)
    heap = [0]
    push = heappush
    pop = heappop
    while heap and rem:
        cur = pop(heap)
        bucket = buckets[cur % width]
        while bucket:
            u = bucket.pop()
            st = state[u]
            if st > 1:
                continue
            state[u] = st + 2
            if st:
                rem -= 1
                if not rem:
                    break
            for e in adj[u]:
                v = e & 32767
                if state[v] > 1:
                    continue
                nd = cur + (e >> 15)
                if nd < dist[v]:
                    dist[v] = nd
                    bk = buckets[nd % width]
                    if not bk:
                        push(heap, nd)
                    bk.append(v)
    return dist


def bidir(adj, radj, s, t, cap=8000):
    if s == t:
        return 0
    df = {s: 0}
    dr = {t: 0}
    hf = [s]
    hr = [t]
    sf = set()
    sr = set()
    mu = INF
    pops = 0
    push = heappush
    pop = heappop
    while hf and hr:
        if (hf[0] >> 15) + (hr[0] >> 15) >= mu:
            break
        pops += 1
        if pops > cap:
            return None
        if hf[0] <= hr[0]:
            key = pop(hf)
            u = key & 32767
            if u in sf:
                continue
            sf.add(u)
            d = key >> 15
            other = dr.get(u)
            if other is not None and d + other < mu:
                mu = d + other
            for e in adj[u]:
                v = e & 32767
                nd = d + (e >> 15)
                if nd < df.get(v, INF):
                    df[v] = nd
                    push(hf, nd << 15 | v)
                    other = dr.get(v)
                    if other is not None and nd + other < mu:
                        mu = nd + other
        else:
            key = pop(hr)
            u = key & 32767
            if u in sr:
                continue
            sr.add(u)
            d = key >> 15
            other = df.get(u)
            if other is not None and d + other < mu:
                mu = d + other
            for e in radj[u]:
                v = e & 32767
                nd = d + (e >> 15)
                if nd < dr.get(v, INF):
                    dr[v] = nd
                    push(hr, nd << 15 | v)
                    other = df.get(v)
                    if other is not None and nd + other < mu:
                        mu = nd + other
    return -1 if mu >= INF else mu


def run_pairs(adj, radj, pairs, ans, n):
    done_src = set()
    fails = 0
    by_src = None
    for k, idxs in pairs.items():
        s = k >> 15
        t = k & 32767
        if s in done_src:
            continue
        r = None if fails >= 2 else bidir(adj, radj, s, t)
        if r is None:
            fails += 1
            done_src.add(s)
            if by_src is None:
                by_src = {}
                for k2, ix2 in pairs.items():
                    e = by_src.get(k2 >> 15)
                    if e is None:
                        by_src[k2 >> 15] = [(k2 & 32767, ix2)]
                    else:
                        e.append((k2 & 32767, ix2))
            lst = by_src[s]
            tgts = set(t2 for t2, _ in lst)
            if len(by_src) > 40:
                dist = dijk_dict(adj, s, tgts)
                for t2, ix in lst:
                    d = dist.get(t2)
                    if d is not None:
                        for i in ix:
                            ans[i] = d
            else:
                dist = dijk_list(adj, n, s, tgts)
                for t2, ix in lst:
                    d = dist[t2]
                    if d < INF:
                        for i in ix:
                            ans[i] = d
        else:
            for i in idxs:
                ans[i] = r
    return ans


def main():
    try:
        name = listdir('/input')[0]
        inp = '/input/' + name
        out = '/output/' + name.rsplit('.', 1)[0] + '.out'
    except OSError:
        inp = argv[1]
        out = argv[2]
    with open(inp, 'rb') as f:
        data = f.read()
    ans = solve(data)
    with open(out, 'w') as f:
        f.write('\n'.join(map(str, ans)) + '\n')


main()
