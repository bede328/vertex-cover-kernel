# Minimum vertex cover, exact, for batches of graphs (N <= 40, T <= 64).
#
# Method: split each graph into connected components.  Per component,
# dispatch by density:
#   * dense / high minimum degree: maximum clique on the complement graph
#     (bitmask branch-and-bound with greedy colouring bound, Tomita-style);
#     vertex cover = k - omega(complement).
#   * sparse: maximum independent set by branch-and-reduce (isolated/leaf
#     reductions, branch on a maximum-degree vertex) pruned by a greedy
#     clique-cover upper bound, with a node budget; if the budget is
#     exceeded, fall back to the complement-clique search.
# Both searches are exact; the dispatch only chooses which proves the
# optimum faster.  Vertex cover = k - alpha(component).
import os
import sys

BIT = [1 << i for i in range(40)]


class _Abort(Exception):
    pass


def _mis_cover(adj, mask, budget):
    """Size of a maximum independent set of `mask`, or raise _Abort."""
    nodes = [0]

    def cover_bound(m):
        # Greedy partition into cliques: an upper bound on alpha.
        c = 0
        while m:
            c += 1
            lsb = m & -m
            v = lsb.bit_length() - 1
            m ^= lsb
            cand = m & adj[v]
            while cand:
                lsb = cand & -cand
                u = lsb.bit_length() - 1
                m ^= lsb
                cand &= adj[u]
        return c

    def f(mask, limit):
        # alpha(mask); may return any value <= limit if alpha <= limit.
        nodes[0] += 1
        if nodes[0] > budget:
            raise _Abort
        cnt = 0
        while mask:
            m = mask
            bv = -1
            bd = -1
            leaf = -1
            while m:
                lsb = m & -m
                v = lsb.bit_length() - 1
                m ^= lsb
                d = (adj[v] & mask).bit_count()
                if d <= 1:
                    leaf = v
                    break
                if d > bd:
                    bd = d
                    bv = v
            if leaf >= 0:
                cnt += 1
                mask &= ~(adj[leaf] | BIT[leaf])
                continue
            if cnt + cover_bound(mask) <= limit:
                return limit
            bit = BIT[bv]
            a = 1 + f(mask & ~(adj[bv] | bit), limit - cnt - 1)
            if cnt + a > limit:
                limit = cnt + a
            b = f(mask & ~bit, limit - cnt)
            return cnt + (a if a > b else b)
        return cnt

    return f(mask, -1)


def _mcq_complement(adj, mask):
    """Size of a maximum clique of the complement of `mask` (= alpha)."""
    hadj = [0] * 40
    m = mask
    while m:
        lsb = m & -m
        v = lsb.bit_length() - 1
        m ^= lsb
        hadj[v] = mask ^ adj[v] ^ lsb
    # Greedy independent set (natural order) as an initial lower bound.
    taken = 0
    lb = 0
    m = mask
    while m:
        lsb = m & -m
        v = lsb.bit_length() - 1
        m ^= lsb
        if not adj[v] & taken:
            taken |= lsb
            lb += 1
    best = [lb]

    def expand(P, depth):
        order = []
        colors = []
        color = 0
        p = P
        oa = order.append
        ca = colors.append
        while p:
            color += 1
            avail = p
            while avail:
                lsb = avail & -avail
                v = lsb.bit_length() - 1
                oa(v)
                ca(color)
                p ^= lsb
                avail &= ~(hadj[v] | lsb)
        b = best[0]
        for i in range(len(order) - 1, -1, -1):
            if depth + colors[i] <= b:
                return
            v = order[i]
            new_p = P & hadj[v]
            if new_p:
                expand(new_p, depth + 1)
                b = best[0]
            elif depth + 1 > b:
                b = depth + 1
                best[0] = b
            P ^= BIT[v]

    expand(mask, 0)
    return best[0]


def _is_bipartite(adj, mask):
    seen = [0, 0]
    rem = mask
    while rem:
        frontier = rem & -rem
        seen[0] |= frontier
        rem ^= frontier
        cur = 0
        while frontier:
            expand = 0
            fr = frontier
            while fr:
                lsb = fr & -fr
                expand |= adj[lsb.bit_length() - 1]
                fr ^= lsb
            expand &= mask
            if expand & seen[cur]:
                return False
            frontier = expand & ~seen[cur ^ 1]
            seen[cur ^ 1] |= frontier
            rem &= ~frontier
            cur ^= 1
    return True


def _solve_component(adj, mask, deg_sum, deg_min):
    k = mask.bit_count()
    if k <= 2:
        return k - 1
    avg = deg_sum / k
    if avg >= 6.0:
        # Dense bipartite graphs are proved faster by the clique-cover
        # bound (it partitions into edges); everything else dense goes
        # to the complement-clique search.
        if not _is_bipartite(adj, mask):
            return k - _mcq_complement(adj, mask)
    elif deg_min >= 3 and avg >= 4.0:
        return k - _mcq_complement(adj, mask)
    try:
        return k - _mis_cover(adj, mask, 64)
    except _Abort:
        return k - _mcq_complement(adj, mask)


def solve_graph(n, adj):
    active = 0
    degs = [0] * n
    for v in range(n):
        d = adj[v].bit_count()
        if d:
            degs[v] = d
            active |= BIT[v]
    total = 0
    remaining = active
    while remaining:
        # Flood-fill one connected component.
        comp = remaining & -remaining
        frontier = comp
        while frontier:
            expand = 0
            fr = frontier
            while fr:
                lsb = fr & -fr
                expand |= adj[lsb.bit_length() - 1]
                fr ^= lsb
            frontier = expand & remaining & ~comp
            comp |= frontier
        remaining ^= comp
        # Degree statistics of this component, for dispatch.
        deg_sum = 0
        deg_min = 99
        m = comp
        while m:
            lsb = m & -m
            d = degs[lsb.bit_length() - 1]
            m ^= lsb
            deg_sum += d
            if d < deg_min:
                deg_min = d
        total += _solve_component(adj, comp, deg_sum, deg_min)
    return total


def solve_data(data):
    nums = list(map(int, data.split()))
    if not nums:
        return ""
    ans = []
    i = 1
    bit = BIT
    for _ in range(nums[0]):
        n = nums[i]
        m = nums[i + 1]
        i += 2
        adj = [0] * n
        us = nums[i:i + 2 * m:2]
        vs = nums[i + 1:i + 2 * m:2]
        i += 2 * m
        for u, v in zip(us, vs):
            adj[u] |= bit[v]
            adj[v] |= bit[u]
        ans.append(str(solve_graph(n, adj)))
    return "\n".join(ans) + "\n"


def main():
    indir = os.environ.get("MAKEFUN_INPUT_DIR")
    outdir = os.environ.get("MAKEFUN_OUTPUT_DIR")
    if indir is None and os.path.isdir("/input"):
        indir = "/input"
        if outdir is None:
            outdir = "/output"
    if indir:
        try:
            names = os.listdir(indir)
        except OSError:
            names = []
        done = False
        for name in names:
            if name.endswith(".in"):
                with open(os.path.join(indir, name), "rb") as fh:
                    out = solve_data(fh.read())
                path = os.path.join(outdir or "/output", name[:-3] + ".out")
                try:
                    with open(path, "w") as fh:
                        fh.write(out)
                except OSError:
                    os.makedirs(os.path.dirname(path), exist_ok=True)
                    with open(path, "w") as fh:
                        fh.write(out)
                done = True
        if done:
            return
    data = sys.stdin.buffer.read()
    sys.stdout.write(solve_data(data))


if __name__ == "__main__":
    main()
