"""Compiled kernels. They release the GIL, so that threads run them in parallel on every Python version.

Columns are *positions*: labels that survived the first scan, renumbered by ascending support. Rows are in time order.
"""

import numpy as np
from numba import njit

OFF = -1                                             # value of a temporal constraint that is not used


@njit(nogil=True, cache=True)
def canonical(indptr, labels, degrees, order, numLabels):
    """Rows in ``order``, without zero degrees; a label repeated in a row keeps its largest degree."""
    seen = np.full(numLabels, -1, np.int64)
    outPtr = np.empty(len(order) + 1, np.int64)
    outLabels, outDegrees = np.empty(len(labels), np.int32), np.empty(len(labels), np.int32)
    outPtr[0] = top = 0
    for k in range(len(order)):
        begin = top
        for e in range(indptr[order[k]], indptr[order[k] + 1]):
            label, degree = labels[e], degrees[e]
            if degree <= 0:
                continue
            at = seen[label]
            if at >= begin:
                outDegrees[at] = max(outDegrees[at], degree)
            else:
                seen[label] = top
                outLabels[top], outDegrees[top] = label, degree
                top += 1
        outPtr[k + 1] = top
    return outPtr, outLabels[:top].copy(), outDegrees[:top].copy()


@njit(nogil=True, cache=True)
def labelStatistics(indptr, labels, degrees, numLabels, stamps, start, maxIAT):
    """Support, number of rows, periodicity and periodic support of every label."""
    support, count = np.zeros(numLabels, np.int64), np.zeros(numLabels, np.int64)
    period, periodic = np.zeros(numLabels, np.int64), np.zeros(numLabels, np.int64)
    last = np.full(numLabels, start, np.int64)
    timed = len(stamps) > 0
    for row in range(len(indptr) - 1):
        for e in range(indptr[row], indptr[row + 1]):
            label = labels[e]
            if timed:
                gap = stamps[row] - last[label]
                period[label] = max(period[label], gap)
                if count[label] and gap <= maxIAT:
                    periodic[label] += 1
                last[label] = stamps[row]
            support[label] += degrees[e]
            count[label] += 1
    if timed:
        for label in range(numLabels):
            period[label] = max(period[label], stamps[-1] - last[label])
    return support, count, period, periodic


@njit(nogil=True, cache=True)
def orient(indptr, labels, degrees, position, itemOf):
    """The kept entries by column (sorted by row) and by row (sorted by column), with their resting degrees.

    The resting degree of an entry is the largest degree among the later columns of its row that belong to another
    item: no later extension of a pattern that ends here can have a higher degree in this row.
    """
    n, k = len(indptr) - 1, len(itemOf)
    colPtr, rowPtr = np.zeros(k + 1, np.int64), np.zeros(n + 1, np.int64)
    for row in range(n):
        for e in range(indptr[row], indptr[row + 1]):
            p = position[labels[e]]
            if p >= 0:
                colPtr[p + 1] += 1
                rowPtr[row + 1] += 1
    for p in range(k):
        colPtr[p + 1] += colPtr[p]
    for row in range(n):
        rowPtr[row + 1] += rowPtr[row]
    total = colPtr[k]
    colRow, colDegree, colRest = np.empty(total, np.int32), np.empty(total, np.int32), np.empty(total, np.int32)
    rowCol, rowDegree, rowRest = np.empty(total, np.int32), np.empty(total, np.int32), np.empty(total, np.int32)
    at = colPtr[:k].copy()
    for row in range(n):
        for e in range(indptr[row], indptr[row + 1]):
            p = position[labels[e]]
            if p >= 0:
                colRow[at[p]], colDegree[at[p]] = row, degrees[e]
                at[p] += 1
    fill = rowPtr[1:].copy()                         # filled backwards, from the last column to the first
    best, bestItem, other = np.zeros(n, np.int32), np.full(n, -1, np.int32), np.zeros(n, np.int32)
    for p in range(k - 1, -1, -1):
        item = itemOf[p]
        for e in range(colPtr[p], colPtr[p + 1]):
            row, degree = colRow[e], colDegree[e]
            rest = other[row] if bestItem[row] == item else best[row]
            colRest[e] = rest
            fill[row] -= 1
            rowCol[fill[row]], rowDegree[fill[row]], rowRest[fill[row]] = p, degree, rest
            if bestItem[row] == item:
                best[row] = max(best[row], degree)
            elif degree > best[row]:
                other[row], best[row], bestItem[row] = best[row], degree, item
            else:
                other[row] = max(other[row], degree)
    return colPtr, colRow, colDegree, colRest, rowPtr, rowCol, rowDegree, rowRest


@njit(nogil=True, cache=True, inline="always")
def _compatible(a, b, itemOf, near):
    x, y = itemOf[a], itemOf[b]
    if x == y:
        return False
    return near.shape[1] == 0 or (near[x, y >> 6] >> np.uint64(y & 63)) & np.uint64(1) == 1


@njit(nogil=True, cache=True)
def _join(scattered, xRow, xLength, xSupport, yRow, yDegree, yRest, ySupport, need,
          outRow, outDegree, outRest, top, stamps, start, maxPer, maxIAT, ratio):
    """The list of a pattern from two lists with a common prefix; count is -1 as soon as the pattern must fail.

    ``slack`` is what may still be lost: the support of the result is at most that of y, minus the loss so far.
    """
    slack = ySupport - need
    if slack < 0 or xSupport < need:
        return -1, 0, 0, 0, 0
    begin, bound, support = top, 0, 0
    period = periodic = 0
    last = start
    timed = len(stamps) > 0
    m = len(yRow)
    gallop = ratio > 0 and xLength * ratio < m
    steps = xLength if gallop else m
    j = 0
    for i in range(steps):
        if gallop:
            row = xRow[i]
            jump = 1
            while j + jump < m and yRow[j + jump] < row:
                jump *= 2
            low, high = j + jump // 2, min(j + jump, m - 1) + 1
            if jump == 1:
                low = j
            while low < high:
                middle = (low + high) // 2
                if yRow[middle] < row:
                    low = middle + 1
                else:
                    high = middle
            j = low
            if j >= m:
                break
            if yRow[j] != row:
                continue
            k = j
        else:
            k = i
            row = yRow[k]
        degree = min(scattered[row], yDegree[k])
        if not gallop:
            slack -= yDegree[k] - degree
            if slack < 0:
                return -1, 0, 0, 0, 0
        if degree == 0:
            continue
        if timed:
            gap = stamps[row] - last
            if maxPer != OFF and gap > maxPer:
                return -1, 0, 0, 0, 0
            period = max(period, gap)
            if top > begin and gap <= maxIAT:
                periodic += 1
            last = stamps[row]
        outRow[top], outDegree[top], outRest[top] = row, degree, yRest[k]
        top += 1
        support += degree
        bound += min(degree, yRest[k])
    if support < need:
        return -1, 0, 0, 0, 0
    if timed:
        period = max(period, stamps[-1] - last)
        if maxPer != OFF and period > maxPer:
            return -1, 0, 0, 0, 0
    return top - begin, support, bound, period, periodic


@njit(nogil=True, cache=True)
def _larger(old, size):
    new = np.empty(size, old.dtype)
    new[:len(old)] = old
    return new


@njit(nogil=True, cache=True)
def searchRoots(first, end, colPtr, colRow, colDegree, colRest, rowPtr, rowCol, rowDegree, rowRest, colSupport,
                need, itemOf, near, stamps, start, maxPer, maxIAT, minPS, maxLength, limit, stop,
                joinBy, rowCostFactor, ratio, useBound):
    """All patterns whose first column is in [first, end), depth first.

    The patterns form a trie: record r extends the record ``parent[r]`` (or none, if -1) by ``label[r]``.
    ``need[p]`` is the support that every pattern containing column p must reach. Another thread ends the search by
    setting ``stop[0]``. ``joinBy`` is 0 (auto), 1 (row) or 2 (column).
    """
    n, k = len(rowPtr) - 1, len(colSupport)
    timed = len(stamps) > 0
    scattered = np.zeros(n, np.int32)
    acc, cnt = np.zeros(k, np.int64), np.zeros(k, np.int64)
    slot, touched = np.zeros(k, np.int64), np.empty(k, np.int64)
    lastSeen, longest, periodicOf, boundOf = (np.zeros(k, np.int64), np.zeros(k, np.int64), np.zeros(k, np.int64),
                                              np.zeros(k, np.int64))
    # records
    parent, label = np.empty(256, np.int32), np.empty(256, np.int32)
    supports, periods, periodics = np.empty(256, np.int64), np.empty(256, np.int64), np.empty(256, np.int64)
    records = 0
    # lists of the patterns on the current branch and of their siblings, one after the other
    aRow, aDegree, aRest = np.empty(4096, np.int32), np.empty(4096, np.int32), np.empty(4096, np.int32)
    top = 0
    # nodes: column, begin and end of the list, support, needed support, bound of the extensions, record
    node = np.empty((256, 7), np.int64)
    nodes = 0
    frame = np.empty((k + 2, 4), np.int64)           # first node, end of nodes, current node, begin of the lists

    for root in range(first, end):
        if stop[0]:
            break
        begin, finish = colPtr[root], colPtr[root + 1]
        size = finish - begin
        bound = 0
        for e in range(begin, finish):
            bound += min(colDegree[e], colRest[e])
        if records + 1 > len(parent):
            bigger = 2 * len(parent)
            parent, label = _larger(parent, bigger), _larger(label, bigger)
            supports, periods, periodics = (_larger(supports, bigger), _larger(periods, bigger),
                                            _larger(periodics, bigger))
        rootRecord = records
        parent[records], label[records], supports[records] = -1, root, colSupport[root]
        periods[records] = periodics[records] = 0
        if timed:
            last, period, periodic = start, 0, 0
            for e in range(begin, finish):
                gap = stamps[colRow[e]] - last
                period = max(period, gap)
                if e > begin and gap <= maxIAT:
                    periodic += 1
                last = stamps[colRow[e]]
            periods[records], periodics[records] = max(period, stamps[-1] - last), periodic
        records += 1
        if maxLength == 1 or useBound and bound < need[root]:
            continue

        depth = -1                                   # -1: the root is extended; its siblings are all later columns
        while True:
            if stop[0]:
                break
            if records > limit:
                stop[0] = 2
                break
            # ---- choose the pattern x to extend
            if depth == -1:
                xRow, xDegree = colRow[begin:finish], colDegree[begin:finish]
                xColumn, xSupport, xNeed, xRecord = root, colSupport[root], need[root], rootRecord
            else:
                current = frame[depth, 2]
                if current >= frame[depth, 1]:       # all siblings are done
                    nodes, top = frame[depth, 0], frame[depth, 3]
                    depth -= 1
                    if depth == -1:
                        break
                    continue
                frame[depth, 2] = current + 1
                xColumn, xSupport, xNeed, xRecord = node[current, 0], node[current, 3], node[current, 4], node[current, 6]
                if (current + 1 >= frame[depth, 1] or useBound and node[current, 5] < xNeed
                        or (maxLength != OFF and depth + 2 >= maxLength)):
                    continue
                xRow = aRow[node[current, 1]:node[current, 2]]
                xDegree = aDegree[node[current, 1]:node[current, 2]]
                size = len(xRow)
            firstNode, firstTop = nodes, top

            byRow = depth == -1 and joinBy == 1
            if depth == -1 and joinBy == 0:                          # read the rows of x, or the later columns, whichever is less
                rowCost = columnCost = 0
                for i in range(size):
                    rowCost += rowPtr[xRow[i] + 1] - rowPtr[xRow[i]]
                rowCost = int(2 * rowCostFactor * rowCost * (k - root) / k)
                for p in range(root + 1, k):
                    if _compatible(root, p, itemOf, near):
                        columnCost += colPtr[p + 1] - colPtr[p]
                        if columnCost > rowCost:
                            byRow = True
                            break

            if byRow:
                count = 0
                for i in range(size):
                    row, degree = xRow[i], xDegree[i]
                    for e in range(rowPtr[row + 1] - 1, rowPtr[row] - 1, -1):
                        p = rowCol[e]
                        if p <= root:
                            break
                        if cnt[p] == 0:
                            touched[count] = p
                            count += 1
                        cnt[p] += 1
                        acc[p] += min(degree, rowDegree[e])
                touched[:count].sort()
                wanted = 0
                for t in range(count):
                    p = touched[t]
                    if acc[p] >= max(xNeed, need[p]) and _compatible(root, p, itemOf, near):
                        slot[p] = top + wanted
                        wanted += cnt[p]
                        lastSeen[p], longest[p], periodicOf[p], boundOf[p] = start, 0, 0, 0
                    else:
                        slot[p] = -1
                if top + wanted > len(aRow):
                    bigger = max(2 * len(aRow), top + wanted)
                    aRow, aDegree, aRest = _larger(aRow, bigger), _larger(aDegree, bigger), _larger(aRest, bigger)
                if wanted:
                    for i in range(size):
                        row, degree = xRow[i], xDegree[i]
                        for e in range(rowPtr[row + 1] - 1, rowPtr[row] - 1, -1):
                            p = rowCol[e]
                            if p <= root:
                                break
                            at = slot[p]
                            if at < 0:
                                continue
                            least = min(degree, rowDegree[e])
                            aRow[at], aDegree[at], aRest[at] = row, least, rowRest[e]
                            boundOf[p] += min(least, rowRest[e])
                            if timed:
                                gap = stamps[row] - lastSeen[p]
                                longest[p] = max(longest[p], gap)
                                if gap <= maxIAT:
                                    periodicOf[p] += 1
                                lastSeen[p] = stamps[row]
                            slot[p] = at + 1
                    if timed and maxIAT != OFF:      # the time before the first occurrence is no inter-arrival time
                        for t in range(count):
                            p = touched[t]
                            if slot[p] >= 0 and stamps[aRow[slot[p] - cnt[p]]] - start <= maxIAT:
                                periodicOf[p] -= 1
                candidates = count
            else:
                for i in range(size):
                    scattered[xRow[i]] = xDegree[i]
                candidates = k - root - 1 if depth == -1 else frame[depth, 1] - current - 1

            for c in range(candidates):
                if byRow:
                    p = touched[c]
                    size2, support = cnt[p], acc[p]
                    at = slot[p]
                    cnt[p] = acc[p] = 0
                    if at < 0:
                        continue
                    childNeed = max(xNeed, need[p])
                    childBegin, childEnd, childBound = at - size2, at, boundOf[p]
                    period, periodic = longest[p], periodicOf[p]
                    if timed:
                        period = max(period, stamps[-1] - lastSeen[p])
                        if maxPer != OFF and period > maxPer:
                            continue
                    top = childEnd
                else:
                    if depth == -1:
                        p = root + 1 + c
                    else:
                        sibling = current + 1 + c
                        p = node[sibling, 0]
                    if not _compatible(xColumn, p, itemOf, near):
                        continue
                    if depth == -1:
                        yBegin, yEnd, ySupport = colPtr[p], colPtr[p + 1], colSupport[p]
                    else:
                        yBegin, yEnd, ySupport = node[sibling, 1], node[sibling, 2], node[sibling, 3]
                    room = top + min(size, yEnd - yBegin)
                    if room > len(aRow):
                        bigger = max(2 * len(aRow), room)
                        aRow, aDegree, aRest = _larger(aRow, bigger), _larger(aDegree, bigger), _larger(aRest, bigger)
                    if depth >= 0:
                        xRow = aRow[node[current, 1]:node[current, 2]]
                    childNeed = max(xNeed, need[p])
                    source = (colRow, colDegree, colRest) if depth == -1 else (aRow, aDegree, aRest)
                    size2, support, childBound, period, periodic = _join(
                        scattered, xRow, size, xSupport, source[0][yBegin:yEnd], source[1][yBegin:yEnd],
                        source[2][yBegin:yEnd], ySupport, childNeed, aRow, aDegree, aRest, top, stamps, start,
                        maxPer, maxIAT, ratio)
                    if size2 < 0:
                        continue
                    childBegin, childEnd = top, top + size2
                if maxIAT != OFF and periodic < minPS:
                    continue
                top = childEnd
                if records + 1 > len(parent):
                    bigger = 2 * len(parent)
                    parent, label = _larger(parent, bigger), _larger(label, bigger)
                    supports, periods, periodics = (_larger(supports, bigger), _larger(periods, bigger),
                                                    _larger(periodics, bigger))
                if nodes + 1 > len(node):
                    grown = np.empty((2 * len(node), 7), np.int64)
                    grown[:len(node)] = node
                    node = grown
                parent[records], label[records], supports[records] = xRecord, p, support
                periods[records], periodics[records] = period, periodic
                node[nodes, 0], node[nodes, 1], node[nodes, 2], node[nodes, 3] = p, childBegin, childEnd, support
                node[nodes, 4], node[nodes, 5], node[nodes, 6] = childNeed, childBound, records
                nodes += 1
                records += 1

            if not byRow:
                for i in range(size):
                    scattered[xRow[i]] = 0
            if nodes == firstNode:
                top = firstTop
                if depth == -1:
                    break
                continue
            depth += 1
            frame[depth, 0], frame[depth, 1], frame[depth, 2], frame[depth, 3] = firstNode, nodes, firstNode, firstTop
        nodes = top = 0
    return (parent[:records].copy(), label[:records].copy(), supports[:records].copy(), periods[:records].copy(),
            periodics[:records].copy())


@njit(nogil=True, cache=True)
def coverRoots(first, end, colPtr, colRow, colDegree, total, cap, minMass, n, maxLength, limit, stop):
    """Coverage patterns whose first column is in [first, end); columns are in descending order of ``total``.

    The mass of a union follows from the overlap alone, max(a, b) = a + b - min(a, b), so that the union is updated in
    the rows of the new column only and undone on the way back. A branch ends if even the largest later columns
    that ``maxLength`` leaves room for, without any overlap, could not reach ``minMass``. Returns a trie; only the records with a mass of at least minMass are patterns.
    """
    k = len(total)
    later = np.zeros(k + 1, np.int64)
    for p in range(k - 1, -1, -1):
        later[p] = later[p + 1] + total[p]
    covered = np.zeros(n, np.int32)
    parent, label, mass = np.empty(256, np.int32), np.empty(256, np.int32), np.empty(256, np.int64)
    undo = np.empty(4096, np.int32)
    stack = np.empty((k + 1, 3), np.int64)           # column, begin of its undo list, record
    records = 0
    for root in range(first, end):
        depth, top, p, current = 0, 0, root, 0
        while not stop[0]:
            ended = p >= k or depth == maxLength if depth else p > root
            if ended or current + later[p] - later[min(k, p + maxLength - depth)] < minMass:
                if depth == 0:
                    break
                depth -= 1
                column = stack[depth, 0]
                for i in range(colPtr[column + 1] - colPtr[column]):
                    covered[colRow[colPtr[column] + i]] = undo[stack[depth, 1] + i]
                top = stack[depth, 1]
                current = mass[stack[depth - 1, 2]] if depth else 0
                p = column + 1
                continue
            overlap = 0
            begin, finish = colPtr[p], colPtr[p + 1]
            for e in range(begin, finish):
                overlap += min(covered[colRow[e]], colDegree[e])
                if overlap > cap[p]:
                    break
            if overlap > cap[p]:
                p += 1
                continue
            if records == len(parent):
                parent, label, mass = (_larger(parent, 2 * records), _larger(label, 2 * records),
                                       _larger(mass, 2 * records))
            if records >= limit:
                stop[0] = 2
                break
            if top + finish - begin > len(undo):
                undo = _larger(undo, max(2 * len(undo), top + finish - begin))
            for i in range(finish - begin):
                row = colRow[begin + i]
                undo[top + i] = covered[row]
                covered[row] = max(covered[row], colDegree[begin + i])
            current += total[p] - overlap
            parent[records], label[records], mass[records] = stack[depth - 1, 2] if depth else -1, p, current
            stack[depth, 0], stack[depth, 1], stack[depth, 2] = p, top, records
            records += 1
            top += finish - begin
            depth += 1
            p += 1
    return parent[:records].copy(), label[:records].copy(), mass[:records].copy()
