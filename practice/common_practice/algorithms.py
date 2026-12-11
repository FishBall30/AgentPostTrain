"""Original reference solutions for the ten Day 1-2 coding exercises.

Linked-list routines require finite acyclic lists except cycle_entry. Merging
requires sorted, disjoint lists and reuses their nodes. These are exercises,
not serializers for arbitrary hostile Python objects.
"""
from __future__ import annotations

from collections import Counter, OrderedDict
from dataclasses import dataclass
import heapq


@dataclass(eq=False)
class Node:
    value: int
    next: Node | None = None


def reverse_list(head: Node | None) -> Node | None:
    previous = None
    while head is not None:
        following = head.next
        head.next = previous
        previous, head = head, following
    return previous


def cycle_entry(head: Node | None) -> Node | None:
    slow = fast = head
    while fast is not None and fast.next is not None:
        slow, fast = slow.next, fast.next.next
        if slow is fast:
            cursor = head
            while cursor is not slow:
                cursor, slow = cursor.next, slow.next
            return cursor
    return None


def merge_sorted_lists(left: Node | None, right: Node | None) -> Node | None:
    dummy = tail = Node(0)
    while left is not None and right is not None:
        if left.value <= right.value:
            tail.next, left = left, left.next
        else:
            tail.next, right = right, right.next
        tail = tail.next
    tail.next = left if left is not None else right
    return dummy.next


class LRUCache:
    """O(1) average get/put using Python's ordered hash table; missing -> -1."""
    def __init__(self, capacity: int):
        if type(capacity) is not int or capacity < 0:
            raise ValueError('capacity must be a nonnegative integer')
        self.capacity = capacity
        self.items = OrderedDict()

    def get(self, key: int) -> int:
        if key not in self.items:
            return -1
        self.items.move_to_end(key)
        return self.items[key]

    def put(self, key: int, value: int) -> None:
        if self.capacity == 0:
            return
        self.items[key] = value
        self.items.move_to_end(key)
        if len(self.items) > self.capacity:
            self.items.popitem(last=False)


@dataclass(eq=False)
class _CacheNode:
    key: int
    value: int
    previous: _CacheNode | None = None
    following: _CacheNode | None = None


class LinkedLRUCache:
    """A hand-written doubly linked list plus dict. Missing key returns -1.

    head.following is least recent, tail.previous is most recent. Sentinel
    nodes never enter the index. Hash-table lookup is O(1) on average.
    """
    def __init__(self, capacity: int):
        if type(capacity) is not int or capacity < 0:
            raise ValueError('capacity must be a nonnegative integer')
        self.capacity = capacity
        self.index = {}
        self.head, self.tail = _CacheNode(0, 0), _CacheNode(0, 0)
        self.head.following, self.tail.previous = self.tail, self.head

    @staticmethod
    def _detach(node):
        node.previous.following = node.following
        node.following.previous = node.previous
        node.previous = node.following = None

    def _append(self, node):
        previous = self.tail.previous
        previous.following = node
        node.previous, node.following = previous, self.tail
        self.tail.previous = node

    def get(self, key: int) -> int:
        node = self.index.get(key)
        if node is None:
            return -1
        self._detach(node)
        self._append(node)
        return node.value

    def put(self, key: int, value: int) -> None:
        if self.capacity == 0:
            return
        node = self.index.get(key)
        if node is not None:
            node.value = value
            self._detach(node)
        else:
            if len(self.index) == self.capacity:
                oldest = self.head.following
                self._detach(oldest)
                del self.index[oldest.key]
            node = _CacheNode(key, value)
            self.index[key] = node
        self._append(node)


def longest_unique_substring(text: str) -> int:
    last, left, best = {}, 0, 0
    for right, char in enumerate(text):
        left = max(left, last.get(char, -1) + 1)
        last[char] = right
        best = max(best, right - left + 1)
    return best


def _check_k(values, k):
    if type(k) is not int or not 1 <= k <= len(values):
        raise ValueError('k must be an integer in [1, len(values)]')


def kth_largest_heap(values: list[int], k: int) -> int:
    _check_k(values, k)
    heap = []
    for value in values:
        if len(heap) < k:
            heapq.heappush(heap, value)
        elif value > heap[0]:
            heapq.heapreplace(heap, value)
    return heap[0]


def kth_largest_quickselect(values: list[int], k: int) -> int:
    """Three-way partition on a copy; average O(n), worst O(n squared)."""
    _check_k(values, k)
    values = list(values)
    target, lo, hi = len(values) - k, 0, len(values) - 1
    while lo <= hi:
        pivot = values[(lo + hi) // 2]
        lower, cursor, upper = lo, lo, hi
        while cursor <= upper:
            if values[cursor] < pivot:
                values[lower], values[cursor] = values[cursor], values[lower]
                lower += 1
                cursor += 1
            elif values[cursor] > pivot:
                values[cursor], values[upper] = values[upper], values[cursor]
                upper -= 1
            else:
                cursor += 1
        if target < lower:
            hi = lower - 1
        elif target > upper:
            lo = upper + 1
        else:
            return pivot
    raise AssertionError('partition invariant failed')


def top_k_frequent(values: list[int], k: int) -> list[int]:
    counts = Counter(values)
    if type(k) is not int or not 0 <= k <= len(counts):
        raise ValueError('k must not exceed the number of distinct values')
    # A tie has no unique mathematical winner; numeric value breaks it here.
    return [value for value, _ in heapq.nsmallest(k, counts.items(), key=lambda p: (-p[1], p[0]))]


def trapped_water(heights: list[int]) -> int:
    if any(type(h) is not int or h < 0 for h in heights):
        raise ValueError('heights must be nonnegative integers')
    left, right, left_max, right_max, total = 0, len(heights)-1, 0, 0, 0
    while left <= right:
        if left_max <= right_max:
            left_max = max(left_max, heights[left])
            total += left_max - heights[left]
            left += 1
        else:
            right_max = max(right_max, heights[right])
            total += right_max - heights[right]
            right -= 1
    return total


def three_sum(values: list[int]) -> list[tuple[int, int, int]]:
    ordered, result = sorted(values), []
    for index, first in enumerate(ordered):
        if index and first == ordered[index-1]:
            continue
        left, right = index+1, len(ordered)-1
        while left < right:
            total = first + ordered[left] + ordered[right]
            if total < 0:
                left += 1
            elif total > 0:
                right -= 1
            else:
                result.append((first, ordered[left], ordered[right]))
                low, high = ordered[left], ordered[right]
                while left < right and ordered[left] == low:
                    left += 1
                while left < right and ordered[right] == high:
                    right -= 1
    return result


def merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    if any(len(x) != 2 or x[0] > x[1] for x in intervals):
        raise ValueError('intervals require ordered endpoints')
    merged = []
    for start, stop in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(stop, merged[-1][1]))
        else:
            merged.append((start, stop))
    return merged
