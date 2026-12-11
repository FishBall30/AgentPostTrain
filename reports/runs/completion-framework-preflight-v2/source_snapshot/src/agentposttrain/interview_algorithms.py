"""Original standard-library interview exercises with explicit input contracts.

These functions do not train or evaluate an agent. Integer sequences accept
only list/tuple containers of exact Python ints (never bools). Inputs are copied
before processing, and results do not alias input lists.
"""

from __future__ import annotations

from collections import Counter


IntValues = list[int] | tuple[int, ...]


def _integer(value: object, name: str) -> int:
    if type(value) is not int:
        raise TypeError(f"{name} must be an integer, not bool or a coerced value")
    return value


def _integers(values: IntValues, name: str) -> list[int]:
    if type(values) not in (list, tuple):
        raise TypeError(f"{name} must be a list or tuple of integers")
    return [_integer(value, f"{name}[{index}]") for index, value in enumerate(values)]


def min_window(source: str, target: str) -> str:
    """Return the shortest substring covering target multiplicities.

    Ties use the earliest source position. Empty target/source or no cover
    returns ''. Characters are Python Unicode code points, without normalization.
    Non-string inputs, including None, raise TypeError.
    """
    if not isinstance(source, str) or not isinstance(target, str):
        raise TypeError("source and target must be strings")
    if not target or not source or len(target) > len(source):
        return ""
    need = Counter(target)
    missing = len(target)
    left = 0
    best_start = 0
    best_length = len(source) + 1
    for right, character in enumerate(source):
        if character in need:
            if need[character] > 0:
                missing -= 1
            need[character] -= 1
        while missing == 0:
            length = right - left + 1
            if length < best_length:
                best_start, best_length = left, length
            outgoing = source[left]
            if outgoing in need:
                need[outgoing] += 1
                if need[outgoing] > 0:
                    missing += 1
            left += 1
    if best_length > len(source):
        return ""
    return source[best_start:best_start + best_length]


def search_rotated(values: IntValues, target: int) -> int:
    """Find target in a rotation of a strictly increasing integer sequence.

    Empty input/missing target returns -1. Duplicates and invalid rotations
    raise ValueError. Full validation/copy costs O(n); the search core is O(log n).
    """
    numbers = _integers(values, "values")
    target = _integer(target, "target")
    drops = 0
    for previous, current in zip(numbers, numbers[1:]):
        if previous == current:
            raise ValueError("values must contain distinct integers")
        drops += previous > current
    if drops > 1 or (drops == 1 and numbers[-1] >= numbers[0]):
        raise ValueError("values must be a rotation of a strictly increasing sequence")
    left, right = 0, len(numbers) - 1
    while left <= right:
        middle = (left + right) // 2
        value = numbers[middle]
        if value == target:
            return middle
        if numbers[left] <= value:
            if numbers[left] <= target < value:
                right = middle - 1
            else:
                left = middle + 1
        elif value < target <= numbers[right]:
            left = middle + 1
        else:
            right = middle - 1
    return -1


def permute(values: IntValues) -> list[list[int]]:
    """Enumerate distinct-input permutations in input-order DFS order.

    Duplicates raise ValueError instead of silently changing the problem.
    Empty input has one permutation, [[]]. Negative integers are valid.
    """
    numbers = _integers(values, "values")
    if len(set(numbers)) != len(numbers):
        raise ValueError("values must be distinct; repeated-value permutations are not supported")
    result: list[list[int]] = []
    path: list[int] = []
    used = [False] * len(numbers)

    def visit() -> None:
        if len(path) == len(numbers):
            result.append(path.copy())
            return
        for index, number in enumerate(numbers):
            if used[index]:
                continue
            used[index] = True
            path.append(number)
            visit()
            path.pop()
            used[index] = False

    visit()
    return result


def combination_sum(candidates: IntValues, target: int) -> list[list[int]]:
    """Enumerate unique nondecreasing combinations with unlimited reuse.

    Candidate integers must be positive; duplicates are normalized by value.
    Target is a nonnegative integer. Zero target returns [[]], even for empty
    candidates. Output order is lexicographic. An explicit DFS stack avoids a
    Python recursion-depth limit when a valid combination is long.
    """
    numbers = _integers(candidates, "candidates")
    target = _integer(target, "target")
    if any(number <= 0 for number in numbers):
        raise ValueError("candidates must be positive")
    if target < 0:
        raise ValueError("target must be nonnegative")
    numbers = sorted({number for number in numbers if number <= target})
    result: list[list[int]] = []
    path: list[int] = []
    # Each frame stores its next candidate index and its remaining sum.
    stack = [(0, target)]
    while stack:
        index, remaining = stack[-1]
        if remaining == 0:
            result.append(path.copy())
            stack.pop()
            if path:
                path.pop()
            continue
        if index == len(numbers) or numbers[index] > remaining:
            stack.pop()
            if path:
                path.pop()
            continue
        stack[-1] = (index + 1, remaining)
        path.append(numbers[index])
        # Reusing this index is allowed; smaller indices are not revisited.
        stack.append((index, remaining - numbers[index]))
    return result


def _prices(prices: IntValues) -> list[int]:
    numbers = _integers(prices, "prices")
    if any(price < 0 for price in numbers):
        raise ValueError("prices must be nonnegative")
    return numbers


def max_profit_single(prices: IntValues) -> int:
    """Best profit with at most one buy followed by a later sale.

    No fees, short selling, or required trade. Empty/single-day input returns 0.
    Prices are nonnegative integer units, not floating-point currency.
    """
    numbers = _prices(prices)
    if not numbers:
        return 0
    minimum = numbers[0]
    best = 0
    for price in numbers[1:]:
        best = max(best, price - minimum)
        minimum = min(minimum, price)
    return best


def max_profit_unlimited(prices: IntValues) -> int:
    """Best profit for any number of trades, holding at most one unit.

    No fees, cooldown, short selling, or required trade. Empty input returns 0.
    Trading on consecutive rising days is equivalent to holding across them.
    """
    numbers = _prices(prices)
    return sum(max(0, after - before) for before, after in zip(numbers, numbers[1:]))
