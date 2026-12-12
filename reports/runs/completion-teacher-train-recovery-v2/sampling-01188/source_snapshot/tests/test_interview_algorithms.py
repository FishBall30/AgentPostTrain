"""Small independent enumerations and boundary checks for interview exercises."""

from __future__ import annotations

from collections import Counter
from itertools import combinations, permutations, product
from math import factorial
from pathlib import Path
import sys
import unittest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agentposttrain.interview_algorithms import (
    combination_sum,
    max_profit_single,
    max_profit_unlimited,
    min_window,
    permute,
    search_rotated,
)


def brute_window(source: str, target: str) -> str:
    """Enumerate by length then start; do not use the sliding-window recurrence."""
    required = Counter(target)
    for length in range(len(source) + 1):
        for start in range(len(source) - length + 1):
            substring = source[start:start + length]
            counts = Counter(substring)
            if all(counts[character] >= count for character, count in required.items()):
                return substring
    return ""


def brute_combinations(candidates: tuple[int, ...], target: int) -> list[list[int]]:
    """Enumerate bounded multiplicity vectors, not a path-search algorithm."""
    values = sorted(set(candidates))
    result = []
    ranges = [range(target // value + 1) for value in values]
    for multiplicities in product(*ranges):
        if sum(value * count for value, count in zip(values, multiplicities)) == target:
            result.append([value for value, count in zip(values, multiplicities) for _ in range(count)])
    return sorted(result)


def brute_profit(prices: tuple[int, ...], limit: int) -> int:
    """Enumerate daily hold/buy/sell decisions and finish without stock."""
    final_values = []

    def visit(day: int, holding: bool, cash: int, sales: int) -> None:
        if day == len(prices):
            if not holding:
                final_values.append(cash)
            return
        visit(day + 1, holding, cash, sales)
        if holding and sales < limit:
            visit(day + 1, False, cash + prices[day], sales + 1)
        elif not holding and sales < limit:
            visit(day + 1, True, cash - prices[day], sales)

    visit(0, False, 0, 0)
    return max(final_values)


class MinWindowTests(unittest.TestCase):
    def test_repeated_characters_ties_unicode_and_empty(self) -> None:
        examples = [
            ("ADOBECODEBANC", "ABC", "BANC"),
            ("aaab", "aab", "aab"),
            ("abxba", "ab", "ab"),
            ("猫🙂猫鱼", "猫猫", "猫🙂猫"),
            ("abc", "", ""), ("", "a", ""), ("a", "aa", ""),
            ("e\u0301", "é", ""),
        ]
        for source, target, expected in examples:
            with self.subTest(source=source, target=target):
                self.assertEqual(min_window(source, target), expected)

    def test_exhaustive_binary_strings_against_substring_enumeration(self) -> None:
        sources = ["".join(row) for length in range(6) for row in product("ab", repeat=length)]
        targets = ["".join(row) for length in range(4) for row in product("ab", repeat=length)]
        for source, target in product(sources, targets):
            with self.subTest(source=source, target=target):
                self.assertEqual(min_window(source, target), brute_window(source, target))

    def test_non_strings_are_rejected(self) -> None:
        for invalid in (None, 1, True, [], b"abc"):
            with self.subTest(invalid=invalid):
                with self.assertRaises(TypeError):
                    min_window(invalid, "a")
                with self.assertRaises(TypeError):
                    min_window("a", invalid)


class RotatedSearchTests(unittest.TestCase):
    def test_all_small_rotations_against_linear_lookup(self) -> None:
        for size in range(6):
            for ordered in combinations(range(-3, 4), size):
                rotations = [ordered[offset:] + ordered[:offset] for offset in range(size)] or [()]
                for values in rotations:
                    for target in range(-4, 5):
                        expected = values.index(target) if target in values else -1
                        with self.subTest(values=values, target=target):
                            self.assertEqual(search_rotated(values, target), expected)

    def test_invalid_rotations_and_duplicates_are_rejected(self) -> None:
        for values in ([1, 1], [2, 3, 2], [3, 1, 2, 1], [1, 3, 2], [3, 2, 1]):
            with self.subTest(values=values), self.assertRaises(ValueError):
                search_rotated(values, 1)

    def test_target_requires_an_exact_integer(self) -> None:
        for target in (None, True, 1.0, "1"):
            with self.subTest(target=target), self.assertRaises(TypeError):
                search_rotated([], target)


class PermutationTests(unittest.TestCase):
    def test_small_inputs_match_independent_library_enumeration(self) -> None:
        for size in range(7):
            values = tuple(range(size - 1, -1, -1))
            actual = permute(values)
            with self.subTest(size=size):
                self.assertEqual(actual, [list(row) for row in permutations(values)])
                self.assertEqual(len(actual), factorial(size))
                self.assertEqual(len({tuple(row) for row in actual}), factorial(size))

    def test_empty_negative_and_duplicate_contracts(self) -> None:
        self.assertEqual(permute([]), [[]])
        self.assertEqual(permute([-2, 0]), [[-2, 0], [0, -2]])
        with self.assertRaises(ValueError):
            permute([1, 1])

    def test_output_rows_and_inputs_do_not_alias(self) -> None:
        values = [2, 1, 0]
        actual = permute(values)
        expected_rest = [row.copy() for row in actual[1:]]
        actual[0][0] = 999
        self.assertEqual(values, [2, 1, 0])
        self.assertEqual(actual[1:], expected_rest)


class CombinationSumTests(unittest.TestCase):
    def test_all_small_sets_and_targets_against_count_vector_oracle(self) -> None:
        for size in range(5):
            for values in combinations(range(1, 5), size):
                for target in range(10):
                    with self.subTest(values=values, target=target):
                        actual = combination_sum(values, target)
                        self.assertEqual(actual, brute_combinations(values, target))
                        self.assertEqual(len(actual), len({tuple(row) for row in actual}))
                        self.assertTrue(all(row == sorted(row) and sum(row) == target for row in actual))

    def test_deduplication_reuse_and_zero(self) -> None:
        self.assertEqual(combination_sum([3, 2, 2, 7], 7), [[2, 2, 3], [7]])
        self.assertEqual(combination_sum([], 0), [[]])
        self.assertEqual(combination_sum([], 2), [])
        self.assertEqual(combination_sum([4, 6], 5), [])
        self.assertEqual(combination_sum([8, 8], 0), [[]])

    def test_long_combination_does_not_depend_on_python_recursion_limit(self) -> None:
        self.assertEqual(combination_sum([1], 1200), [[1] * 1200])

    def test_candidates_and_target_domains(self) -> None:
        for values in ([0], [-1], [1, 0]):
            with self.subTest(values=values), self.assertRaises(ValueError):
                combination_sum(values, 0)
        with self.assertRaises(ValueError):
            combination_sum([1], -1)
        for target in (None, True, 1.5, "2"):
            with self.subTest(target=target), self.assertRaises(TypeError):
                combination_sum([1], target)

    def test_candidates_and_result_rows_are_independent(self) -> None:
        values = [3, 2, 2, 1]
        actual = combination_sum(values, 4)
        self.assertEqual(values, [3, 2, 2, 1])
        rest = [row.copy() for row in actual[1:]]
        actual[0].append(999)
        self.assertEqual(actual[1:], rest)
        self.assertEqual(values, [3, 2, 2, 1])


class StockProfitTests(unittest.TestCase):
    def test_exhaustive_prices_against_daily_action_enumeration(self) -> None:
        for size in range(6):
            for values in product(range(3), repeat=size):
                with self.subTest(prices=values):
                    one = max_profit_single(values)
                    unlimited = max_profit_unlimited(values)
                    self.assertEqual(one, brute_profit(values, 1))
                    self.assertEqual(unlimited, brute_profit(values, size))
                    self.assertLessEqual(one, unlimited)
                    self.assertGreaterEqual(one, 0)

    def test_hand_examples_and_unbounded_integer_precision(self) -> None:
        for values, one, many in [([], 0, 0), ([0], 0, 0), ([6, 4, 2], 0, 0),
                                  ([4, 1, 5, 2, 8], 7, 10), ([0, 10**50], 10**50, 10**50)]:
            with self.subTest(prices=values):
                self.assertEqual(max_profit_single(values), one)
                self.assertEqual(max_profit_unlimited(values), many)

    def test_constant_price_shift_does_not_change_profit(self) -> None:
        values = [3, 0, 5, 1, 7]
        for function in (max_profit_single, max_profit_unlimited):
            self.assertEqual(function(values), function([price + 100 for price in values]))

    def test_negative_prices_are_rejected(self) -> None:
        for function in (max_profit_single, max_profit_unlimited):
            with self.assertRaises(ValueError):
                function([1, -1, 2])


class SharedContractTests(unittest.TestCase):
    def test_integer_containers_and_values_are_not_coerced(self) -> None:
        functions = [lambda values: search_rotated(values, 1), permute,
                     lambda values: combination_sum(values, 2), max_profit_single, max_profit_unlimited]
        for function in functions:
            for invalid in (None, "12", {1, 2}, range(2), [True], [1.0], ["1"], [None]):
                with self.subTest(function=function, invalid=invalid), self.assertRaises(TypeError):
                    function(invalid)

    def test_all_functions_preserve_list_inputs(self) -> None:
        operations = [([3, 1, 2], lambda values: search_rotated(values, 2)),
                      ([3, 1, 2], permute), ([3, 1, 2], lambda values: combination_sum(values, 5)),
                      ([3, 1, 2], max_profit_single), ([3, 1, 2], max_profit_unlimited)]
        for values, function in operations:
            expected = values.copy()
            function(values)
            self.assertEqual(values, expected)


if __name__ == "__main__":
    unittest.main()
