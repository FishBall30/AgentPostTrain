import random
import unittest

from common_practice.algorithms import LinkedLRUCache


class LinkedLRUTests(unittest.TestCase):
    def test_empty_single_update_and_minus_one_value(self):
        for invalid in (True, -1, 1.5):
            with self.assertRaises(ValueError):
                LinkedLRUCache(invalid)
        empty = LinkedLRUCache(0)
        empty.put(0, 5)
        self.assertEqual(empty.get(0), -1)
        one = LinkedLRUCache(1)
        one.put(1, -1)
        one.put(1, 8)
        self.assertEqual(one.get(1), 8)
        one.put(2, 9)
        self.assertEqual(one.get(1), -1)
        self.assertEqual(one.get(2), 9)

    def test_random_operations_against_plain_list_reference(self):
        rng = random.Random(20261211)
        for capacity in range(6):
            cache, reference = LinkedLRUCache(capacity), []
            for _ in range(500):
                key, value = rng.randrange(9), rng.randrange(-2, 10)
                old = next((pair for pair in reference if pair[0] == key), None)
                if rng.random() < .55:
                    if old is not None:
                        reference.remove(old)
                    if capacity:
                        reference.append((key, value))
                        reference[:] = reference[-capacity:]
                    cache.put(key, value)
                else:
                    if old is not None:
                        reference.remove(old)
                        reference.append(old)
                    self.assertEqual(cache.get(key), old[1] if old is not None else -1)
                # Independent reference is an O(capacity) list, not another linked cache.
                actual, node, previous = [], cache.head.following, cache.head
                while node is not cache.tail:
                    self.assertIs(node.previous, previous)
                    actual.append((node.key, node.value))
                    self.assertLessEqual(len(actual), capacity)
                    previous, node = node, node.following
                self.assertIs(cache.tail.previous, previous)
                self.assertEqual(actual, reference)
                self.assertEqual(set(cache.index), {key for key, _ in reference})


if __name__ == '__main__':
    unittest.main()
