from copy import deepcopy
from itertools import product, combinations
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from agentposttrain.tree_graph_practice import (TreeNode, level_order, lowest_common_ancestor,
    maximum_path_sum, validate_bst, build_from_preorder_inorder, island_count, course_order,
    word_break, lis_length, edit_distance)


class TreeGraphPracticeTests(unittest.TestCase):
    def test_tree_results_identity_and_negative_paths(self):
        root = TreeNode(-10, TreeNode(9), TreeNode(20, TreeNode(15), TreeNode(7)))
        self.assertEqual(level_order(root), [[-10], [9, 20], [15, 7]])
        self.assertIs(lowest_common_ancestor(root, root.right.left, root.right.right), root.right)
        self.assertIsNone(lowest_common_ancestor(root, root, TreeNode(-10)))
        self.assertIs(lowest_common_ancestor(root, root, root), root)
        self.assertEqual(maximum_path_sum(root), 42)
        self.assertEqual(maximum_path_sum(TreeNode(-2, TreeNode(-3))), -2)
        self.assertIsNone(maximum_path_sum(None))
        self.assertEqual(level_order(None), [])

    def test_cycle_shared_nodes_and_bool_reject(self):
        bad = TreeNode(1)
        bad.left = bad
        shared = TreeNode(2)
        for root in (bad, TreeNode(1, shared, shared), TreeNode(True)):
            for function in (level_order, maximum_path_sum, validate_bst):
                with self.subTest(function=function.__name__), self.assertRaises(ValueError):
                    function(root)

    def test_bst_global_bounds_and_duplicate(self):
        self.assertTrue(validate_bst(TreeNode(2, TreeNode(1), TreeNode(3))))
        self.assertFalse(validate_bst(TreeNode(5, TreeNode(3), TreeNode(7, TreeNode(4)))))
        self.assertFalse(validate_bst(TreeNode(2, TreeNode(2))))
        self.assertTrue(validate_bst(None))

    def test_build_tree_independent_traversals_and_deep_chain(self):
        root = build_from_preorder_inorder([3,9,20,15,7], [9,3,15,20,7])
        self.assertEqual(level_order(root), [[3],[9,20],[15,7]])
        chain = build_from_preorder_inorder(list(range(2000)), list(range(2000)))
        self.assertTrue(validate_bst(chain))
        self.assertEqual(maximum_path_sum(chain), sum(range(2000)))
        for pre, ino in [([1,1],[1,1]),([1],[2]),([1,3,2],[2,1,3])]:
            with self.assertRaises(ValueError):
                build_from_preorder_inorder(pre, ino)

    def test_islands_diagonal_not_connected_and_inputs_unchanged(self):
        grid = [[1,0,1],[0,1,0],[1,0,1]]
        original = deepcopy(grid)
        self.assertEqual(island_count(grid), 5)
        self.assertEqual(grid, original)
        self.assertEqual(island_count([[1,1],[0,1]]), 1)
        self.assertEqual(island_count([[],[]]), 0)
        for bad in ([[1],[1,0]], [[True]], [[2]]):
            with self.assertRaises(ValueError):
                island_count(bad)

    def test_topological_constraints_cycle_and_duplicate_edges(self):
        edges = [[1,0],[2,0],[3,1],[3,2],[3,2]]
        order = course_order(4, edges)
        self.assertEqual(set(order), set(range(4)))
        position = {node:i for i,node in enumerate(order)}
        self.assertTrue(all(position[b] < position[a] for a,b in edges))
        self.assertEqual(course_order(2, [[0,1],[1,0]]), [])
        self.assertEqual(course_order(1, [[0,0]]), [])
        with self.assertRaises(ValueError):
            course_order(2, [[2,0]])

    def test_word_break_against_boundary_subset_enumeration(self):
        dictionary = ['a','ab','bba']
        for n in range(6):
            for chars in product('ab', repeat=n):
                text = ''.join(chars)
                expected = not text
                for mask in range(1 << max(n-1,0)):
                    boundaries = [0] + [i for i in range(1,n) if mask & (1 << (i-1))] + [n]
                    expected |= bool(text) and all(text[a:b] in dictionary for a,b in zip(boundaries,boundaries[1:]))
                self.assertEqual(word_break(text,dictionary), expected)
        with self.assertRaises(ValueError):
            word_break('a',[''])

    def test_lis_against_all_subsequences(self):
        for n in range(6):
            for values in product(range(3), repeat=n):
                expected = 0
                for mask in range(1 << n):
                    subset = [values[i] for i in range(n) if mask & (1 << i)]
                    if all(a < b for a,b in zip(subset,subset[1:])):
                        expected = max(expected,len(subset))
                self.assertEqual(lis_length(values), expected)
        with self.assertRaises(ValueError):
            lis_length([True])

    def test_edit_distance_manual_cases_and_symmetry(self):
        for first,second,distance in [('', '', 0), ('abc','',3), ('kitten','sitting',3), ('horse','ros',3), ('中文','中问',1), ('😀a','😀',1)]:
            self.assertEqual(edit_distance(first,second), distance)
            self.assertEqual(edit_distance(second,first), distance)
        with self.assertRaises(ValueError):
            edit_distance(None,'')


if __name__ == '__main__':
    unittest.main()
