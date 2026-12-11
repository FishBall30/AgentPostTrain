"""Ten original reference exercises from the global Day3/4 plan.

These implementations are teaching material, not evidence of unaided practice.
Inputs are validated; validation costs are included in documented complexity.
"""
from bisect import bisect_left
from collections import deque
from dataclasses import dataclass


@dataclass(eq=False)
class TreeNode:
    value: int
    left: "TreeNode | None" = None
    right: "TreeNode | None" = None


def _nodes(root):
    if root is None:
        return []
    result, seen, stack = [], set(), [root]
    while stack:
        node = stack.pop()
        if type(node) is not TreeNode or type(node.value) is not int:
            raise ValueError("tree nodes require integer values")
        if id(node) in seen:
            raise ValueError("cycles and shared child nodes are not trees")
        seen.add(id(node))
        result.append(node)
        if node.right is not None:
            stack.append(node.right)
        if node.left is not None:
            stack.append(node.left)
    return result


def level_order(root):
    _nodes(root)
    if root is None:
        return []
    queue, levels = deque([root]), []
    while queue:
        level = []
        for _ in range(len(queue)):
            node = queue.popleft()
            level.append(node.value)
            queue.extend(child for child in (node.left, node.right) if child is not None)
        levels.append(level)
    return levels


def lowest_common_ancestor(root, first, second):
    nodes = _nodes(root)
    if first not in nodes or second not in nodes:
        return None
    parent = {root: None}
    for node in nodes:
        for child in (node.left, node.right):
            if child is not None:
                parent[child] = node
    ancestors = set()
    while first is not None:
        ancestors.add(first)
        first = parent[first]
    while second not in ancestors:
        second = parent[second]
    return second


def maximum_path_sum(root):
    nodes = _nodes(root)
    if not nodes:
        return None
    gains, best = {}, None
    for node in reversed(nodes):
        left, right = max(0, gains.get(node.left, 0)), max(0, gains.get(node.right, 0))
        through = node.value + left + right
        best = through if best is None else max(best, through)
        gains[node] = node.value + max(left, right)
    return best


def validate_bst(root):
    _nodes(root)
    stack = [(root, None, None)]
    while stack:
        node, lower, upper = stack.pop()
        if node is None:
            continue
        if (lower is not None and node.value <= lower) or (upper is not None and node.value >= upper):
            return False
        stack.extend([(node.left, lower, node.value), (node.right, node.value, upper)])
    return True


def _integers(values):
    if type(values) not in (list, tuple) or any(type(value) is not int for value in values):
        raise ValueError("list or tuple of strict integers required")
    return list(values)


def build_from_preorder_inorder(preorder, inorder):
    pre, ino = _integers(preorder), _integers(inorder)
    if len(set(pre)) != len(pre) or len(set(ino)) != len(ino) or set(pre) != set(ino):
        raise ValueError("traversals must contain the same unique values")
    if not pre:
        return None
    root = TreeNode(pre[0])
    stack, index = [root], 0
    for value in pre[1:]:
        node = TreeNode(value)
        if stack[-1].value != ino[index]:
            stack[-1].left = node
        else:
            while stack and index < len(ino) and stack[-1].value == ino[index]:
                parent = stack.pop()
                index += 1
            parent.right = node
        stack.append(node)
    while stack and index < len(ino) and stack[-1].value == ino[index]:
        stack.pop()
        index += 1
    if stack or index != len(ino):
        raise ValueError("inconsistent traversal order")
    return root


def island_count(grid):
    if type(grid) not in (list, tuple):
        raise ValueError("rectangular binary integer grid required")
    if not grid:
        return 0
    if any(type(row) not in (list, tuple) for row in grid):
        raise ValueError("grid rows required")
    width = len(grid[0])
    if any(len(row) != width or any(type(x) is not int or x not in (0, 1) for x in row) for row in grid):
        raise ValueError("rectangular binary integer grid required")
    visited, count = set(), 0
    for row in range(len(grid)):
        for col in range(width):
            if grid[row][col] == 0 or (row, col) in visited:
                continue
            count += 1
            stack = [(row, col)]
            visited.add((row, col))
            while stack:
                r, c = stack.pop()
                for nr, nc in ((r-1, c), (r+1, c), (r, c-1), (r, c+1)):
                    if 0 <= nr < len(grid) and 0 <= nc < width and grid[nr][nc] == 1 and (nr, nc) not in visited:
                        visited.add((nr, nc))
                        stack.append((nr, nc))
    return count


def course_order(count, prerequisites):
    if type(count) is not int or count < 0 or type(prerequisites) not in (list, tuple):
        raise ValueError("nonnegative course count and prerequisite pairs required")
    following, indegree = [set() for _ in range(count)], [0] * count
    for pair in prerequisites:
        if type(pair) not in (list, tuple) or len(pair) != 2 or any(type(x) is not int or not 0 <= x < count for x in pair):
            raise ValueError("invalid course prerequisite")
        course, prerequisite = pair
        if course not in following[prerequisite]:
            following[prerequisite].add(course)
            indegree[course] += 1
    queue, result = deque(i for i, degree in enumerate(indegree) if degree == 0), []
    while queue:
        node = queue.popleft()
        result.append(node)
        for child in sorted(following[node]):
            indegree[child] -= 1
            if indegree[child] == 0:
                queue.append(child)
    return result if len(result) == count else []


def word_break(text, words):
    if type(text) is not str or type(words) not in (list, tuple, set) or any(type(w) is not str or not w for w in words):
        raise ValueError("text and nonempty dictionary strings required")
    dictionary = set(words)
    lengths = sorted({len(word) for word in dictionary})
    reachable = [False] * (len(text) + 1)
    reachable[0] = True
    for end in range(1, len(text) + 1):
        for size in lengths:
            if size > end:
                break
            if reachable[end-size] and text[end-size:end] in dictionary:
                reachable[end] = True
                break
    return reachable[-1]


def lis_length(values):
    tails = []
    for value in _integers(values):
        index = bisect_left(tails, value)
        if index == len(tails):
            tails.append(value)
        else:
            tails[index] = value
    return len(tails)


def edit_distance(first, second):
    if type(first) is not str or type(second) is not str:
        raise ValueError("two strings required")
    if len(first) < len(second):
        first, second = second, first
    previous = list(range(len(second) + 1))
    for row, a in enumerate(first, 1):
        current = [row]
        for col, b in enumerate(second, 1):
            current.append(min(previous[col] + 1, current[col-1] + 1, previous[col-1] + (a != b)))
        previous = current
    return previous[-1]
