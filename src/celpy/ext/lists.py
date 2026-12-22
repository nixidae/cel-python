# SPDX-Copyright: Copyright (c) Capital One Services, LLC
# SPDX-License-Identifier: Apache-2.0
# Copyright 2020 Capital One Services, LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and limitations under the License.
"""
The ``lists`` extension library.

See https://pkg.go.dev/github.com/google/cel-go/ext#Lists

The ``sortBy()`` macro is in :py:data:`celpy.evaluation.member_macros`.
"""

from typing import cast

from celpy.celtypes import IntType, ListType, Value
from celpy.evaluation import CELEvalError, CELFunction, Result, sort_by_keys
from celpy.ext import overloads, strings

# The limit of cel-go for ``lists.range()``.
MAX_RANGE = 10_000_000


@overloads((list,))
def distinct(items: list[Value]) -> Result:
    """``items.distinct()``: the first of the items that are equal."""
    unique: list[Value] = []
    for item in items:
        if not any(item == other for other in unique):
            unique.append(item)
    return ListType(unique)


@overloads((list,), (list, IntType))
def flatten(items: list[Value], depth: int = 1) -> Result:
    """``items.flatten(depth)``: with the items of nested lists, down to a depth."""
    if depth < 0:
        return CELEvalError("level must be non-negative")
    flat: list[Value] = []
    for item in items:
        if isinstance(item, list) and depth > 0:
            flat.extend(cast(ListType, flatten(item, IntType(depth - 1))))
        else:
            flat.append(item)
    return ListType(flat)


@overloads((IntType,))
def list_range(size: int) -> Result:
    """``lists.range(size)``: the integers from 0 to size - 1."""
    if not 0 <= size <= MAX_RANGE:
        return CELEvalError(f"lists.range: size {size} is not in 0 to {MAX_RANGE}")
    return ListType([IntType(index) for index in range(size)])


@overloads((list,), (str,))
def reverse(value: list[Value] | str) -> Result:
    """
    ``items.reverse()``

    The ``strings`` library has a function with this name, and an application can use both.
    """
    if isinstance(value, str):
        return strings.reverse(value)
    return ListType(value[::-1])


@overloads((list, IntType, IntType))
def list_slice(items: list[Value], start: int, end: int) -> Result:
    """``items.slice(start, end)``. The item at end is not included."""
    if not 0 <= start <= end <= len(items):
        return CELEvalError(
            f"cannot slice({start}, {end}), list is length {len(items)}"
        )
    return ListType(items[start:end])


@overloads((list,))
def sort(items: list[Value]) -> Result:
    """``items.sort()``"""
    return sort_by_keys(items, items)


# Update a table with these after the ones of :py:mod:`celpy.ext.strings`.
functions: dict[str, CELFunction] = {
    "distinct": distinct,
    "flatten": flatten,
    "lists.range": list_range,
    "reverse": reverse,
    "slice": list_slice,
    "sort": sort,
}
