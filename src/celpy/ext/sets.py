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
The ``sets`` extension library: lists used as sets.

See https://pkg.go.dev/github.com/google/cel-go/ext#Sets
"""

from celpy.celtypes import BoolType
from celpy.evaluation import CELFunction, Result
from celpy.ext import overloads


def _has(items: list[Result], item: Result) -> bool:
    return any(item == other for other in items)


@overloads((list, list))
def contains(items: list[Result], subset: list[Result]) -> Result:
    """``sets.contains(items, subset)``: is each item of the subset in items?"""
    return BoolType(all(_has(items, item) for item in subset))


@overloads((list, list))
def equivalent(first: list[Result], second: list[Result]) -> Result:
    """``sets.equivalent(first, second)``: does each one contain the other?"""
    return BoolType(
        all(_has(first, item) for item in second)
        and all(_has(second, item) for item in first)
    )


@overloads((list, list))
def intersects(first: list[Result], second: list[Result]) -> Result:
    """``sets.intersects(first, second)``: is there an item that is in both?"""
    return BoolType(any(_has(second, item) for item in first))


functions: dict[str, CELFunction] = {
    "sets.contains": contains,
    "sets.equivalent": equivalent,
    "sets.intersects": intersects,
}
