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
Test the lists extension library.
"""

import pytest

import celpy
from celpy.ext import lists, strings


@pytest.fixture(params=[celpy.InterpretedRunner, celpy.CompiledRunner])
def evaluate(request):
    celpy.celparser.CELParser.CEL_PARSER = None
    env = celpy.Environment(runner_class=request.param)
    functions = strings.functions | lists.functions

    def run(source):
        return env.program(env.compile(source), functions=functions).evaluate({})

    yield run
    celpy.celparser.CELParser.CEL_PARSER = None


@pytest.mark.parametrize(
    "source, expected",
    [
        ("[1, 2, 2, 3, 3, 3].distinct()", [1, 2, 3]),
        ("['b', 'b', 'c', 'a', 'c'].distinct()", ["b", "c", "a"]),
        ("[1, [2, 3], [4]].flatten()", [1, 2, 3, 4]),
        ("[1, [2, [3, 4]]].flatten()", [1, 2, [3, 4]]),
        ("[1, [2, [3, 4]]].flatten(2)", [1, 2, 3, 4]),
        ("[1, [2]].flatten(0)", [1, [2]]),
        ("lists.range(3)", [0, 1, 2]),
        ("[5, 3, 1].reverse()", [1, 3, 5]),
        ("'abc'.reverse()", "cba"),
        ("[1, 2, 3, 4].slice(1, 3)", [2, 3]),
        ("[3, 2, 1].sort()", [1, 2, 3]),
        ("['b', 'c', 'a'].sort()", ["a", "b", "c"]),
        ("[].sort()", []),
        ("[3, 1, 2].sortBy(i, -i)", [3, 2, 1]),
        ("['bb', 'a', 'cc', 'd'].sortBy(s, size(s))", ["a", "d", "bb", "cc"]),
    ],
)
def test_value(evaluate, source, expected):
    assert evaluate(source) == expected


@pytest.mark.parametrize(
    "source",
    [
        "[1].flatten(-1)",
        "lists.range(-1)",
        "lists.range(10000001)",
        "[1, 2].slice(1, 3)",
        "[1, 2].slice(2, 1)",
        "[1, 2].slice(-1, 1)",
        "[1, 'a'].sort()",
        "[[1], [2]].sort()",
        "[1, 2].sortBy(i, i / 0)",
        "'ab'.sortBy(c, c)",
    ],
)
def test_error(evaluate, source):
    with pytest.raises(celpy.CELEvalError):
        evaluate(source)
