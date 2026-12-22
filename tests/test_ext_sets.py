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
Test the sets extension library.
"""

import pytest

import celpy
from celpy.ext import sets


@pytest.fixture(params=[celpy.InterpretedRunner, celpy.CompiledRunner])
def evaluate(request):
    celpy.celparser.CELParser.CEL_PARSER = None
    env = celpy.Environment(runner_class=request.param)
    functions = sets.functions

    def run(source):
        return env.program(env.compile(source), functions=functions).evaluate({})

    yield run
    celpy.celparser.CELParser.CEL_PARSER = None


@pytest.mark.parametrize(
    "source, expected",
    [
        ("sets.contains([1, 2, 3], [2, 3])", True),
        ("sets.contains([], [1])", False),
        ("sets.contains([1], [])", True),
        ("sets.equivalent([1, 2, 1], [2, 1])", True),
        ("sets.equivalent([1], [1, 2])", False),
        ("sets.intersects([1], [1, 2])", True),
        ("sets.intersects([1], [])", False),
    ],
)
def test_value(evaluate, source, expected):
    assert evaluate(source) == expected


@pytest.mark.parametrize(
    "source",
    [
        "sets.contains([1], 1)",
        "sets.contains([1 / 0], [1])",
    ],
)
def test_error(evaluate, source):
    with pytest.raises(celpy.CELEvalError):
        evaluate(source)
