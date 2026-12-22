# SPDX-Copyright: Copyright (c) Capital One Services, LLC
# SPDX-License-Identifier: Apache-2.0
"""
Test the strings extension library where the conformance suite has no scenario.
"""

import pytest

import celpy
from celpy.ext import strings


@pytest.fixture(params=[celpy.InterpretedRunner, celpy.CompiledRunner])
def evaluate(request):
    env = celpy.Environment(runner_class=request.param)

    def run(source):
        return env.program(env.compile(source), functions=strings.functions).evaluate(
            {}
        )

    yield run
    celpy.celparser.CELParser.CEL_PARSER = None


@pytest.mark.parametrize(
    "source, expected",
    [
        ("'abc'.split('')", ["a", "b", "c"]),
        ("'abc'.split('', 2)", ["a", "bc"]),
        ("'abc'.split('', 5)", ["a", "b", "c"]),
        ("''.split('')", []),
        ("''.split(',')", [""]),
        ("'a,b,c'.split(',', 2)", ["a", "b,c"]),
        ("'abc'.replace('', '-')", "-a-b-c-"),
        ("'aaa'.replace('a', 'b', 0)", "aaa"),
        ("'\\u001ctext\\u001f'.trim()", "\x1ctext\x1f"),
        ("'%.0f'.format([-0.4])", "-0"),
        ("'%x %b %o'.format([-30, -5, -8])", "-1e -101 -10"),
        ("'%s'.format([1e21])", "1000000000000000000000"),
        ("'%d'.format([1.5])", "1.5"),
    ],
)
def test_value(evaluate, source, expected):
    assert evaluate(source) == expected


@pytest.mark.parametrize(
    "source",
    [
        "'%'.format([1])",
        "'%.f'.format([1.5])",
        "'%.101f'.format([1.5])",
        "'%d'.format([true])",
        "'%f'.format(['1'])",
        "[1].join()",
        "'a'.charAt(1u)",
        "'a'.charAt(1/0)",
        "'a'.charAt()",
    ],
)
def test_error(evaluate, source):
    with pytest.raises(celpy.CELEvalError):
        evaluate(source)
