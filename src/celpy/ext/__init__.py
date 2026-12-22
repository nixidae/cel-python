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
The extension libraries of cel-go, as functions for :py:meth:`celpy.Environment.program`.

An extension is not part of the CEL specification, so an application has to ask for it.
Each module has the functions of one library, in ``functions``.

>>> import celpy
>>> from celpy.ext import strings
>>> env = celpy.Environment()
>>> env.program(env.compile("'tacocat'.charAt(3)"), functions=strings.functions).evaluate({})
StringType('o')

See https://pkg.go.dev/github.com/google/cel-go/ext
"""

from collections.abc import Callable, Sequence
from functools import wraps

from celpy.evaluation import CELEvalError, CELFunction, Result


def overloads(*signatures: Sequence[type]) -> Callable[[CELFunction], CELFunction]:
    """
    Limit a function to arguments that have an overload.

    An argument that is an error is the result.

    >>> @overloads((str,), (str, int))
    ... def example(*arguments):
    ...     return len(arguments)
    >>> example("a", 1)
    2
    >>> example(1, "a")
    Traceback (most recent call last):
    ...
    TypeError: no such overload: example(int, str)
    """

    def decorator(function: CELFunction) -> CELFunction:
        @wraps(function)
        def checked(*arguments: Result) -> Result:
            for argument in arguments:
                if isinstance(argument, CELEvalError):
                    return argument
            for signature in signatures:
                if len(signature) == len(arguments) and all(
                    map(isinstance, arguments, signature)
                ):
                    return function(*arguments)
            names = ", ".join(type(argument).__name__ for argument in arguments)
            raise TypeError(f"no such overload: {function.__name__}({names})")

        return checked

    return decorator
