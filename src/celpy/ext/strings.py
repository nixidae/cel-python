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
The ``strings`` extension library.

See https://github.com/google/cel-spec/blob/master/doc/extensions/strings.md
"""

import datetime
import math
import re
import string
from collections.abc import Callable
from decimal import Decimal
from typing import cast

from celpy.celtypes import BoolType, IntType, ListType, StringType, UintType
from celpy.evaluation import CELEvalError, CELFunction, Result
from celpy.ext import overloads

# Unicode White_Space. ``str.strip()`` also removes the separators U+001C to U+001F.
WHITE_SPACE = (
    "\t\n\v\f\r \x85\xa0\u1680\u2000\u2001\u2002\u2003\u2004\u2005\u2006"
    "\u2007\u2008\u2009\u200a\u2028\u2029\u202f\u205f\u3000"
)

LOWER = str.maketrans(string.ascii_uppercase, string.ascii_lowercase)
UPPER = str.maketrans(string.ascii_lowercase, string.ascii_uppercase)

ESCAPES = str.maketrans(
    {
        "\a": r"\a",
        "\b": r"\b",
        "\f": r"\f",
        "\n": r"\n",
        "\r": r"\r",
        "\t": r"\t",
        "\v": r"\v",
        "\\": r"\\",
        '"': r"\"",
        # A surrogate is not a character.
        **{chr(code): "\ufffd" for code in range(0xD800, 0xE000)},
    }
)


# The names of the types in a message, and of a type in ``%s``.
TYPE_NAMES = {
    "BoolType": "bool",
    "BytesType": "bytes",
    "DoubleType": "double",
    "DurationType": "google.protobuf.Duration",
    "IntType": "int",
    "ListType": "list",
    "MapType": "map",
    "NoneType": "null_type",
    "StringType": "string",
    "TimestampType": "google.protobuf.Timestamp",
    "UintType": "uint",
}


def out_of_range(index: int) -> CELEvalError:
    return CELEvalError(f"index out of range: {index}")


@overloads((str, IntType))
def char_at(text: str, index: int) -> Result:
    """``text.charAt(index)``. The index after the last character gives an empty string."""
    if not 0 <= index <= len(text):
        return out_of_range(index)
    return StringType(text[index : index + 1])


@overloads((str, str), (str, str, IntType))
def index_of(text: str, fragment: str, start: int = 0) -> Result:
    """``text.indexOf(fragment, start)``: the first position at or after start, or -1."""
    if not 0 <= start <= len(text):
        return out_of_range(start)
    return IntType(text.find(fragment, start))


@overloads((str, str), (str, str, IntType))
def last_index_of(text: str, fragment: str, start: int | None = None) -> Result:
    """``text.lastIndexOf(fragment, start)``: the last position at or before start, or -1."""
    if start is None:
        return IntType(text.rfind(fragment))
    if not 0 <= start <= len(text):
        return out_of_range(start)
    return IntType(text.rfind(fragment, 0, start + len(fragment)))


@overloads((str,))
def lower_ascii(text: str) -> Result:
    """``text.lowerAscii()``"""
    return StringType(text.translate(LOWER))


@overloads((str,))
def upper_ascii(text: str) -> Result:
    """``text.upperAscii()``"""
    return StringType(text.translate(UPPER))


@overloads((str, str, str), (str, str, str, IntType))
def replace(text: str, old: str, new: str, limit: int = -1) -> Result:
    """``text.replace(old, new, limit)``. A negative limit is no limit."""
    return StringType(text.replace(old, new, max(int(limit), -1)))


@overloads((str, str), (str, str, IntType))
def split(text: str, separator: str, limit: int = -1) -> Result:
    """
    ``text.split(separator, limit)``: at most limit parts. A negative limit is no limit.

    An empty separator gives the characters.
    """
    if limit == 0:
        parts = []
    elif separator:
        parts = text.split(separator, limit - 1 if limit > 0 else -1)
    elif 0 < limit < len(text):
        parts = [*text[: limit - 1], text[limit - 1 :]]
    else:
        parts = list(text)
    return ListType([StringType(part) for part in parts])


@overloads((str, IntType), (str, IntType, IntType))
def substring(text: str, start: int, end: int | None = None) -> Result:
    """``text.substring(start, end)``. The character at end is not included."""
    if end is None:
        end = len(text)
    elif start > end:
        return CELEvalError(f"invalid substring range. start: {start}, end: {end}")
    for index in (start, end):
        if not 0 <= index <= len(text):
            return out_of_range(index)
    return StringType(text[start:end])


@overloads((str,))
def trim(text: str) -> Result:
    """``text.trim()``: without the Unicode white space at both ends."""
    return StringType(text.strip(WHITE_SPACE))


@overloads((str,))
def reverse(text: str) -> Result:
    """``text.reverse()``"""
    return StringType(text[::-1])


@overloads((list,), (list, str))
def join(parts: list[Result], separator: str = "") -> Result:
    """``parts.join(separator)``"""
    for part in parts:
        if not isinstance(part, str):
            return CELEvalError(f"join: invalid input: {part!r}")
    return StringType(separator.join(cast(list[str], parts)))


@overloads((str,))
def quote(text: str) -> Result:
    """
    ``strings.quote(text)``: text as a string literal.

    >>> print(quote('a "word"'))
    "a \\"word\\""
    """
    return StringType(f'"{text.translate(ESCAPES)}"')


def type_name(value: Result) -> str:
    """The name of a value's type in a message."""
    name = type(value).__name__
    return TYPE_NAMES.get(name, name)


def number(value: float) -> str:
    """
    A number in decimal notation, with no exponent.

    >>> [number(value) for value in (1.0, 2.5, 1e21, 1e-7, float("-inf"))]
    ['1', '2.5', '1000000000000000000000', '0.0000001', '-Infinity']
    """
    value = float(value)
    if math.isnan(value):
        return "NaN"
    if math.isinf(value):
        return "Infinity" if value > 0 else "-Infinity"
    text = format(Decimal(float.__repr__(value)), "f")
    return text.rstrip("0").rstrip(".") if "." in text else text


def text_clause(value: Result) -> str:
    """The ``%s`` clause."""
    if value is None:
        return "null"
    if isinstance(value, (bool, BoolType)):
        return "true" if value else "false"
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, float):
        return number(value)
    if isinstance(value, list):
        return f"[{', '.join(map(text_clause, value))}]"
    if isinstance(value, dict):
        items = sorted((text_clause(key), text_clause(value[key])) for key in value)
        return f"{{{', '.join(f'{key}: {item}' for key, item in items)}}}"
    if isinstance(value, type):
        return TYPE_NAMES.get(value.__name__, value.__name__)
    if isinstance(value, (str, int, datetime.datetime, datetime.timedelta)):
        return str(value)
    raise ValueError(
        "string clause can only be used on strings, bools, bytes, ints, doubles, "
        f"maps, lists, types, durations, and timestamps, was given {type_name(value)}"
    )


def decimal_clause(value: Result) -> str:
    """The ``%d`` clause."""
    if isinstance(value, float):
        return number(value)
    if isinstance(value, (IntType, UintType)):
        return str(value)
    raise ValueError(
        f"decimal clause can only be used on integers, was given {type_name(value)}"
    )


def float_clause(clause: str, name: str, precision: int, value: Result) -> str:
    """The ``%f`` and the ``%e`` clause."""
    if isinstance(value, (float, IntType, UintType)):
        operand = float(value)
        if not math.isfinite(operand):
            return number(operand)
        return f"{operand:.{precision}{clause}}"
    raise ValueError(
        f"{name} clause can only be used on doubles, was given {type_name(value)}"
    )


def binary_clause(value: Result) -> str:
    """The ``%b`` clause."""
    if isinstance(value, (BoolType, IntType, UintType)):
        return f"{int(value):b}"
    raise ValueError(
        "only integers and bools can be formatted as binary, "
        f"was given {type_name(value)}"
    )


def hex_clause(value: Result) -> str:
    """The ``%x`` clause."""
    if isinstance(value, (IntType, UintType)):
        return f"{int(value):x}"
    if isinstance(value, str):
        return value.encode("utf-8").hex()
    if isinstance(value, bytes):
        return value.hex()
    raise ValueError(
        "only integers, byte buffers, and strings can be formatted as hex, "
        f"was given {type_name(value)}"
    )


def octal_clause(value: Result) -> str:
    """The ``%o`` clause."""
    if isinstance(value, (IntType, UintType)):
        return f"{int(value):o}"
    raise ValueError(
        f"octal clause can only be used on integers, was given {type_name(value)}"
    )


# The precision is None when the clause has none.
clauses: dict[str, Callable[[int | None, Result], str]] = {
    "s": lambda precision, value: text_clause(value),
    "d": lambda precision, value: decimal_clause(value),
    "f": lambda precision, value: float_clause(
        "f", "fixed-point", 6 if precision is None else precision, value
    ),
    "e": lambda precision, value: float_clause(
        "e", "scientific", 6 if precision is None else precision, value
    ),
    "b": lambda precision, value: binary_clause(value),
    "x": lambda precision, value: hex_clause(value),
    "X": lambda precision, value: hex_clause(value).upper(),
    "o": lambda precision, value: octal_clause(value),
}

MAX_PRECISION = 100

CLAUSE = re.compile(r"%(?:%|(?:\.(?P<precision>[0-9]*))?(?P<clause>.?))", re.DOTALL)


def expand_template(
    template: str,
    arguments: list[Result],
    clauses: dict[str, Callable[[int | None, Result], str]],
    max_precision: int | None = MAX_PRECISION,
) -> Result:
    """
    The template with each clause replaced by the next argument.

    The function of a clause raises :exc:`ValueError` for a value it does not accept.
    """
    used = 0

    def expand(match: re.Match[str]) -> str:
        nonlocal used
        if match.group() == "%%":
            return "%"
        if used >= len(arguments):
            raise ValueError(f"index {used} out of range")
        value = arguments[used]
        used += 1
        digits, letter = match.group("precision", "clause")
        if not letter:
            raise ValueError("unexpected end of string")
        if digits == "":
            raise ValueError("could not parse formatting clause: no precision")
        precision = None if digits is None else int(digits)
        if max_precision is not None and (precision or 0) > max_precision:
            raise ValueError(
                f"precision {precision} exceeds maximum allowed precision {max_precision}"
            )
        if letter not in clauses:
            raise ValueError(
                "could not parse formatting clause: "
                f'unrecognized formatting clause "{letter}"'
            )
        return clauses[letter](precision, value)

    try:
        return StringType(CLAUSE.sub(expand, template))
    except ValueError as ex:
        return CELEvalError(ex.args[0], ex.__class__, ex.args)


@overloads((str, list))
def format_template(template: str, arguments: list[Result]) -> Result:
    """``template.format(arguments)``"""
    return expand_template(template, arguments, clauses)


functions: dict[str, CELFunction] = {
    "charAt": char_at,
    "format": format_template,
    "indexOf": index_of,
    "join": join,
    "lastIndexOf": last_index_of,
    "lowerAscii": lower_ascii,
    "replace": replace,
    "reverse": reverse,
    "split": split,
    "strings.quote": quote,
    "substring": substring,
    "trim": trim,
    "upperAscii": upper_ascii,
}
