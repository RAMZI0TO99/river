from __future__ import annotations

import importlib
import sys
import types
import typing

import pytest

import river.stream as river_stream


class FakeExpression:
    def __init__(self, expression: str) -> None:
        self.expression = expression

    def __bool__(self) -> bool:
        raise ValueError("The truth value of an Expression is ambiguous")


class FakeDataFrame:
    def __init__(self, columns: dict[str, list[typing.Any]]) -> None:
        self._columns = columns
        self._length = len(next(iter(columns.values()), []))

    def __len__(self) -> int:
        return self._length

    def __getitem__(self, key: str) -> FakeExpression:
        return FakeExpression(key)

    def get_column_names(self) -> list[str]:
        return list(self._columns)

    def evaluate(self, expression: str, i1: int, i2: int) -> list[typing.Any]:
        return self._columns[expression][i1:i2]


def _ensure_list(value: typing.Any) -> list[typing.Any]:
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


def _ensure_strings_from_expressions(value: typing.Any) -> typing.Any:
    if value is None:
        return None
    if isinstance(value, FakeExpression):
        return value.expression
    if isinstance(value, (list, tuple)):
        return [item.expression if isinstance(item, FakeExpression) else item for item in value]
    return value


class FakeVaexUtilsModule(types.ModuleType):
    _ensure_list: typing.Callable[[typing.Any], list[typing.Any]]
    _ensure_strings_from_expressions: typing.Callable[[typing.Any], typing.Any]


class FakeVaexModule(types.ModuleType):
    utils: FakeVaexUtilsModule


@pytest.fixture
def iter_vaex_fn(
    monkeypatch: pytest.MonkeyPatch,
) -> typing.Iterator[typing.Callable[..., typing.Any]]:
    fake_vaex = FakeVaexModule("vaex")
    fake_utils = FakeVaexUtilsModule("vaex.utils")
    fake_utils._ensure_list = _ensure_list
    fake_utils._ensure_strings_from_expressions = _ensure_strings_from_expressions
    fake_vaex.utils = fake_utils

    previous_module = sys.modules.get("river.stream.iter_vaex")
    had_attr = hasattr(river_stream, "iter_vaex")
    previous_attr = getattr(river_stream, "iter_vaex", None)

    monkeypatch.setitem(sys.modules, "vaex", fake_vaex)
    monkeypatch.setitem(sys.modules, "vaex.utils", fake_utils)
    sys.modules.pop("river.stream.iter_vaex", None)

    try:
        module = importlib.import_module("river.stream.iter_vaex")
        yield module.iter_vaex
    finally:
        if previous_module is None:
            sys.modules.pop("river.stream.iter_vaex", None)
        else:
            sys.modules["river.stream.iter_vaex"] = previous_module
        if had_attr:
            setattr(river_stream, "iter_vaex", previous_attr)
        elif hasattr(river_stream, "iter_vaex"):
            delattr(river_stream, "iter_vaex")


def test_iter_vaex_without_target_yields_none(
    iter_vaex_fn: typing.Callable[..., typing.Any],
) -> None:
    frame = FakeDataFrame({"a": [1, 2], "b": ["x", "y"]})

    assert list(iter_vaex_fn(frame)) == [
        ({"a": 1, "b": "x"}, None),
        ({"a": 2, "b": "y"}, None),
    ]


def test_iter_vaex_single_target_name_is_excluded_from_features(
    iter_vaex_fn: typing.Callable[..., typing.Any],
) -> None:
    frame = FakeDataFrame({"a": [1, 2], "b": [10, 20], "y": [0, 1]})

    assert list(iter_vaex_fn(frame, y="y")) == [
        ({"a": 1, "b": 10}, 0),
        ({"a": 2, "b": 20}, 1),
    ]


def test_iter_vaex_single_target_expression_is_excluded_from_features(
    iter_vaex_fn: typing.Callable[..., typing.Any],
) -> None:
    frame = FakeDataFrame({"a": [1, 2], "y": [0, 1]})

    assert list(iter_vaex_fn(frame, y=frame["y"])) == [
        ({"a": 1}, 0),
        ({"a": 2}, 1),
    ]


def test_iter_vaex_multioutput_targets(
    iter_vaex_fn: typing.Callable[..., typing.Any],
) -> None:
    frame = FakeDataFrame({"a": [1, 2], "y1": [10, 20], "y2": [100, 200]})
    expected = [
        ({"a": 1}, {"y1": 10, "y2": 100}),
        ({"a": 2}, {"y1": 20, "y2": 200}),
    ]

    assert list(iter_vaex_fn(frame, y=["y1", "y2"])) == expected
    assert list(iter_vaex_fn(frame, y=[frame["y1"], frame["y2"]])) == expected


def test_iter_vaex_feature_subset_and_expression_feature(
    iter_vaex_fn: typing.Callable[..., typing.Any],
) -> None:
    frame = FakeDataFrame({"a": [1, 2], "b": [3, 4], "y": [0, 1]})

    assert list(iter_vaex_fn(frame, y="y", features=["a", "y"])) == [
        ({"a": 1}, 0),
        ({"a": 2}, 1),
    ]
    assert list(iter_vaex_fn(frame, features="a")) == [
        ({"a": 1}, None),
        ({"a": 2}, None),
    ]
    assert list(iter_vaex_fn(frame, features=frame["a"])) == [
        ({"a": 1}, None),
        ({"a": 2}, None),
    ]


@pytest.mark.parametrize("empty_features", [None, "", []])
def test_iter_vaex_empty_features_uses_all_columns(
    iter_vaex_fn: typing.Callable[..., typing.Any],
    empty_features: str | list[str] | None,
) -> None:
    frame = FakeDataFrame({"a": [1, 2], "b": [3, 4]})

    assert list(iter_vaex_fn(frame, features=empty_features)) == [
        ({"a": 1, "b": 3}, None),
        ({"a": 2, "b": 4}, None),
    ]


@pytest.mark.parametrize("empty_target", [None, "", []])
def test_iter_vaex_empty_target_yields_none(
    iter_vaex_fn: typing.Callable[..., typing.Any],
    empty_target: str | list[str] | None,
) -> None:
    frame = FakeDataFrame({"a": [1, 2]})

    assert list(iter_vaex_fn(frame, y=empty_target)) == [
        ({"a": 1}, None),
        ({"a": 2}, None),
    ]


def test_iter_vaex_empty_dataframe(
    iter_vaex_fn: typing.Callable[..., typing.Any],
) -> None:
    frame = FakeDataFrame({"a": [], "y": []})

    assert list(iter_vaex_fn(frame)) == []
    assert list(iter_vaex_fn(frame, y="y")) == []
