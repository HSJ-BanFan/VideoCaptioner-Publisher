"""Structural contract: every default config leaf is addressable by config set/get."""

from argparse import Namespace
from typing import Any, Iterator

import pytest

from videocaptioner.cli import exit_codes as EXIT
from videocaptioner.cli.commands import config_cmd
from videocaptioner.cli.config import DEFAULTS, build_config, get
from videocaptioner.cli.main import main


def _default_leaves(defaults: dict[str, Any], prefix: str = "") -> Iterator[tuple[str, Any]]:
    for key, value in defaults.items():
        dotted = f"{prefix}.{key}" if prefix else key
        if isinstance(value, dict):
            yield from _default_leaves(value, dotted)
        else:
            yield dotted, value


_DEFAULT_LEAVES = list(_default_leaves(DEFAULTS))


def _sample_value(default: Any) -> Any:
    # Nullable defaults have no built-in value; the CLI must still accept a typed scalar.
    return 1.5 if default is None else default


@pytest.mark.parametrize(
    "key,default",
    [pytest.param(key, default, id=key) for key, default in _DEFAULT_LEAVES],
)
def test_every_default_config_key_round_trips_through_config_commands(
    key: str, default: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    expected = _sample_value(default)

    assert (
        config_cmd.run(
            Namespace(config_action="set", key=key, value=str(expected)), {}
        )
        == EXIT.SUCCESS
    )
    config = build_config()
    stored = get(config, key)
    assert stored == expected
    assert type(stored) is type(expected)

    assert config_cmd.run(Namespace(config_action="get", key=key), config) == EXIT.SUCCESS
    capsys.readouterr()


def test_nullable_soft_max_rate_default_is_readable(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["config", "get", "dubbing.global_qp_soft_max_rate"]) == EXIT.SUCCESS
    assert capsys.readouterr().out.strip() == "None"


def test_nullable_soft_max_rate_accepts_numeric_cli_value(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["config", "set", "dubbing.global_qp_soft_max_rate", "1.20"]) == EXIT.SUCCESS
    capsys.readouterr()

    assert build_config()["dubbing"]["global_qp_soft_max_rate"] == pytest.approx(1.20)

    assert main(["config", "get", "dubbing.global_qp_soft_max_rate"]) == EXIT.SUCCESS
    assert capsys.readouterr().out.strip() == "1.2"
