from vnag.local import generate_function_schema


def sample_tool(
    path: str,
    expected_occurrences: int | None = None,
    replace_all: bool = True,
    alt_value: int | str = 1,
) -> str:
    return path


def test_optional_type_generates_nullable_schema() -> None:
    schema: dict = generate_function_schema(sample_tool)
    properties: dict = schema["properties"]

    assert properties["path"] == {"type": "string"}
    assert properties["replace_all"] == {"type": "boolean"}
    assert properties["expected_occurrences"] == {"type": "integer", "nullable": True}
    assert properties["alt_value"] == {"type": "string"}
    assert schema["required"] == ["path"]
