"""Checks CSV, JSON, Excel, SQLite, and SQL loading, and that a non-SELECT query is refused."""

import io
import sqlite3

import pandas as pd
import pytest

from mlblox.errors import UserDataError
from mlblox.ingest import guard_select, ingest_file
from mlblox.profile import profile_frame


def test_csv_semicolon_and_decimal_comma():
    content = "sepal;species\n1,5;setosa\n2,5;virginica\n".encode()
    loaded = ingest_file("flowers.csv", content)
    assert loaded.frame is not None
    assert list(loaded.frame.columns) == ["sepal", "species"]
    assert loaded.frame["sepal"].tolist() == [1.5, 2.5]
    profile = profile_frame(loaded.frame)
    assert profile["suggested_target"] == "species"
    assert profile["suggested_task"] == "classification"


def test_json_records():
    content = b'[{"measure": 1, "species": "setosa"}, {"measure": 2, "species": "virginica"}]'
    loaded = ingest_file("flowers.json", content)
    assert loaded.frame is not None
    assert len(loaded.frame) == 2


def test_excel_sheet():
    buffer = io.BytesIO()
    pd.DataFrame({"measure": [1, 2, 3], "species": ["a", "b", "a"]}).to_excel(buffer, index=False)
    loaded = ingest_file("flowers.xlsx", buffer.getvalue())
    assert loaded.frame is not None
    assert "species" in loaded.frame.columns
    assert loaded.sheets


def test_sqlite_file(tmp_path):
    path = tmp_path / "flowers.sqlite"
    connection = sqlite3.connect(path)
    connection.execute("CREATE TABLE flowers (measure REAL, species TEXT)")
    connection.execute("INSERT INTO flowers VALUES (1.0, 'setosa'), (2.0, 'virginica')")
    connection.commit()
    connection.close()
    loaded = ingest_file(path.name, path.read_bytes())
    assert loaded.kind == "sqlite"
    assert loaded.tables == ["flowers"]
    assert loaded.frame is not None
    assert len(loaded.frame) == 2


def test_sql_script():
    script = b"CREATE TABLE flowers (measure REAL, species TEXT);\nINSERT INTO flowers VALUES (1.0, 'setosa');\n"
    loaded = ingest_file("flowers.sql", script)
    assert loaded.kind == "sqlite"
    assert loaded.tables == ["flowers"]
    assert loaded.frame is not None
    assert loaded.frame.iloc[0]["species"] == "setosa"


def test_delete_query_is_refused():
    with pytest.raises(UserDataError, match="SELECT"):
        guard_select("DELETE FROM flowers")
