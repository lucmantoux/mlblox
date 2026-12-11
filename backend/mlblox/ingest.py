"""Load CSV, JSON, Excel, SQLite, and SQL scripts into tables, and run a single SELECT on an uploaded database."""

import csv
import io
import json
import re
import sqlite3
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from mlblox.errors import UserDataError
from mlblox.settings import MAX_BYTES, MAX_ROWS, MAX_UPLOAD_MB
_DENY_SQL = {
    getattr(sqlite3, "SQLITE_ATTACH", 24),
    getattr(sqlite3, "SQLITE_DETACH", 25),
    getattr(sqlite3, "SQLITE_PRAGMA", 19),
}


@dataclass
class Loaded:
    kind: str
    frame: pd.DataFrame | None
    database: bytes | None
    sheets: list[str] = field(default_factory=list)
    sheet: str | None = None
    tables: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


@dataclass
class QueryResult:
    frame: pd.DataFrame
    warnings: list[str]


def ingest_file(filename: str, content: bytes, sheet: str | None = None) -> Loaded:
    if len(content) > MAX_BYTES:
        raise UserDataError(f"Files are limited to {MAX_UPLOAD_MB} MB.")
    if not content:
        raise UserDataError("This file is empty.")
    kind = _detect(filename, content)
    if kind == "excel":
        frame, sheets, chosen, warnings = _read_excel(content, Path(filename).suffix.lower(), sheet)
        frame, more = prepare_frame(frame)
        return Loaded(
            kind="table",
            frame=frame,
            database=None,
            sheets=sheets,
            sheet=chosen,
            warnings=[*warnings, *more],
        )
    if kind == "sqlite":
        return _load_sqlite(content)
    if kind == "sqlscript":
        return _load_script(content)
    if kind == "json":
        frame = _read_json(content, Path(filename).suffix.lower())
        frame, warnings = prepare_frame(frame)
        return Loaded(kind="table", frame=frame, database=None, warnings=warnings)
    frame, warnings = _read_delimited(content, Path(filename).suffix.lower())
    frame, more = prepare_frame(frame)
    return Loaded(kind="table", frame=frame, database=None, warnings=[*warnings, *more])


def reparse_sheet(filename: str, content: bytes, sheet: str) -> Loaded:
    if not content:
        raise UserDataError("The original file is no longer available. Upload it again.")
    return ingest_file(filename, content, sheet=sheet)


def run_select(path: Path, query: str) -> QueryResult:
    statement = guard_select(query)
    uri = f"file:{path}?mode=ro"
    try:
        connection = sqlite3.connect(uri, uri=True)
        try:
            frame = pd.read_sql_query(statement, connection)
        finally:
            connection.close()
    except UserDataError:
        raise
    except Exception as exc:
        raise UserDataError(f"The query failed: {exc}") from exc
    warnings: list[str] = []
    if len(frame) > MAX_ROWS:
        frame = frame.iloc[:MAX_ROWS].copy()
        warnings.append(f"Only the first {MAX_ROWS:,} rows were loaded.")
    frame, more = prepare_frame(frame)
    return QueryResult(frame=frame, warnings=[*warnings, *more])


def guard_select(query: str) -> str:
    stripped = _strip_comments(query).strip()
    if not stripped:
        raise UserDataError("Write a SELECT query.")
    parts = [part.strip() for part in stripped.split(";") if part.strip()]
    if len(parts) != 1:
        raise UserDataError("Send one statement at a time.")
    statement = parts[0]
    head = statement.lstrip("(").lower()
    if not (head.startswith("select") or head.startswith("with")):
        raise UserDataError("Only SELECT queries are allowed.")
    if re.search(r"\b(attach|detach|pragma|load_extension)\b", statement, re.IGNORECASE):
        raise UserDataError("That query is not allowed.")
    return statement


def quote_ident(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def prepare_frame(frame: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    warnings: list[str] = []
    if len(frame) > MAX_ROWS:
        frame = frame.iloc[:MAX_ROWS].copy()
        warnings.append(f"Only the first {MAX_ROWS:,} rows were loaded.")
    else:
        frame = frame.copy()
    names: list[str] = []
    seen: dict[str, int] = {}
    for column in frame.columns:
        name = str(column).strip() or "feature"
        count = seen.get(name, 0) + 1
        seen[name] = count
        if count > 1:
            renamed = f"{name}_{count}"
            warnings.append(f"Renamed duplicate feature {name} to {renamed}.")
            name = renamed
        names.append(name)
    frame.columns = names
    converted = False
    dated = False
    for column in list(frame.columns):
        softened, change = _soften(frame[column])
        frame[column] = softened
        converted = converted or change == "number"
        dated = dated or change == "date"
    frame = frame.dropna(axis=1, how="all")
    if frame.shape[1] == 0:
        raise UserDataError("No features were found in this file.")
    if converted:
        warnings.append("Some features arrived as text and were read as numbers.")
    if dated:
        warnings.append("Some features were read as dates.")
    return frame, warnings


def _detect(filename: str, content: bytes) -> str:
    suffix = Path(filename).suffix.lower()
    if content.startswith(b"SQLite format 3\x00"):
        return "sqlite"
    if suffix in {".db", ".sqlite", ".sqlite3"}:
        return "sqlite"
    if suffix == ".sql":
        return "sqlscript"
    if suffix in {".xlsx", ".xls"}:
        return "excel"
    if suffix in {".json", ".jsonl"}:
        return "json"
    if suffix in {".csv", ".tsv", ".txt"}:
        return "delimited"
    head = content.lstrip()[:1]
    if head in {b"{", b"["}:
        return "json"
    if content.startswith(b"PK"):
        return "excel"
    sample = content[:4000].lower()
    if b"create table" in sample:
        return "sqlscript"
    return "delimited"


def _read_delimited(content: bytes, suffix: str) -> tuple[pd.DataFrame, list[str]]:
    text = _decode(content)
    frame, separator = _best_table(text, suffix)
    warnings: list[str] = []
    if separator != ",":
        warnings.append(f"Detected separator {separator!r}.")
    if frame.shape[1] >= 2 and all(_numeric_name(column) for column in frame.columns) and len(frame) >= 1:
        retry = _read_csv(text, separator, header=None)
        retry.columns = [f"feature_{index + 1}" for index in range(retry.shape[1])]
        warnings.append("The first row looked like data, so features were named feature_1, feature_2, and so on.")
        frame = retry
    return frame, warnings


def _best_table(text: str, suffix: str) -> tuple[pd.DataFrame, str]:
    if suffix == ".tsv":
        return _read_csv(text, "\t"), "\t"
    sniffed = _sniff(text)
    best: tuple[tuple[int, int, int], pd.DataFrame, str] | None = None
    for separator in dict.fromkeys([sniffed, ",", ";", "\t", "|"]):
        try:
            frame = _read_csv(text, separator)
        except Exception:
            continue
        names = " ".join(str(column) for column in frame.columns)
        penalty = sum(5 for other in (",", ";", "\t", "|") if other != separator and other in names)
        rank = (frame.shape[1] - penalty, frame.shape[1], 1 if separator == sniffed else 0)
        if best is None or rank > best[0]:
            best = (rank, frame, separator)
    if best is None:
        raise UserDataError("Could not read this table.")
    return best[1], best[2]


def _read_csv(text: str, separator: str, header: int | None = 0) -> pd.DataFrame:
    try:
        return pd.read_csv(io.StringIO(text), sep=separator, nrows=MAX_ROWS, header=header)
    except Exception:
        return pd.read_csv(
            io.StringIO(text),
            sep=re.escape(separator),
            nrows=MAX_ROWS,
            header=header,
            engine="python",
        )


def _read_json(content: bytes, suffix: str) -> pd.DataFrame:
    text = _decode(content)
    if suffix == ".jsonl":
        try:
            return pd.read_json(io.StringIO(text), lines=True)
        except Exception as exc:
            raise UserDataError(f"Could not read this JSON lines file: {exc}") from exc
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        try:
            return pd.read_json(io.StringIO(text), lines=True)
        except Exception as exc:
            raise UserDataError(f"Could not read this JSON file: {exc}") from exc
    return _frame_from_json(data)


def _frame_from_json(data: object) -> pd.DataFrame:
    if isinstance(data, list):
        if not data:
            raise UserDataError("The JSON list is empty.")
        if isinstance(data[0], dict):
            return pd.DataFrame(data)
        raise UserDataError("The JSON list should contain one object per row.")
    if isinstance(data, dict):
        for key in ("data", "rows", "records", "items", "result"):
            value = data.get(key)
            if isinstance(value, list):
                return _frame_from_json(value)
        if data and all(isinstance(value, list) for value in data.values()):
            return pd.DataFrame(data)
        if data and all(not isinstance(value, (list, dict)) for value in data.values()):
            return pd.DataFrame([data])
    raise UserDataError("Could not find a table in this JSON.")


def _read_excel(
    content: bytes, suffix: str, sheet: str | None
) -> tuple[pd.DataFrame, list[str], str, list[str]]:
    engine = "xlrd" if suffix == ".xls" else "openpyxl"
    buffer = io.BytesIO(content)
    try:
        workbook = pd.ExcelFile(buffer, engine=engine)
        sheets = [str(name) for name in workbook.sheet_names]
        if not sheets:
            raise UserDataError("This spreadsheet has no sheets.")
        if sheet and sheet not in sheets:
            raise UserDataError(f"No sheet named {sheet}. Found: {', '.join(sheets)}.")
        chosen = sheet if sheet in sheets else sheets[0]
        frame = pd.read_excel(workbook, sheet_name=chosen)
    except UserDataError:
        raise
    except Exception as exc:
        raise UserDataError(f"Could not read this spreadsheet: {exc}") from exc
    warnings: list[str] = []
    if len(sheets) > 1:
        warnings.append(f"Loaded sheet {chosen}. Other sheets: {', '.join(s for s in sheets if s != chosen)}.")
    return frame, sheets, chosen, warnings


def _load_sqlite(content: bytes) -> Loaded:
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "upload.sqlite"
        path.write_bytes(content)
        tables, frame = _first_table(path)
    warnings = []
    if len(tables) > 1:
        warnings.append("Loaded the first table. Choose another with a SELECT query.")
    frame, more = prepare_frame(frame)
    return Loaded(
        kind="sqlite",
        frame=frame,
        database=content,
        tables=tables,
        warnings=[*warnings, *more],
    )


def _load_script(content: bytes) -> Loaded:
    script = _decode(content)
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "script.sqlite"
        connection = sqlite3.connect(path)
        connection.set_authorizer(_authorizer)
        try:
            connection.executescript(script)
        except sqlite3.Error as exc:
            raise UserDataError(f"Could not run this SQL script: {exc}") from exc
        finally:
            connection.close()
        tables, frame = _first_table(path)
        database = path.read_bytes()
    frame, warnings = prepare_frame(frame)
    return Loaded(kind="sqlite", frame=frame, database=database, tables=tables, warnings=warnings)


def _first_table(path: Path) -> tuple[list[str], pd.DataFrame]:
    connection = sqlite3.connect(path)
    try:
        tables = _tables(connection)
        if not tables:
            raise UserDataError("This database has no tables.")
        frame = pd.read_sql_query(f"SELECT * FROM {quote_ident(tables[0])}", connection)
    finally:
        connection.close()
    if len(frame) > MAX_ROWS:
        frame = frame.iloc[:MAX_ROWS].copy()
    return tables, frame


def _tables(connection: sqlite3.Connection) -> list[str]:
    rows = connection.execute(
        "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
    ).fetchall()
    return [str(row[0]) for row in rows]


def _authorizer(action: int, arg1: str | None, arg2: str | None, db_name: str | None, trigger: str | None) -> int:
    del arg1, arg2, db_name, trigger
    if action in _DENY_SQL:
        return sqlite3.SQLITE_DENY
    return sqlite3.SQLITE_OK


def _decode(content: bytes) -> str:
    if content.startswith((b"\xff\xfe", b"\xfe\xff")):
        return content.decode("utf-16")
    for encoding in ("utf-8-sig", "utf-8"):
        try:
            return content.decode(encoding)
        except UnicodeDecodeError:
            continue
    return content.decode("latin-1")


def _sniff(text: str) -> str:
    sample = text[:8192]
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
    except csv.Error:
        return ","
    separator = dialect.delimiter
    if separator not in {",", ";", "\t", "|"}:
        return ","
    return separator


def _soften(series: pd.Series) -> tuple[pd.Series, str | None]:
    if (
        pd.api.types.is_datetime64_any_dtype(series)
        or pd.api.types.is_numeric_dtype(series)
        or pd.api.types.is_bool_dtype(series)
    ):
        return series, None
    if not (pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series)):
        return series, None
    numeric = _as_numeric(series)
    if numeric is not None:
        return numeric, "number"
    dates = _as_dates(series)
    if dates is not None:
        return dates, "date"
    return series, None


def _as_numeric(series: pd.Series) -> pd.Series | None:
    sample = [str(value).strip() for value in series.dropna().head(50)]
    if not sample:
        return None
    comma_decimal = sum(bool(re.fullmatch(r"-?\d+,\d+", value)) for value in sample) / len(sample) > 0.6
    thousands = sum(bool(re.fullmatch(r"-?\d{1,3}(,\d{3})+(\.\d+)?", value)) for value in sample) / len(sample) > 0.6

    def clean(value: object) -> object:
        if pd.isna(value):
            return value
        raw = str(value).strip().replace(" ", "")
        if raw == "":
            return None
        if comma_decimal:
            raw = raw.replace(".", "").replace(",", ".") if raw.count(",") == 1 else raw.replace(",", ".")
        elif thousands:
            raw = raw.replace(",", "")
        return raw

    cleaned = series.map(clean)
    converted = pd.to_numeric(cleaned, errors="coerce")
    nonempty = cleaned.map(lambda value: isinstance(value, str) and value != "")
    if int(nonempty.sum()) == 0:
        return None
    if float(converted[nonempty].notna().mean()) >= 0.9:
        return converted
    return None


def _as_dates(series: pd.Series) -> pd.Series | None:
    sample = [str(value) for value in series.dropna().head(30)]
    if not sample:
        return None
    matched = sum(bool(re.search(r"\d{4}[-/]\d{1,2}[-/]\d{1,2}|\d{1,2}[-/]\d{1,2}[-/]\d{2,4}", value)) for value in sample)
    if matched / len(sample) < 0.8:
        return None
    try:
        parsed = pd.to_datetime(series, errors="coerce")
    except (TypeError, ValueError):
        return None
    present = int(series.notna().sum())
    if present and parsed.notna().sum() / present >= 0.8:
        return parsed
    return None


def _strip_comments(query: str) -> str:
    without_blocks = re.sub(r"/\*.*?\*/", " ", query, flags=re.DOTALL)
    lines = []
    for line in without_blocks.splitlines():
        if "--" in line:
            line = line.split("--", 1)[0]
        lines.append(line)
    return "\n".join(lines)


def _numeric_name(name: object) -> bool:
    if isinstance(name, bool):
        return False
    if isinstance(name, (int, float)):
        return True
    try:
        float(str(name))
    except (TypeError, ValueError):
        return False
    return True
