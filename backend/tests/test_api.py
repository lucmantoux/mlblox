"""Checks the health and catalog routes, and that a CSV upload suggests a class target."""

from fastapi.testclient import TestClient

from mlblox.main import app


def test_health_and_catalog():
    client = TestClient(app)
    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"
    catalog = client.get("/api/catalog")
    assert catalog.status_code == 200
    types = {block["type"] for block in catalog.json()["blocks"]}
    assert {"linear", "knn", "kmeans", "tree", "random_forest", "xgboost", "svm", "neural_net"} <= types
    assert "denormalise" not in types
    svm = next(block for block in catalog.json()["blocks"] if block["type"] == "svm")
    kernel = next(param for param in svm["params"] if param["key"] == "kernel")
    assert kernel["options"] == ["rbf", "linear", "poly"]
    for block in catalog.json()["blocks"]:
        if block["category"] != "model":
            continue
        equations = block["theory"]["equations"]
        assert equations, block["type"]
        assert all(item["caption"] and item["expression"] for item in equations)


def test_library_lists_and_reads_flowers():
    client = TestClient(app)
    listed = client.get("/api/library")
    assert listed.status_code == 200
    names = {item["name"] for item in listed.json()}
    assert "flowers.csv" in names
    opened = client.get("/api/library/file", params={"name": "flowers.csv"})
    assert opened.status_code == 200
    body = opened.json()
    assert body["profile"]["rows"] == 180
    assert body["profile"]["suggested_target"] == "species"
    assert body["profile"]["suggested_task"] == "classification"
    missing = client.get("/api/library/file", params={"name": "../pyproject.toml"})
    assert missing.status_code == 400


def test_library_reads_the_red_wine_quality_table():
    client = TestClient(app)
    listed = client.get("/api/library")
    assert listed.status_code == 200
    names = {item["name"] for item in listed.json()}
    assert "winequality-red.csv" in names
    opened = client.get("/api/library/file", params={"name": "winequality-red.csv"})
    assert opened.status_code == 200
    body = opened.json()
    assert body["profile"]["rows"] == 1599
    assert body["profile"]["column_count"] == 12
    columns = body["profile"]["columns"]
    assert columns[-1]["name"] == "quality"
    assert body["profile"]["suggested_target"] == "quality"
    assert body["profile"]["suggested_task"] == "classification"
    assert any(column["name"] == "alcohol" for column in columns)


def test_library_reads_the_greenhouse_database():
    client = TestClient(app)
    opened = client.get("/api/library/file", params={"name": "greenhouse.sqlite"})
    assert opened.status_code == 200
    body = opened.json()
    assert body["profile"]["rows"] == 2400
    assert body["profile"]["suggested_target"] == "species"
    species = next(column for column in body["profile"]["columns"] if column["name"] == "species")
    assert species["unique"] == 3


def test_upload_csv_suggests_a_class_target():
    client = TestClient(app)
    response = client.post(
        "/api/datasets",
        files={"file": ("flowers.csv", b"measure,species\n1,setosa\n2,virginica\n3,setosa\n", "text/csv")},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["profile"]["suggested_target"] == "species"
    assert body["profile"]["suggested_task"] == "classification"
