import json

import grpc
import pytest

from shardline import __version__, cli
from shardline.v1 import worker_pb2


def test_version_prints_the_package_version(capsys):
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["--version"])

    assert exit_info.value.code == 0
    assert capsys.readouterr().out == f"shardline {__version__}\n"


def test_stats_json_prints_worker_and_device_data(monkeypatch, capsys):
    stats = worker_pb2.GetStatsResponse(
        worker_id="worker-1",
        hostname="host",
        protocol="shardline.v1",
        worker_version="1.0",
        devices=[
            worker_pb2.DeviceInfo(
                kind=worker_pb2.DEVICE_KIND_CPU,
                name="Test CPU",
                usable_memory_bytes=1024,
                total_memory_bytes=2048,
            )
        ],
    )

    class FakeClient:
        def __init__(self, target):
            assert target == "worker.example:50051"

        def __enter__(self):
            return self

        def __exit__(self, *exc_info):
            pass

        def get_stats(self):
            return stats

    monkeypatch.setattr("shardline.client.WorkerClient", FakeClient)
    assert cli.main(["stats", "worker.example:50051", "--json"]) == 0

    result = json.loads(capsys.readouterr().out)
    assert result == {
        "worker_id": "worker-1",
        "hostname": "host",
        "protocol": "shardline.v1",
        "worker_version": "1.0",
        "devices": [
            {
                "kind": "cpu",
                "name": "Test CPU",
                "usable_memory_bytes": 1024,
                "total_memory_bytes": 2048,
            }
        ],
    }


@pytest.mark.parametrize(
    ("code", "message"),
    [
        (
            grpc.StatusCode.UNAVAILABLE,
            "nothing answered at that address and port; check that the worker is running "
            "and listening beyond loopback",
        ),
        (grpc.StatusCode.DEADLINE_EXCEEDED, "the worker did not answer in time"),
        (grpc.StatusCode.UNIMPLEMENTED, "the worker speaks a different protocol version"),
        (
            grpc.StatusCode.NOT_FOUND,
            "the model is not in the worker's model directory; check that it has been added",
        ),
    ],
)
def test_stats_explains_common_worker_errors(monkeypatch, capsys, code, message):
    class FakeRpcError(grpc.RpcError):
        def code(self):
            return code

        def details(self):
            return "debug detail"

    class FakeClient:
        def __init__(self, target):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc_info):
            pass

        def get_stats(self):
            raise FakeRpcError()

    monkeypatch.setattr("shardline.client.WorkerClient", FakeClient)
    assert cli.main(["stats", "worker.example:50051"]) == 1

    error = capsys.readouterr().err
    assert "worker at worker.example:50051" in error
    assert message in error
    assert f"{code.name}; gRPC detail: debug detail" in error


def test_generate_explains_worker_errors(monkeypatch, capsys):
    class FakeRpcError(grpc.RpcError):
        def code(self):
            return grpc.StatusCode.UNAVAILABLE

        def details(self):
            return "connection refused"

    class FakePipeline:
        failed_target = None

        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc_info):
            pass

        def load(self):
            raise FakeRpcError()

    monkeypatch.setattr("shardline.pipeline.Pipeline", FakePipeline)
    assert (
        cli.main(
            [
                "generate",
                "--model",
                "digest",
                "--stage",
                "worker.example:50051",
                "--tokens",
                "1",
            ]
        )
        == 1
    )

    error = capsys.readouterr().err
    assert "worker at worker.example:50051" in error
    assert "nothing answered at that address and port" in error
    assert "gRPC detail: connection refused" in error
