"""Opt-in Linux regression for GoAT dependencies and private bind mounts."""

import os
import tempfile
from pathlib import Path

import docker
import pytest

from brats.constants import GOAT_SEGMENTATION_ALGORITHMS
from brats.core.docker import _get_container_user
from brats.utils.algorithm_config import load_algorithms


@pytest.mark.integration
@pytest.mark.skipif(os.name != "posix", reason="Requires native Linux permissions")
def test_goat_private_mounts_with_different_uid():
    algorithm = load_algorithms(GOAT_SEGMENTATION_ALGORITHMS)["BraTS25_1D"]
    if os.getuid() == 0:
        pytest.skip("Run as a non-root host user to exercise differing UIDs")
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory)
        path.chmod(0o700)
        (path / "input.txt").write_text("private input")
        client = docker.from_env()
        try:
            client.containers.run(
                algorithm.run_args.docker_image,
                entrypoint="python3",
                command=[
                    "-c",
                    (
                        "import monai; from pathlib import Path; "
                        "p = Path('/case'); "
                        "assert (p / 'input.txt').read_text() == 'private input'; "
                        "(p / 'output.txt').write_text('ok')"
                    ),
                ],
                user=_get_container_user(algorithm),
                environment=algorithm.run_args.docker_environment,
                volumes={str(path): {"bind": "/case", "mode": "rw"}},
                network_mode="none",
                remove=True,
            )
            assert (path / "output.txt").read_text() == "ok"
            assert path.stat().st_mode & 0o777 == 0o700
        finally:
            client.close()
    assert not path.exists()
