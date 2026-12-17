import os
import shutil
import tempfile

import pytest
from sisyphus import tk

from i6_core.tools.compile import CMakeJob


@pytest.mark.skipif(shutil.which("cmake") is None, reason="cmake not installed")
def test_cmake_job():
    with tempfile.TemporaryDirectory() as tmpdir:
        src = os.path.join(tmpdir, "src")
        os.makedirs(src)
        with open(os.path.join(src, "CMakeLists.txt"), "w") as f:
            f.write(
                "cmake_minimum_required(VERSION 3.10)\n"
                "project(hello C)\n"
                "add_executable(hello hello.c)\n"
                "install(TARGETS hello)\n"
            )
        with open(os.path.join(src, "hello.c"), "w") as f:
            f.write("int main(void) { return 0; }\n")

        job = CMakeJob(tk.Path(src), configure_opts=["-DCMAKE_BUILD_TYPE=Release"], num_processes=2)
        job.out_install_dir = tk.Path(os.path.join(tmpdir, "install"))
        job.run()

        assert os.access(os.path.join(tmpdir, "install", "bin", "hello"), os.X_OK)
