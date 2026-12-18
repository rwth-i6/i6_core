import contextlib
import json
import os
import random
import sys
import tempfile
import textwrap

from sisyphus import tk

from i6_core.returnn import forward
from i6_core.returnn.config import ReturnnConfig

_STOP_EXIT_CODE = 7
_MODELS = ["m1", "m2"]
_DATASETS = ["d1", "d2", "d3"]

# Stub in place of RETURNN, with just what the workers use. A forward writes out.json.
_RETURNN_STUB = {
    "returnn/__init__.py": "",
    "returnn/util/__init__.py": "",
    "returnn/util/basic.py": """
        import os

        def slurm_time_left_sec():
            return float(os.environ["TEST_TIME_LEFT"]) if "TEST_TIME_LEFT" in os.environ else None
        """,
    "returnn/frontend/__init__.py": """
        import random

        rnd = random.Random()

        def set_random_seed(seed):
            rnd.seed(seed)

        def get_random_state():
            return rnd.getstate()

        def set_random_state(state):
            rnd.setstate(state)
        """,
    "returnn/config.py": """
        class Config:
            def __init__(self):
                self.d = {}

            def load_file(self, fn):
                exec(open(fn).read(), self.d)

            def opt_typed_value(self, k, default=None):
                return self.d.get(k, default)

            typed_value = opt_typed_value
            value = opt_typed_value

            def int(self, k, default):
                return int(self.d.get(k, default))

            def bool(self, k, default):
                return bool(self.d.get(k, default))

            def set(self, k, v):
                self.d[k] = v
        """,
    "returnn/__main__.py": """
        import json
        import os
        import sys
        import returnn.frontend as rf
        from returnn.config import Config

        config = None

        class _Engine:
            def init_network_from_config(self, config_):
                self.model = config_.value("model")
                rf.set_random_seed(config_.int("random_seed", 42))
                rf.rnd.random()  # like the param init

            def forward_with_callback(self, *, dataset, callback, allow_skipping_seqs):
                assert dataset != "fail"
                callback.num_calls += 1
                res = {
                    "callback_num_calls": callback.num_calls,
                    "pid": os.getpid(),
                    "gpu": os.environ["CUDA_VISIBLE_DEVICES"],
                    "model": self.model,
                    "data": dataset,
                    "rnd": [rf.rnd.random(), rf.rnd.random()],
                }
                with open("out.json", "w") as f:
                    json.dump(res, f)

        engine = _Engine()

        def init(config_filename, extra_greeting=None):
            global config
            config = Config()
            config.load_file(config_filename)

        def init_dataset(d):
            return d["name"]

        def finalize():
            pass

        def main():
            init(sys.argv[1])
            engine.init_network_from_config(config)
            engine.forward_with_callback(
                dataset=init_dataset(config.value("forward_data")),
                callback=config.value("forward_callback"),
                allow_skipping_seqs=False,
            )
            finalize()
        """,
    "rnn.py": """
        import os
        import sys

        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from returnn.__main__ import main

        main()
        """,
}


@contextlib.contextmanager
def _job_dir(*, fail=()):
    """
    Job dir with manifest and worker driver, as cwd, for 2 GPUs.

    :return: the work items, as in the manifest
    """
    orig_cwd = os.getcwd()
    orig_env = dict(os.environ)
    with tempfile.TemporaryDirectory() as tmp_dir:
        returnn_root = os.path.join(tmp_dir, "returnn")
        for name, content in _RETURNN_STUB.items():
            os.makedirs(os.path.dirname(os.path.join(returnn_root, name)), exist_ok=True)
            with open(os.path.join(returnn_root, name), "w") as f:
                f.write(textwrap.dedent(content))
        job_dir = os.path.join(tmp_dir, "job")
        items = []
        for model in _MODELS:
            for data in _DATASETS:
                key = f"{model}-{data}"
                config = os.path.join(job_dir, "items", key, "returnn.config")
                os.makedirs(os.path.dirname(config))
                with open(config, "w") as f:
                    f.write(f"task = 'forward'\nmodel = {model!r}\n")
                    f.write("class Callback:\n    num_calls = 0\n\nforward_callback = Callback()\n")
                    f.write(f"forward_data = {{'name': {'fail' if key in fail else data!r}}}\n")
                items.append(
                    {
                        "key": key,
                        "config": config,
                        "outputs": {"out.json": os.path.join(job_dir, "output", key, "out.json")},
                        "signature": model,
                    }
                )
        os.chdir(job_dir)
        os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        try:
            forward._write_manifest(items=items, returnn_root_path=returnn_root, returnn_python_exe_path=sys.executable)
            forward._write_worker_driver()
            yield items
        finally:
            os.chdir(orig_cwd)
            os.environ.clear()
            os.environ.update(orig_env)


def _run_workers(*, persistent):
    return forward._spawn_and_wait_workers(
        num_gpus=2,
        returnn_python_exe_path=sys.executable,
        stop_safety_factor=1.2,
        stop_exit_code=_STOP_EXIT_CODE,
        persistent=persistent,
    )


def _results(items):
    res = []
    for item in items:
        if os.path.exists(item["outputs"]["out.json"]):
            with open(item["outputs"]["out.json"]) as f:
                res.append(json.load(f))
    return res


def _expected_rnd():
    rnd = random.Random(42)
    rnd.random()  # the param init of the stub
    return rnd.random(), rnd.random()


def test_batched_forward_workers():
    with _job_dir() as items:
        assert _run_workers(persistent=False) == [0, 0]
        results = _results(items)
        assert [(res["model"], res["data"]) for res in results] == [(m, d) for m in _MODELS for d in _DATASETS]
        assert len({res["pid"] for res in results}) == len(items)  # one process per item
        assert {res["gpu"] for res in results} == {"0", "1"}
        assert {tuple(res["rnd"]) for res in results} == {_expected_rnd()}


def test_batched_forward_persistent_workers():
    with _job_dir() as items:
        assert _run_workers(persistent=True) == [0, 0]
        results = _results(items)
        assert [(res["model"], res["data"]) for res in results] == [(m, d) for m in _MODELS for d in _DATASETS]
        models_by_pid = {}
        for res in results:
            models_by_pid.setdefault(res["pid"], set()).add(res["model"])
        assert all(len(models) == 1 for models in models_by_pid.values())  # a process never switches the model
        assert len(models_by_pid) < len(items)
        assert {tuple(res["rnd"]) for res in results} == {_expected_rnd()}  # as in its own process
        assert all(res["callback_num_calls"] == 1 for res in results)  # a new callback object for each item


def test_batched_forward_item_fails():
    for persistent in [False, True]:
        with _job_dir(fail=["m1-d2"]) as items:
            codes = _run_workers(persistent=persistent)
            assert any(code not in (0, _STOP_EXIT_CODE) for code in codes)
            n_done = len(_results(items))
            assert n_done < len(items)
            try:
                forward._finish_run(
                    codes=codes, n_done=n_done, n_total=len(items), stop_exit_code=_STOP_EXIT_CODE, label="test"
                )
            except RuntimeError as exc:
                assert "worker failure" in str(exc)
            else:
                assert False, "no error"


def test_batched_forward_stop_for_resubmission():
    with _job_dir() as items:
        os.environ["TEST_TIME_LEFT"] = "0"  # every worker stops after its first item
        codes = _run_workers(persistent=True)
        assert codes == [_STOP_EXIT_CODE, _STOP_EXIT_CODE]
        n_done = len(_results(items))
        assert n_done == 2
        try:
            forward._finish_run(
                codes=codes, n_done=n_done, n_total=len(items), stop_exit_code=_STOP_EXIT_CODE, label="test"
            )
        except KeyboardInterrupt:
            pass
        else:
            assert False, "no stop"
        del os.environ["TEST_TIME_LEFT"]
        first_pids = {res["pid"] for res in _results(items)}
        assert _run_workers(persistent=True) == [0, 0]
        results = _results(items)
        assert len(results) == len(items)
        assert len([res for res in results if res["pid"] in first_pids]) == 2  # the done items are not run again


def test_batched_forward_num_gpus_mismatch():
    with _job_dir():
        os.environ["CUDA_VISIBLE_DEVICES"] = "5"
        try:
            _run_workers(persistent=False)
        except AssertionError as exc:
            assert "does not match num_gpus" in str(exc)
        else:
            assert False, "no error"


def test_batched_forward_job():
    def _config(checkpoint, data):
        return ReturnnConfig({"task": "forward", "load": checkpoint, "forward_data": data})

    opts = dict(returnn_python_exe=tk.Path(sys.executable), returnn_root=tk.Path("/returnn"))
    opts.update(num_gpus=2, cpu_rqmt=4, mem_rqmt=8, time_rqmt=1)
    work_items = {
        f"{checkpoint}-{data}": {"returnn_config": _config(checkpoint, {"name": data}), "output_files": ["out.json"]}
        for checkpoint in _MODELS
        for data in _DATASETS
    }
    job = forward.BatchedReturnnForwardJob(work_items, **opts)
    assert job.rqmt == {"gpu": 2, "cpu": 4, "mem": 8, "time": 1}
    assert job.out_files["m1-d2"]["out.json"].get_path().endswith("/output/m1-d2/out.json")

    signatures = {key: forward._config_signature(item["returnn_config"]) for key, item in work_items.items()}
    assert signatures["m1-d1"] == signatures["m1-d2"] != signatures["m2-d1"]
    assert forward._config_signature(_config("m1", "eval")) is None  # no dataset dict: needs its own process

    other_item = {"other": {"returnn_config": _config("m1", {"name": "d1"}), "output_files": ["out.json"]}}
    try:
        forward.BatchedReturnnForwardJob(other_item, workers_per_gpu=2, **opts)
    except AssertionError as exc:
        assert "needs use_mps" in str(exc)
    else:
        assert False, "no error"
