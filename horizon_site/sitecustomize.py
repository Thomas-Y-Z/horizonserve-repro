"""Loaded by every Python process of a HorizonServe server (PYTHONPATH).

1. Downstream-stage counting hooks (Module A): wraps the per-request entry of the
   downstream stage engines (Talker / Code2Wav LLM engines, BAGEL DiT diffusion
   engine) so /dev/shm sees +1 on entry and -1 on exit/exception.  Installed as a
   post-import patch, so the vLLM-Omni package itself is untouched.
2. MPS single-UUID device mask fix for vLLM's physical-device mapping.
"""
import importlib.abc
import os
import sys

_SHM = os.environ.get("HORIZON_SHM")
_FINAL = set(filter(None, os.environ.get("HORIZON_FINAL_STAGES", "code2wav,dit").split(",")))
_DOWN = set(filter(None, os.environ.get("HORIZON_DOWNSTREAM_STAGES", "talker,code2wav,dit").split(",")))
_board = None


def _get_board():
    global _board
    if _board is None and _SHM:
        sys.path.insert(0, os.environ.get("HORIZON_CODE", ""))
        from horizon.horizon_shm import ShmBoard
        _board = ShmBoard(_SHM)
    return _board


def _patch_llm(module):
    cls = module.AsyncOmniLLM
    original = cls.generate

    async def generate(self, prompt, sampling_params, request_id, *args, **kwargs):
        stage = getattr(getattr(self, "model_config", None), "model_stage", None)
        board = _get_board() if stage in _DOWN else None
        if board is None:
            async for out in original(self, prompt, sampling_params, request_id, *args, **kwargs):
                yield out
            return
        board.downstream_enter(request_id)
        ok = False
        try:
            async for out in original(self, prompt, sampling_params, request_id, *args, **kwargs):
                yield out
            ok = True
        finally:
            board.downstream_exit(request_id, final=stage in _FINAL, error=not ok)

    cls.generate = generate


def _patch_diffusion(module):
    cls = module.AsyncOmniDiffusion
    original = cls.generate

    async def generate(self, prompt, sampling_params, request_id=None, *args, **kwargs):
        board = _get_board() if "dit" in _DOWN else None
        if board is None or request_id is None:
            return await original(self, prompt, sampling_params, request_id, *args, **kwargs)
        board.downstream_enter(request_id)
        ok = False
        try:
            result = await original(self, prompt, sampling_params, request_id, *args, **kwargs)
            ok = True
            return result
        finally:
            board.downstream_exit(request_id, final="dit" in _FINAL, error=not ok)

    cls.generate = generate


def _patch_orchestrator(module):
    cls = module.AsyncOmni
    original = cls.abort

    async def abort(self, request_id):
        board = _get_board()
        if board is not None:
            ids = [request_id] if isinstance(request_id, str) else list(request_id)
            for rid in ids:
                try:
                    board.abort_request(rid)
                except Exception:  # noqa: BLE001
                    pass
        return await original(self, request_id)

    cls.abort = abort


_HOOKS = {
    "vllm_omni.entrypoints.async_omni": _patch_orchestrator,
    "vllm_omni.entrypoints.async_omni_llm": _patch_llm,
    "vllm_omni.entrypoints.async_omni_diffusion": _patch_diffusion,
}


class _PostImport(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        hook = _HOOKS.get(name)
        if hook is None:
            return None
        for finder in sys.meta_path:
            if finder is self or not hasattr(finder, "find_spec"):
                continue
            spec = finder.find_spec(name, path, target)
            if spec is not None:
                break
        else:
            return None
        loader = spec.loader
        original_exec = loader.exec_module

        def exec_module(module):
            original_exec(module)
            try:
                hook(module)
            except Exception as exc:  # noqa: BLE001
                sys.stderr.write(f"[horizon] patch {name} failed: {exc!r}\n")

        loader.exec_module = exec_module
        return spec


if _SHM:
    sys.meta_path.insert(0, _PostImport())


# ---------------------------------------------------------------- MPS fix
if os.environ.get("HORIZON_MPS_PYTHON_UUID", "").startswith("GPU-") and \
        os.environ.get("HORIZON_MPS_PYTHON_UUID") == os.environ.get("CUDA_VISIBLE_DEVICES"):

    def _patch_platform(module):
        Platform = module.Platform
        original_mapping = Platform.device_id_to_physical_device_id.__func__
        expected_uuid = os.environ["HORIZON_MPS_PYTHON_UUID"]
        expected_index = int(os.environ["HORIZON_GPU_INDEX"])

        @classmethod
        def physical_index(cls, logical_index):
            if os.environ.get(cls.device_control_env_var) == expected_uuid:
                if logical_index != 0:
                    raise IndexError(f"Logical GPU {logical_index} is outside the single-device MPS mask")
                return expected_index
            return original_mapping(cls, logical_index)

        Platform.device_id_to_physical_device_id = physical_index

    _HOOKS["vllm.platforms.interface"] = _patch_platform
    if not _SHM:
        sys.meta_path.insert(0, _PostImport())
