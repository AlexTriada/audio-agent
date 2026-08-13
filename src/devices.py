"""
Выбор устройства OpenVINO с честной диагностикой.

Проектное решение: тихий откат с NPU на CPU запрещён по умолчанию.
Причина практическая, а не идеологическая. Разница в скорости между NPU и
CPU для Whisper — кратная, и если агент молча уходит на CPU при устаревшем
драйвере, пользователь видит лишь «почему-то медленно» и не понимает, что
NPU вообще не использовался. Поэтому по умолчанию агент падает с понятным
объяснением, а откат включается явным флагом --allow-fallback, и фактически
выбранное устройство всегда записывается в отчёт.
"""

from __future__ import annotations

from dataclasses import dataclass


class DeviceError(RuntimeError):
    pass


@dataclass
class DeviceChoice:
    selected: str
    available: list[str]
    fallback_reason: str | None = None

    @property
    def used_npu(self) -> bool:
        return self.selected.upper().startswith("NPU")


def available_devices() -> list[str]:
    try:
        from openvino import Core
    except ImportError as e:
        raise DeviceError(
            "openvino не установлен. Выполните: pip install -r requirements.txt"
        ) from e
    return list(Core().available_devices)


def _npu_hint(devices: list[str]) -> str:
    return (
        f"NPU не виден OpenVINO. Доступные устройства: {devices or '—'}.\n"
        "Что проверить по порядку:\n"
        "  1. Диспетчер устройств → Neural processors → Intel(R) AI Boost присутствует;\n"
        "  2. установлен свежий Intel NPU Driver (32.0.100.4841 или новее);\n"
        "  3. версия openvino в venv совпадает по мажору с драйвером;\n"
        "  4. процессор действительно Core Ultra (у обычных Core NPU нет).\n"
        "Запустить на CPU/GPU можно явным флагом --allow-fallback, но это "
        "будет в разы медленнее и не является целью этого агента."
    )


def choose_device(
    preferred: str = "NPU",
    allow_fallback: bool = False,
    fallback_order: list[str] | None = None,
) -> DeviceChoice:
    """
    Возвращает устройство для компиляции модели.

    preferred      — желаемое устройство ("NPU", "GPU", "CPU");
    allow_fallback — разрешить переход на другое устройство, если желаемого нет;
    fallback_order — порядок отката (по умолчанию GPU, затем CPU).
    """
    devices = available_devices()
    preferred = preferred.upper()

    if any(d.upper().startswith(preferred) for d in devices):
        return DeviceChoice(selected=preferred, available=devices)

    if not allow_fallback:
        if preferred == "NPU":
            raise DeviceError(_npu_hint(devices))
        raise DeviceError(
            f"Устройство {preferred} недоступно. Доступные: {devices or '—'}. "
            "Разрешить другое устройство: --allow-fallback."
        )

    for candidate in (fallback_order or ["GPU", "CPU"]):
        if any(d.upper().startswith(candidate.upper()) for d in devices):
            return DeviceChoice(
                selected=candidate.upper(),
                available=devices,
                fallback_reason=f"{preferred} недоступен; выбран {candidate.upper()} (--allow-fallback)",
            )

    raise DeviceError(f"Ни одно устройство не доступно. OpenVINO видит: {devices or '—'}")
