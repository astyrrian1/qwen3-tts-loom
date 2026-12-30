"""Shared guard rule: a user process's own segfault line is not a GPU incident.

Copy this block unchanged into a lane's guard and skip a record when cpu_segfault() is true.
Every other record is judged as before: GPU, DRM and KFD records, memory kills, BUG, lockup,
general protection. A crash in a GPU user library still counts. The guard must still fail when
its own worker or a helper exits abnormally.
"""
import re

SEGFAULT = re.compile(r"[^\n]{1,15}\[\d+\]: segfault at [0-9a-f]+ ip [0-9a-f]+ sp [0-9a-f]+ error [0-9a-f]+"
                      r"(?: in ([^\s\[]+)\[[0-9a-f,+]+\])? likely on CPU \d+ \(core \d+, socket \d+\)")
GPU_NAME = re.compile(r"hsa|amdgpu|drm|kfd|hip|rocr|rocm|gpu", re.I)


def cpu_segfault(message, priority, subsystem=""):
    """True only for the kernel's exact one-line report of a crash outside GPU libraries."""
    if not isinstance(message, str) or priority != "6" or subsystem:
        return False
    return bool(SEGFAULT.fullmatch(message)) and not GPU_NAME.search(message)
