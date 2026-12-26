"""What a process of ours holds and has computed, read from the system itself.

Linux gives it in /proc, which each watch reads on its own. macOS gives it through its own library, libproc, read here.
ps cannot stand in for that. It is set-user-ID, so a sandbox refuses to start it, and a watch that read through it saw
nothing and never stopped the process. What ps reads, the pages resident now, also leaves out what the system has
compressed, which on macOS is much of a process that grows. So ps is read only where libproc cannot be."""

from collections import namedtuple
import ctypes
import subprocess
import sys

# What a process holds, in bytes; the seconds it has computed; whether a thread of it is computing or ready to; and
# whether one waits on the disk, which on a busy computer can last minutes without a second computed.
Seen = namedtuple("Seen", "held seconds running disk")

_RUNNING, _UNINTERRUPTIBLE = 1, 4  # TH_STATE_RUNNING and TH_STATE_UNINTERRUPTIBLE, from <mach/thread_info.h>.
_LISTTHREADS, _THREADINFO = 6, 5  # PROC_PIDLISTTHREADS and PROC_PIDTHREADINFO, from <sys/proc_info.h>.
_THREADS = 4096  # The most threads read for their state.


class _Usage(ctypes.Structure):  # rusage_info_v0, from <sys/resource.h>.
    _fields_ = [("uuid", ctypes.c_uint8 * 16)] + [(name, ctypes.c_uint64) for name in (
        "user_time", "system_time", "pkg_idle_wkups", "interrupt_wkups", "pageins", "wired_size", "resident_size",
        "phys_footprint", "proc_start_abstime", "proc_exit_abstime")]


class _Thread(ctypes.Structure):  # proc_threadinfo, from <sys/proc_info.h>.
    _fields_ = [("user_time", ctypes.c_uint64), ("system_time", ctypes.c_uint64)] + [(name, ctypes.c_int32) for name in (
        "cpu_usage", "policy", "run_state", "flags", "sleep_time", "curpri", "priority", "maxpriority")] + [
        ("name", ctypes.c_char * 64)]


class _Timebase(ctypes.Structure):  # mach_timebase_info_data_t: the nanoseconds of one tick are numer / denom.
    _fields_ = [("numer", ctypes.c_uint32), ("denom", ctypes.c_uint32)]


_LIBRARY = []


def _library():
    """libproc, and the nanoseconds of one of its ticks, or None where this is not macOS or it cannot be loaded."""
    if not _LIBRARY:
        found = None
        if sys.platform == "darwin":
            try:
                library, timebase = ctypes.CDLL("/usr/lib/libproc.dylib"), _Timebase()
                ctypes.CDLL("/usr/lib/libSystem.dylib").mach_timebase_info(ctypes.byref(timebase))
                found = library, timebase.numer / timebase.denom
            except (OSError, AttributeError):
                pass
        _LIBRARY.append(found)
    return _LIBRARY[0]


def darwin(pid):
    """What macOS counts against a process of ours, as Seen, or None where it cannot be read, as for one already gone. What
    it holds is its footprint, or what it holds resident where that is more. Each thread is read for its state, as ps
    gives that of the readiest one."""
    if (found := _library()) is None:
        return None
    library, tick = found
    usage = _Usage()
    if library.proc_pid_rusage(pid, 0, ctypes.byref(usage)) != 0:
        return None
    threads = (ctypes.c_uint64 * _THREADS)()
    count = max(library.proc_pidinfo(pid, _LISTTHREADS, ctypes.c_uint64(0), threads, ctypes.sizeof(threads)), 0) // 8
    states = set()
    for handle in threads[:count]:
        thread = _Thread()
        if library.proc_pidinfo(pid, _THREADINFO, ctypes.c_uint64(handle), ctypes.byref(thread), ctypes.sizeof(thread)) \
                == ctypes.sizeof(thread):
            states.add(thread.run_state)
    return Seen(max(usage.phys_footprint, usage.resident_size), (usage.user_time + usage.system_time) * tick / 1e9,
                _RUNNING in states, _UNINTERRUPTIBLE in states)


def shown(pid, fields):
    """What ps shows of a process, split into its words, or [] where it shows nothing or cannot be started."""
    try:
        return subprocess.run(["ps", "-o", fields, "-p", str(pid)], capture_output=True, text=True).stdout.split()
    except OSError:
        return []


def held(pid):
    """What a process of ours holds now, in bytes, where /proc cannot say: from libproc, or failing that from ps, or 0."""
    if (seen := darwin(pid)) is not None:
        return seen.held
    rss = shown(pid, "rss=")
    return int(rss[0]) * 1024 if rss and rss[0].isdigit() else 0
