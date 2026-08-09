"""Tests for agent.thread_scoped_output.thread_scoped_silence.

Behaviour contract: a thread inside ``thread_scoped_silence()`` has its
stdout/stderr routed to devnull, while every OTHER thread keeps writing to the
real stream — even concurrently, while the first thread is still inside the
context.  This is the property the old process-global
``contextlib.redirect_stdout(devnull)`` violated (issue #55769 / #55925).
"""

import io
import sys
import threading
import time

import agent.thread_scoped_output as thread_output
from agent.thread_scoped_output import thread_scoped_silence


def _run_with_real_stream(fn):
    """Bind a StringIO as the real stdout, run fn, return what reached it."""
    real_out = io.StringIO()
    orig = sys.stdout
    sys.stdout = real_out
    try:
        fn()
    finally:
        sys.stdout = orig
    return real_out.getvalue()






def test_stderr_is_also_routed_per_thread():
    real_err = io.StringIO()
    orig = sys.stderr
    sys.stderr = real_err
    try:
        with thread_scoped_silence():
            sys.stderr.write("err-dropped\n")
        sys.stderr.write("err-kept\n")
    finally:
        sys.stderr = orig
    out = real_err.getvalue()
    assert "err-dropped" not in out
    assert "err-kept" in out






def test_many_concurrent_silenced_and_loud_threads():
    """Stress: interleaved silenced/loud threads keep their respective fates."""
    start = threading.Event()
    results_lock = threading.Lock()

    def silenced(i):
        start.wait(timeout=2.0)
        with thread_scoped_silence():
            print(f"S{i}")
            time.sleep(0.05)

    def loud(i):
        start.wait(timeout=2.0)
        time.sleep(0.02)
        print(f"L{i}")

    def body():
        threads = []
        for i in range(5):
            threads.append(threading.Thread(target=silenced, args=(i,)))
            threads.append(threading.Thread(target=loud, args=(i,)))
        for t in threads:
            t.start()
        start.set()
        for t in threads:
            t.join(timeout=15.0)
        assert not any(t.is_alive() for t in threads), "straggler thread would truncate captured output"

    captured = _run_with_real_stream(body)
    for i in range(5):
        assert f"S{i}" not in captured, f"silenced S{i} leaked"
        assert f"L{i}" in captured, f"loud L{i} swallowed"


def test_repeated_contexts_never_write_to_a_closed_sink():
    """The installed proxy must survive later silenced workers."""
    original = sys.stdout
    try:
        for _ in range(3):
            with thread_scoped_silence():
                sys.stdout.write("hidden\n")
            sys.stdout.fileno()
    finally:
        sys.stdout = original


def test_proxy_reinstall_reuses_one_process_sink():
    """Temporary global redirects must not leak one devnull FD per reinstall."""
    original_stdout = sys.stdout
    original_stderr = sys.stderr
    original_installed = dict(thread_output._installed)
    original_sink = thread_output._shared_sink
    created_sinks = []
    try:
        thread_output._installed.clear()
        thread_output._shared_sink = None
        sys.stdout = io.StringIO()
        sys.stderr = io.StringIO()

        with thread_scoped_silence():
            first_out = thread_output._installed["stdout"]
            first_err = thread_output._installed["stderr"]
            created_sinks.extend((first_out._sink, first_err._sink))

        # Simulate a process-global redirect temporarily displacing both
        # proxies while a different background worker enters silence.
        sys.stdout = io.StringIO()
        sys.stderr = io.StringIO()
        with thread_scoped_silence():
            second_out = thread_output._installed["stdout"]
            second_err = thread_output._installed["stderr"]
            created_sinks.extend((second_out._sink, second_err._sink))

        assert first_out is not second_out
        assert first_err is not second_err
        assert first_out._sink is first_err._sink
        assert second_out._sink is first_out._sink
        assert second_err._sink is first_out._sink
    finally:
        sys.stdout = original_stdout
        sys.stderr = original_stderr
        thread_output._installed.clear()
        thread_output._installed.update(original_installed)
        test_sink = thread_output._shared_sink
        thread_output._shared_sink = original_sink
        for sink in {id(s): s for s in [*created_sinks, test_sink] if s is not None}.values():
            if sink is original_sink:
                continue
            try:
                sink.close()
            except Exception:
                pass
