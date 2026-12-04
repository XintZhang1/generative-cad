"""Keep one outbound API call in flight while allowing a CAD branch to be cancelled."""

from concurrent.futures import CancelledError, Future, TimeoutError
from threading import Condition, Thread


class ProviderWorker:
    def __init__(self, provider, *, store, session):
        self.provider = provider
        self.store, self.session = store, session
        self.condition = Condition()
        self.job = None
        self.closed = False
        self.thread = Thread(target=self._run, name="deepseek-transport", daemon=True)
        self.thread.start()

    def _run(self):
        while True:
            with self.condition:
                self.condition.wait_for(lambda: self.closed or self.job is not None)
                if self.closed:
                    return
                epoch, purpose, call, args, future = self.job
                self.job = None
            if epoch.is_set():
                future.cancel()
                continue
            try:
                call_id = self.store.start_call(self.session, purpose)
                try:
                    value = call(*args)
                except Exception as exc:
                    self.store.finish_call(
                        call_id, getattr(exc, "receipt", None) or {}, epoch.is_set(),
                        type(exc).__name__,
                    )
                    result = (call_id, None, exc)
                else:
                    self.store.finish_call(call_id, value.receipt, epoch.is_set(), None)
                    result = (call_id, value, None)
            except Exception as exc:
                future.set_exception(exc)
            else:
                future.set_result(result)

    def call(self, epoch, purpose, method, *args):
        future = Future()
        with self.condition:
            if self.closed or epoch.is_set():
                raise CancelledError()
            if self.job is not None:
                self.job[-1].cancel()
            self.job = epoch, purpose, method, args, future
            self.condition.notify()
        while not epoch.is_set():
            try:
                call_id, result, error = future.result(timeout=0.05)
            except TimeoutError:
                if not future.done():
                    continue
                call_id, result, error = future.result()
            if epoch.is_set():
                break
            # This caller now owns the reply. The independent CAD ticket still controls adoption.
            self.store.consume_call(call_id)
            if error is not None:
                raise error
            return result
        raise CancelledError()

    def close(self):
        with self.condition:
            self.closed = True
            if self.job:
                self.job[-1].cancel()
                self.job = None
            self.condition.notify()


class EpochProvider:
    def __init__(self, worker, epoch):
        self.worker, self.epoch = worker, epoch

    def encode_feedback(self, messages):
        return self.worker.call(
            self.epoch, "environment_encoding", self.worker.provider.encode_feedback, messages
        )

    def generate_turn(self, task, messages):
        return self.worker.call(
            self.epoch, "decision", self.worker.provider.generate_turn, task, messages
        )
