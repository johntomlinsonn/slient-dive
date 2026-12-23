"""Ask the planner before the request is certain. The lips' first reading is mostly what was meant, and finding that out
takes a model as long as planning does. Nothing is done with an answer until the very same question is really asked."""

from concurrent.futures import Future, ThreadPoolExecutor


class Ahead:
    """Stands in for a brain's chat. start(system, user) asks at once; asking the same later takes that answer."""

    def __init__(self, chat):
        self._chat, self._pool = chat, ThreadPoolExecutor(1, thread_name_prefix="ahead")
        self._asked: tuple[tuple[str, str], Future] | None = None
        self.used = 0

    def start(self, system: str, user: str) -> None:
        if self._asked:
            self._asked[1].cancel()  # only helps if it has not begun
        self._asked = (system, user.casefold()), self._pool.submit(self._chat, system, user)

    def __call__(self, system: str, user: str, *more, **named) -> str:
        if self._asked and self._asked[0][0] != system:  # another kind of question, such as the general plan, asked meanwhile
            return self._chat(system, user, *more, **named)
        asked, self._asked = self._asked, None  # an answer to something else is never used
        # cancel() is True when it still waits behind an older question: then asking now is quicker.
        if asked and not more and not named and asked[0] == (system, user.casefold()) and not asked[1].cancel():
            try:
                reply = asked[1].result()
                self.used += 1
                print("The plan was started early", flush=True)
                return reply
            except Exception:  # asked again below, and then an error counts
                pass
        return self._chat(system, user, *more, **named)
