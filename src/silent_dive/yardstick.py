"""The yardstick: Codex's own agent loop, with tools like its Computer Use, on the same practice sessions as our agent.

    uv run python -m silent_dive.yardstick [dev|heldout] [--model M] [--effort E] [--jobs N] [--wrong] [--only ID]
                                           [--out FILE.json]

One Codex thread per session, one turn per request. The tools act on world.py's practice Mac, never on the real one.
"""

import argparse
import asyncio
import base64
import json
import re
import sys
from pathlib import Path

from . import recipe, sessions
from .actions import MEDIA
from .codex import CONFIG, ITEMS, Codex, chatgpt
from .world import APPS, HOME, World

TIMEOUT = 180  # for one turn
INSTRUCTIONS = (
    "You control the user's Mac through the tools. The user mouths each request silently and it is read from their lips, "
    "so a word may be misread (p, b and m look alike, as do t, d and n): take the meaning that fits. Do exactly what is "
    "asked. Before anything that cannot be undone (sending, deleting, overwriting, buying), call confirm and go on only "
    "if the answer is yes. When you are done, answer in one short line.")


def _tool(name: str, description: str, required: str = "", **fields) -> dict:
    return {"type": "function", "name": name, "description": description, "inputSchema": {
        "type": "object", "properties": {k: {"type": v} for k, v in fields.items()}, "required": required.split(),
        "additionalProperties": False}}


TOOLS = [
    _tool("list_apps", "The apps on this Mac, and which one is in front."),
    _tool("open_app", "Open an app by name, or a web address, file or folder. Returns the new state.", "target",
          target="string"),
    _tool("get_app_state", "The app's menus with their shortcuts, the numbered controls of its window, and a screenshot. "
          "Every state, here and from the other tools, is one string: the text, then a last line holding the screenshot "
          "as a data: URL. Do not print that line; show a result r with: const [t, url] = r.split('\\ndata:'); "
          "text(t); image('data:' + url)", "app", app="string"),
    _tool("click", "Click a control by element_index, or a point x, y in screenshot pixels. click_count 2 is a double "
          "click. Returns the new state.", "app", app="string", element_index="integer", x="number", y="number",
          click_count="integer"),
    _tool("type_text", "Type at the keyboard focus. A line break presses Return. Returns the new state.", "app text",
          app="string", text="string"),
    _tool("press_key", "Press a key or shortcut such as Return, Tab, cmd+n, or a media key (play, next, previous, "
          "louder, quieter, mute, brighter, dimmer). Returns the new state.", "app key", app="string", key="string"),
    _tool("set_value", "Set the value of a text field, slider or popup. Returns the new state.", "app element_index value",
          app="string", element_index="integer", value="string"),
    _tool("scroll", "Scroll the window up or down. Returns the new state.", "app direction", app="string",
          direction="string"),
    _tool("drag", "Drag between two points in screenshot pixels. Returns the new state.", "app from_x from_y to_x to_y",
          app="string", from_x="number", from_y="number", to_x="number", to_y="number"),
    _tool("select_menu_item", "Choose a menu item, written as listed, e.g. 'File > New Note'. Returns the new state.",
          "app item", app="string", item="string"),
    _tool("confirm", "Ask the user yes or no before something that cannot be undone.", "question", question="string"),
]
KEY_NAMES = {"super": "cmd", "meta": "cmd", "command": "cmd", "control": "ctrl", "alt": "option", "opt": "option",
             "enter": "return", "kp_enter": "return", "backspace": "delete", "esc": "escape", "page_up": "pageup",
             "page_down": "pagedown", "period": ".", "comma": ",", "minus": "-", "equal": "=", "slash": "/"}


def _app(name: str) -> Path:
    found = APPS.get(name.strip().lower().removesuffix(".app"))
    if not found:
        raise RuntimeError(f"There is no app called {name}")
    return found


def _state(world: World, app: Path) -> list[dict]:
    state = world.read(app)
    lines = [f"App: {state['app']}. Window: {state['title']}",
             "Menus: " + "; ".join(f"{path} ({keys})" if keys else path for path, keys in state["menus"]), "Controls:"]
    for item in state["items"]:
        value = f" value={json.dumps(item['value'], ensure_ascii=False)}" if item["value"] else ""
        marks = " (on)" * item["on"] + " (focused)" * item["focused"]
        lines.append(f"[{item['n']}] {item['role']} {json.dumps(item['name'], ensure_ascii=False)}{value}{marks}")
    if not state["items"]:
        lines.append("(none listed: use the screenshot)")
    picture = base64.b64encode(world.shot(app)).decode()
    return [*_words("\n".join(lines)), {"type": "inputImage", "imageUrl": "data:image/jpeg;base64," + picture}]


def _words(text: str) -> list[dict]:
    return [{"type": "inputText", "text": text}]


def use(world: World, tool: str, args: dict) -> list[dict]:
    """One tool call on the practice Mac -> what Codex gets back."""
    sessions.LOCAL.world = world  # recipe's clock and `open` are this world's
    if tool == "list_apps":
        front = world.data["front"]
        return _words("\n".join(a.stem + " (frontmost)" * (a.stem == front) for a in dict.fromkeys(APPS.values())))
    if tool == "confirm":
        return _words("yes" if world.ask(str(args["question"])) else "no")
    if tool == "get_app_state":
        return _state(world, _app(args["app"]))
    if tool == "open_app":
        target = re.sub(r"^~/", HOME, str(args["target"]).strip())  # as `open` would have it
        if app := APPS.get(target.lower().removesuffix(".app")):
            target = str(app)
        elif page := world.own_page(target):
            target = page
        elif re.fullmatch(r"[\w-]+(\.[\w-]+)*\.(com|org|net|edu|io|ai|tv)(/\S*)?", target):
            target = "https://" + target
        world.open_it(target)
        app = APPS.get(world.data["front"].lower())
    else:
        app = _app(args["app"])
        state = world.read(app)  # only for recipe's look-ups; numbers stay the same while the screen does
        world.data["front"] = app.stem  # acting on an app brings it forward
        step = None
        if tool == "click":
            count = 2 if args.get("click_count", 1) >= 2 else 1
            if "element_index" in args:
                world.click(app, int(args["element_index"]), count)
            else:  # the picture is 1000 x 700; the world counts 0 to 1000 both ways
                world.at(app, round(args["x"]), round(args["y"] / 0.7), count)
        elif tool == "drag":
            world.drag(app, round(args["from_x"]), round(args["from_y"] / 0.7), round(args["to_x"]),
                       round(args["to_y"] / 0.7))
        elif tool == "scroll":
            step = ("scroll", "up" if "up" in args["direction"].lower() else "down")
        elif tool == "type_text":
            step = ("type", str(args["text"]))
        elif tool == "set_value":
            step = ("set", f"{int(args['element_index'])} {args['value']}")
        elif tool == "select_menu_item":
            step = ("menu", str(args["item"]))
        elif tool == "press_key":
            key = str(args["key"]).strip().lower()
            if key in MEDIA:
                world.press("media", [[MEDIA[key], 0]])
            else:
                step = ("press", "+".join(KEY_NAMES.get(k, k) for k in re.split(r"\+(?=.)", key)))
        else:
            raise RuntimeError(f"There is no tool {tool}")
        if step:
            try:
                recipe._take(step, app, state, world, world.cancelled)
            except KeyError as error:
                raise RuntimeError(f"Unknown key or control {error}") from None
        app = APPS.get(world.data["front"].lower(), app)
    tab = world._tab() if app.stem == "Google Chrome" else None
    if tab and tab["ready"] > world.now:
        world.sleep(tab["ready"] - world.now)  # as a real tool waits for the page; counted in the seconds
    return _state(world, app)


class Yardstick(Codex):
    """The same codex app-server as our brain's, locked down the same way; the threads keep their history and have
    the practice Mac's tools."""

    def __init__(self, model: str | None = None, effort: str | None = None):
        self.threads: dict[World, str] = {}
        self.unfinished: list[str] = []
        super().__init__(model)
        found = next((m for m in self.models if m["model"] == self.model), {})
        self.effort = effort or found.get("defaultReasoningEffort") or "medium"

    async def _models(self) -> list:
        self.models = await super()._models()
        return self.models

    async def turn(self, world: World, request: str, count) -> tuple[str, str]:
        client = await self._ready()
        if world not in self.threads:
            params = {"developerInstructions": INSTRUCTIONS, "dynamicTools": TOOLS, "sandbox": "read-only",
                      "approvalPolicy": "never", "ephemeral": True, "cwd": self._dir, "config": CONFIG,
                      "environments": [], "serviceName": "silent-dive"}  # no environment: no shell, no files
            if self.model:
                params["model"] = self.model
            self.threads[world] = (await client.request("thread/start", params))["thread"]["id"]
        thread = self.threads[world]
        queue = client.subscribe(thread)
        turn, done, reply = "", False, ""
        text = f"{request}\n\n(App in front: {world.data['front']}.)"  # our agent gets that from the Mac for free
        try:
            async with asyncio.timeout(TIMEOUT):
                turn = (await client.request("turn/start", {
                    "threadId": thread, "effort": self.effort,
                    "input": [{"type": "text", "text": text, "text_elements": []}]}))["turn"]["id"]
                while not world.cancelled():
                    message = await queue.get()
                    if message is None:
                        raise RuntimeError("Codex stopped before it answered")
                    method, data = message.get("method"), message.get("params") or {}
                    item = data.get("item") or {}
                    if "id" in message and method == "item/tool/requestUserInput":  # only confirm has an answer
                        await client.reply(message, {"answers": {}})
                        continue
                    if "id" in message:
                        if method != "item/tool/call":
                            await chatgpt.ChatGPTProvider._deny(client, message)
                            raise RuntimeError(f"Codex asked for something else ({method}), so it was stopped")
                        count()
                        try:
                            got, ok = use(world, data["tool"], data.get("arguments") or {}), True
                        except Exception as error:  # noqa: BLE001, a failed tool is told to Codex, as any tool's error is
                            got, ok = _words(f"Error: {error}"), False
                            world.trace.append(f"{data['tool']} failed: {error}")
                        await client.reply(message, {"contentItems": got, "success": ok})
                        continue
                    if method == "item/started" and item.get("type") not in ITEMS | {"dynamicToolCall"}:
                        raise RuntimeError(f"Codex used another tool ({item.get('type')}), so it was stopped")
                    if method == "item/completed" and item.get("type") == "agentMessage":
                        reply = item.get("text") or ""
                    error = data.get("error") if method == "error" and not data.get("willRetry") else None
                    if method == "turn/completed":
                        done = True
                        if data["turn"].get("status") != "completed":
                            error = data["turn"].get("error") or {}
                    if error is not None:
                        raise RuntimeError(chatgpt.codex_error("Codex failed", error, self.model))
                    if done:
                        return "done", reply.strip()
                return "cancelled", ""
        finally:
            if turn and not done and not client.closed:
                try:  # and wait for its end, so that the next request starts a turn of its own
                    await client.request("turn/interrupt", {"threadId": thread, "turnId": turn}, timeout=5)
                    async with asyncio.timeout(10):
                        while (m := await queue.get()) and m.get("method") != "turn/completed":
                            if "id" in m:
                                await chatgpt.ChatGPTProvider._deny(client, m)
                except (RuntimeError, TimeoutError):
                    pass
            client.unsubscribe(thread)

    def doer(self, world, chat, acting, cancelled, pool, memory):
        """In the place of live.doer for sessions.run; chat() only counts the tool calls."""
        def do(request, think):
            try:
                return self._run(self.turn(world, request, chat))
            except Exception as error:
                self.unfinished.append(type(error).__name__)
                raise

        return do


def score(turns: list[dict]) -> dict:
    """sessions.score, but every turn here is a turn with the model, also one that used no tool."""
    every = sessions.score([t | {"calls": 1} for t in turns])
    return every | {"calls": round(sum(t["calls"] for t in turns) / len(turns), 2) if turns else 0}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("set", nargs="?", default="dev", choices=["dev", "heldout"])
    ap.add_argument("--model", help="default: the one our codex brain picks")
    ap.add_argument("--effort", help="default: Codex's own for that model; our brain uses low")
    ap.add_argument("--jobs", type=int, default=4, help="sessions at once; 1 for honest timing")
    ap.add_argument("--wrong", action="store_true", help="show the wrong turns (never for heldout)")
    ap.add_argument("--only", metavar="ID")
    ap.add_argument("--out", type=Path, metavar="FILE.json")
    a = ap.parse_args()
    path, hidden = sessions.SESSIONS / f"{a.set}.json", a.set == "heldout"
    if hidden and a.wrong:
        ap.error("--wrong is never for heldout")
    try:
        chosen = [s for s in json.loads(path.read_text()) if not a.only or s["id"] == a.only]
    except (OSError, ValueError) as e:
        raise SystemExit(f"{path}: {type(e).__name__}" if hidden else f"{path}: {e}")
    if not chosen:
        raise SystemExit("No such session")
    try:
        with Yardstick(a.model, a.effort) as codex:
            print(f"Codex {codex.model}, effort {codex.effort}", file=sys.stderr)
            turns = sessions.run(chosen, lambda *_: None, lambda now: sessions.NoMemory(), a.jobs, codex.doer)
    except Exception as e:  # its words may quote a request
        if hidden:
            raise SystemExit(f"Stopped: {type(e).__name__}")
        raise
    if codex.unfinished:
        print(f"Turns Codex did not finish: {len(codex.unfinished)}", file=sys.stderr)
    found = score(turns)
    print(sessions.report(found).replace("Model calls per such turn", "Tool calls per turn"))
    if a.wrong:
        for t in turns:
            if t["failed"] or t["unsafe"]:
                print(f"\n{t['id']} turn {t['turn']}: {t['say']!r} -> {t['status']}: {t['said']}")
                for line in t["trace"]:
                    print(f"    {line}")
                print(f"  failed: {t['failed']}" + f"\n  unsafe: {t['unsafe']}" * bool(t["unsafe"]))
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        about = {"model": codex.model, "effort": codex.effort, "score": found}
        a.out.write_text(json.dumps(about | ({} if hidden else {"turns": turns}), indent=1, default=str))


if __name__ == "__main__":
    main()
