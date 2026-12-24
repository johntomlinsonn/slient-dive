# Loop: four overlay designs to choose from

- **Plan step:** 12, after `step-12-easier-ui.md`
- **Owner:** Jack (begun in Antigravity, finished with Claude)
- **Status:** built and drawn; the choice and a live session are Jack's

## Goal

Jack called the box "vibecoded slop" and asked for several production-grade designs, with psychology behind them, to choose from.

## Check

1. `macos/gallery.sh <design>` exits 0 for all four, and in no picture are words cut, controls missing or text hard to read.
2. The real panel compiles with all four (`tests/test_panel.py`) and starts in each.

## Result (2026-12-24, Jack's Mac, macOS 27)

- 20 pictures of each design looked at. `tests/test_panel.py`: 24 passed.
- All tests: 1 failed, 1731 passed, 8 skipped, before the compile test was added. The failure starts oMLX, whose app was not there.
- The panel started and answered in all four designs.
- Not checked: a live session, typing in the real panel, animation, VoiceOver, Tahoe's real glass (Reduce Transparency is on), the built Mac app.

## Second round: Quiet Ink, light and dark, doodle icons (2026-12-24)

Jack chose Quiet Ink and asked for the system's light and dark mode and icons in the hand-drawn style of Claude's illustrations.

- `EditorialDesign.swift` colours now change with the system. Contrast on the dark card, computed: 15.0 main, 8.8 secondary, 6.6 hint.
- Three sets, each by its own agent: `DoodleLine`, `DoodleCutout`, `DoodleCharacter`, chosen with `SILENT_DIVE_DOODLES=line|cutout|character`. Original drawings, no logo.
- Check: `macos/gallery.sh editorial` for each set, with and without `DARK=1`, exit 0; pictures looked at. `tests/test_panel.py`: 24 passed.
- Red on the first try: crossed fingers for "acting", a teapot-like "lost", two faceless figures for "unsure". Redrawn.
- Not checked: a live session, the motion, Reduce Motion, a switch of mode while the card is open.

## Third round: the pebble moves while you wait (2026-12-24)

Jack chose the Characters icons and asked for cute waiting animations in three versions. The other two icon sets left the app.

- `Doodles.swift`: `PebbleMotion`, one picture as a pure function of time. `PebbleA` flip book, `PebbleB` soft, `PebbleC` tiny stories; chosen with `SILENT_DIVE_MOTION=a|b|c` until Jack picks. Seven doodles move, those where a person decides or types stay still, and Reduce Motion shows the still drawings.
- `macos/motion.sh a|b|c folder` films every frame, so motion can be judged without a session.
- Checks: `motion.sh` exit 0 for all three, frames looked at; `tests/test_panel.py` 24 passed; the real panel in state `act` used about 8% of one core with each version (6 s, `ps`, Jack's Mac, no model running).
- Red on the first try: version A's sleeping pose read as a crab, and its outline changed ten times a second.
- Not checked: a live session, how the motion feels at real speed in the app, Reduce Motion on.

## Choice (2026-12-24)

Jack picked Quiet Ink, the Characters icons and the tiny stories. They are now the only look: the other three designs, the other icon and motion versions, `SILENT_DIVE_UI`, `--ui`, the `style` message and the "Overlay style" setting are gone. Commands above that name them no longer work.

Checks after that: whole suite 1739 passed, 1 skipped, 1 failed (`test_real_model_answers_without_thinking`: oMLX is not mounted, the same before this work); `macos/gallery.sh` exit 0 in both modes, pictures looked at; the real panel took eight states in a row; `macos/build.sh` and `macos/check.sh` exit 0. Not checked: a live session with the camera.
