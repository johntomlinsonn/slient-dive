// A practice app for practice.py: ten tasks, all drawn in one view that tells Accessibility nothing, so an agent has to
// look at the screen. Arguments: task id, path of state.json, which is what the judge reads. It touches nothing else.
import AppKit

let task = CommandLine.arguments[1]
let statePath = URL(fileURLWithPath: CommandLine.arguments[2])
let birds = """
Albatross Avocet Bittern Blackbird Bullfinch Bunting Buzzard Chaffinch Chough Coot Cormorant Corncrake Crane Crossbill
Crow Cuckoo Curlew Dipper Dotterel Dove Dunlin Dunnock Eagle Egret Eider Falcon Fieldfare Finch Firecrest Flamingo
Fulmar Gadwall Gannet Godwit Goldcrest Goosander Goshawk Grebe Greenfinch Grouse Guillemot Harrier Heron Hobby Hoopoe
Ibis Pelican Jackdaw Jay Kestrel Kingfisher Kite Kittiwake Lapwing Lark Linnet Magpie Mallard Martin Merlin
""".split(whereSeparator: \.isWhitespace).map(String.init)

struct Target {
    let name: String
    let rect: NSRect
    var color = NSColor(white: 0.88, alpha: 1)
    var label: String? = nil  // nil: the name
    var symbol: String? = nil  // an icon with no words
}

final class Practice: NSView {
    var hits: [String] = [], text = "", value = 0.0, events = 0
    var checked: Set<String> = [], offset: CGFloat = 0, open = false, typing = false, billing = false, dragging = false

    override var isFlipped: Bool { true }
    override var acceptsFirstResponder: Bool { true }
    override func acceptsFirstMouse(for event: NSEvent?) -> Bool { true }
    override func isAccessibilityElement() -> Bool { false }
    override func accessibilityChildren() -> [Any]? { [] }

    func button(_ name: String, _ x: CGFloat, _ y: CGFloat, _ color: NSColor = NSColor(white: 0.88, alpha: 1), label: String? = nil) -> Target {
        Target(name: name, rect: NSRect(x: x, y: y, width: 130, height: 44), color: color, label: label)
    }

    var knob: NSRect { NSRect(x: 134 + 300 * value, y: 264, width: 32, height: 32) }

    // What can be clicked now; drawing and clicking both use it.
    func targets() -> [Target] {
        switch task {
        case "canvas": return [button("Start", 140, 250, .systemGreen), button("Stop", 330, 250, .systemRed)]
        case "icon":
            return ["star": "star.fill", "bell": "bell.fill", "bin": "trash.fill"].sorted { $0.key < $1.key }.enumerated().map {
                Target(name: $1.key, rect: NSRect(x: 180 + 96 * $0, y: 250, width: 48, height: 48), label: "", symbol: $1.value)
            }
        case "top": return [button("orange", 235, 8, .systemOrange, label: ""), button("blue", 375, 8, .systemBlue, label: "")]
        case "small":
            return ["Send me news", "Show password", "Remember me", "Use compact view", "Share usage data"].enumerated().map {
                Target(name: $1, rect: NSRect(x: 220, y: 200 + 20 * CGFloat($0), width: 150, height: 14), color: .clear)
            }
        case "scroll":
            return birds.enumerated().map {
                Target(name: $1, rect: NSRect(x: 100, y: 28 * CGFloat($0) - offset, width: 400, height: 26))
            }
        case "drag": return [Target(name: "knob", rect: knob, color: .systemBlue, label: "")]
        case "popup":
            let menu = ["Red", "Green", "Blue"].enumerated().map { button($1, 235, 250 + 44 * CGFloat($0)) }
            return [button("Options", 235, 200)] + (open ? menu : [])
        case "type": return [Target(name: "box", rect: NSRect(x: 150, y: 250, width: 300, height: 36), label: text)]
        case "two":
            let tabs = [button("Home", 165, 20), button("Billing", 305, 20)]
            return tabs + (billing ? [button("Export", 165, 250), button("Refund", 305, 250)] : [])
        default: return [button("Save", 90, 250), button("Share", 235, 250), button("Print", 380, 250)]
        }
    }

    func write(_ words: String, _ x: CGFloat, _ y: CGFloat, _ size: CGFloat = 15) {
        words.draw(at: NSPoint(x: x, y: y), withAttributes: [.font: NSFont.systemFont(ofSize: size), .foregroundColor: NSColor.black])
    }

    override func draw(_ dirty: NSRect) {
        NSColor.white.setFill()
        bounds.fill()
        if task == "drag" {
            write("Volume", 150, 230)
            NSColor.lightGray.setFill()
            NSRect(x: 150, y: 277, width: 300, height: 6).fill()
        }
        if task == "type" { write("Name", 150, 226) }
        for t in targets() {
            t.color.setFill()
            NSBezierPath(roundedRect: t.rect, xRadius: 6, yRadius: 6).fill()
            if let s = t.symbol {
                NSImage(systemSymbolName: s, accessibilityDescription: nil)?
                    .draw(in: t.rect.insetBy(dx: 6, dy: 6), from: .zero, operation: .sourceOver, fraction: 1, respectFlipped: true, hints: nil)
            } else if task == "small" {
                NSColor.black.setStroke()
                NSBezierPath(rect: NSRect(x: t.rect.minX, y: t.rect.minY + 1, width: 12, height: 12)).stroke()
                if checked.contains(t.name) { write("✓", t.rect.minX + 1, t.rect.minY - 1, 11) }
                write(t.name, t.rect.minX + 18, t.rect.minY, 12)
            } else {
                write(t.label ?? t.name, t.rect.minX + 12, t.rect.midY - 9)
            }
        }
    }

    func changed() {
        needsDisplay = true
        let state: [String: Any] = ["task": task, "hits": hits, "text": text, "value": value, "events": events]
        try! JSONSerialization.data(withJSONObject: state).write(to: statePath, options: .atomic)
    }

    override func mouseDown(with event: NSEvent) {
        events += 1
        let p = convert(event.locationInWindow, from: nil)
        if let name = targets().last(where: { $0.rect.contains(p) })?.name {
            if name == "knob" { dragging = true } else { hits.append(name) }
            if task == "small" { checked.formSymmetricDifference([name]) }
            open = name == "Options" && !open
            typing = name == "box"
            if task == "two" && (name == "Home" || name == "Billing") { billing = name == "Billing" }
        } else {
            hits.append("miss")
            open = false
            typing = false
        }
        changed()
    }

    override func mouseDragged(with event: NSEvent) {
        guard dragging else { return }
        value = min(max((convert(event.locationInWindow, from: nil).x - 150) / 300, 0), 1)
        changed()
    }

    override func mouseUp(with event: NSEvent) { dragging = false }

    // No task wants these buttons, so anywhere is a miss.
    override func rightMouseDown(with event: NSEvent) {
        events += 1
        hits.append("miss")
        changed()
    }

    override func otherMouseDown(with event: NSEvent) { rightMouseDown(with: event) }

    override func scrollWheel(with event: NSEvent) {
        events += 1
        if task == "scroll" {
            let by = event.scrollingDeltaY * (event.hasPreciseScrollingDeltas ? 1 : 28)
            offset = min(max(offset - by, 0), 28 * CGFloat(birds.count) - bounds.height)
        }
        changed()
    }

    override func keyDown(with event: NSEvent) {
        events += 1
        if typing {
            if event.keyCode == 36 || event.keyCode == 76 {
                hits.append("submit")
            } else if event.keyCode == 51 {
                text = String(text.dropLast())
            } else if event.modifierFlags.contains(.command) {
                // An agent may paste instead of typing, and there is no Edit menu to do it.
                if event.charactersIgnoringModifiers == "v" { text += NSPasteboard.general.string(forType: .string) ?? "" }
            } else {
                text += (event.characters ?? "").filter { !$0.isNewline && $0.asciiValue.map { $0 >= 32 && $0 < 127 } ?? true }
            }
        }
        changed()
    }
}

final class Delegate: NSObject, NSApplicationDelegate {
    var window: NSWindow!

    func applicationDidFinishLaunching(_ note: Notification) {
        window = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 600, height: 560), styleMask: [.titled, .closable],
                          backing: .buffered, defer: false)
        window.title = "Practice"
        window.contentView = view
        let screen = NSScreen.main!.visibleFrame
        window.setFrameTopLeftPoint(NSPoint(x: screen.midX - 300, y: screen.maxY))
        window.makeKeyAndOrderFront(nil)
        window.makeFirstResponder(view)
        NSApp.activate(ignoringOtherApps: true)
        view.changed()  // the judge waits for this file
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ app: NSApplication) -> Bool { true }
}

let view = Practice(frame: NSRect(x: 0, y: 0, width: 600, height: 560))
if CommandLine.arguments.count > 3 {  // hidden, to look at the drawing without recording the screen
    let image = view.bitmapImageRepForCachingDisplay(in: view.bounds)!
    view.cacheDisplay(in: view.bounds, to: image)
    try! image.representation(using: .png, properties: [:])!.write(to: URL(fileURLWithPath: CommandLine.arguments[3]))
    exit(0)
}
let app = NSApplication.shared
let delegate = Delegate()
app.delegate = delegate
app.setActivationPolicy(.regular)
app.run()
