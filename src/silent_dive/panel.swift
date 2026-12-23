// The box that drops out of the notch: what Silent Dive is thinking and what it is about to do. panel.py drives it.
// In, one JSON object a line: {"state": "...", "title": "...", "text": "..."}. Out: "yes" or "no", after the state ask.
// {"state": "lips", "n": 0 to 100} adds a bar beside "go": how far open the mouth is.
// It also presses keys, for actions.py: {"state": "keys" or "media", "strokes": [[code, flags]]}. With "app", the path of
// an app (recipe.py): keys and text go there once it is in front with a window; out: "ok", or "away" if it never is.
// "paste": true puts that text in through the clipboard, which then gets back what was on it.
// {"state": "front"} answers with the path of the app in front.
// It reads and operates a running app through Accessibility. {"state": "read", "app": path} answers with one line of JSON
// {app, title, web, url, loading, menus, items}; {"state": "menu", "app", "text": "File > New"}, {"state": "click", "app", "n", "count"} and
// {"state": "set", "app", "n", "text"} (n: an item of the last read) answer "ok", "away" or "gone".
// {"state": "shot", "app"} answers with a JPEG of its front window in base64, or "denied", "away" or "late". Over that
// picture, x and y on a 0-1000 grid: "under" answers {role, name}; "at" (x, y, count), "drag" (x, y, x2, y2) and "scroll"
// (x, y, dy) answer "ok", "away" or "gone" (the window moved or closed, or something covers the point).
// {"state": "compose"} asks for a typed request, with "text" there already: "typed WORDS", or "no" after Esc. {"state": "ring", "app", "text", "seconds"
// and "n" or "x" and "y"} draws a circle there that clicks go through.
// {"state": "draw", "shapes", "text": app or ""} draws over the screen, over the last shot of that app or in a square in the
// middle; "drawn" answers "yes" or "no", "wipe" clears it. "act" with "shapes" pastes them into the app as a picture.
// {"state": "missing"} answers with a JSON list of the macOS permissions not given. It never asks for one.
// Colours taken from Freefall's Theme.swift, so the two read as one product. The box is black like the notch itself.
import AppKit
import ScreenCaptureKit
import SwiftUI

/// Places from 0 to 1000 (sketch.py).
struct Mark: Decodable, Equatable {
    var kind: String
    var color: Int
    var at: [Double]
    var text: String
}

struct Message: Decodable, Equatable {
    var state: String  // wait, go, lost, think, act, ask, compose, done, stop, error, hide
    var title: String?
    var text: String?
    var strokes: [[Int]]?
    var app: String?
    var n: Int?
    var count: Int?
    var paste: Bool?
    var x, y, x2, y2, dy: Int?
    var seconds: Double?
    var shapes: [Mark]?
}

func color(_ hex: UInt32) -> Color {
    Color(.sRGB, red: Double(hex >> 16 & 0xFF) / 255, green: Double(hex >> 8 & 0xFF) / 255, blue: Double(hex & 0xFF) / 255)
}
let canopy = color(0xFF7246), cutaway = color(0xFF5577), landed = color(0x38C98B)
let ink = color(0xF3F4F7), ink2 = color(0xA4A9B5)

final class Model: ObservableObject {
    @Published var message = Message(state: "hide")
    @Published var open = false
    @Published var words = ""  // typed so far. Not @State: that needs all of Xcode to build
    @Published var lips = Model.still
    @Published var hasKeys = true  // the box gets the keys: not after a click elsewhere
    static let still = [CGFloat](repeating: 0, count: 18)
    var notch = CGSize(width: 190, height: 32)

    func answer(_ text: String) {
        guard open, ["ask", "compose"].contains(message.state) else { return }  // one answer a question, however fast the keys come
        message.state = "think"
        say(text)
    }
}

func say(_ text: String) {
    print(text)
    fflush(stdout)
}

/// Flat against the top edge with small outward corners there, like the notch, and round at the bottom.
struct Notch: Shape {
    var ear: CGFloat = 8, round: CGFloat = 22
    func path(in r: CGRect) -> Path {
        let k = min(round, r.height / 2)
        return Path { p in
            p.move(to: CGPoint(x: r.minX - ear, y: r.minY))
            p.addQuadCurve(to: CGPoint(x: r.minX, y: r.minY + ear), control: CGPoint(x: r.minX, y: r.minY))
            p.addLine(to: CGPoint(x: r.minX, y: r.maxY - k))
            p.addQuadCurve(to: CGPoint(x: r.minX + k, y: r.maxY), control: CGPoint(x: r.minX, y: r.maxY))
            p.addLine(to: CGPoint(x: r.maxX - k, y: r.maxY))
            p.addQuadCurve(to: CGPoint(x: r.maxX, y: r.maxY - k), control: CGPoint(x: r.maxX, y: r.maxY))
            p.addLine(to: CGPoint(x: r.maxX, y: r.minY + ear))
            p.addQuadCurve(to: CGPoint(x: r.maxX + ear, y: r.minY), control: CGPoint(x: r.maxX, y: r.minY))
            p.closeSubpath()
        }
    }
}

struct Key: View {
    let text: String, what: String
    var body: some View {
        HStack(spacing: 5) {
            Text(verbatim: text).font(.system(size: 11, weight: .semibold, design: .monospaced)).foregroundStyle(ink)
                .padding(.horizontal, 6).frame(minHeight: 20)
                .background(RoundedRectangle(cornerRadius: 6).fill(.white.opacity(0.14)))
            Text(verbatim: what).font(.system(size: 11, weight: .medium)).foregroundStyle(ink2)
        }
        .fixedSize()
    }
}

/// The mouth over the last half second or so: proof that it is seen, as a voice app shows a sound wave.
struct Lips: View {
    let open: [CGFloat]
    var body: some View {
        HStack(spacing: 2.5) {
            ForEach(open.indices, id: \.self) { Capsule().fill(canopy).frame(width: 3, height: 4 + 22 * open[$0]) }
        }
        .frame(height: 26).accessibilityHidden(true)
    }
}

/// One line to type a request in.
struct Compose: View {
    @ObservedObject var model: Model
    @FocusState private var typing: Bool
    var body: some View {
        TextField("What should I do?", text: $model.words)
            .textFieldStyle(.plain).font(.system(size: 14, weight: .medium)).foregroundStyle(ink).colorScheme(.dark)
            .focused($typing)
            .onAppear { DispatchQueue.main.async { typing = true } }
            .onSubmit {
                let line = model.words.split(whereSeparator: \.isWhitespace).joined(separator: " ")
                model.answer(line.isEmpty ? "no" : "typed " + line.prefix(500))
            }
            .onExitCommand { model.answer("no") }
    }
}

struct Content: View {
    @ObservedObject var model: Model
    var body: some View {
        let m = model.message
        HStack(alignment: .center, spacing: 12) {
            Group {
                switch m.state {
                case "wait", "think", "act": ProgressView().controlSize(.small).colorScheme(.dark).brightness(0.5)
                case "done": Image(systemName: "checkmark.circle.fill").foregroundStyle(landed)
                case "error": Image(systemName: "exclamationmark.circle.fill").foregroundStyle(cutaway)
                case "stop": Image(systemName: "xmark.circle.fill").foregroundStyle(ink2)
                case "lost": Image(systemName: "eye.slash.fill").foregroundStyle(cutaway)
                case "compose": Image(systemName: "keyboard").foregroundStyle(canopy)
                case "ask": Image(systemName: "questionmark.circle.fill").foregroundStyle(canopy)
                default: Image(systemName: "mouth.fill").foregroundStyle(canopy)
                }
            }
            .font(.system(size: 17)).frame(width: 22)
            VStack(alignment: .leading, spacing: 3) {
                // The words come from a lip reader and a language model: shown verbatim, never as markup.
                Text(verbatim: m.title ?? "").font(.system(size: m.state == "compose" ? 11 : 14, weight: .semibold))
                    .foregroundStyle(m.state == "compose" ? ink2 : ink).lineLimit(["ask", "done", "error"].contains(m.state) ? 6 : 3)
                if m.state == "compose" {
                    Compose(model: model)
                } else if let text = m.text, !text.isEmpty {
                    Text(verbatim: text).font(.system(size: 12)).foregroundStyle(ink2).lineLimit(4)
                }
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            switch m.state {
            case "go": Lips(open: model.lips)
            case "think", "act": Key(text: "right ⌥", what: "cancel")
            case "ask":
                Button { model.answer("yes") } label: { Key(text: model.hasKeys ? "return" : "click", what: "yes") }.buttonStyle(.plain)
                Button { model.answer("no") } label: { Key(text: model.hasKeys ? "esc" : "click", what: "no") }.buttonStyle(.plain)
            case "compose" where !model.hasKeys: Key(text: "click", what: "to type")
            case "compose":
                Key(text: "return", what: "go")
                Key(text: "esc", what: "close")
            default: EmptyView()
            }
        }
        .padding(.horizontal, 18).padding(.top, model.notch.height + 8).padding(.bottom, 14).frame(width: 440)
    }
}

struct Root: View {
    @ObservedObject var model: Model
    var body: some View {
        VStack(spacing: 0) {
            ZStack(alignment: .top) {
                if model.open { Content(model: model).transition(.opacity) }
            }
            .frame(minWidth: model.notch.width, minHeight: model.notch.height)
            .background(Notch().fill(.black).shadow(color: .black.opacity(model.open ? 0.35 : 0), radius: 10, y: 4))
            .fixedSize()
            Spacer(minLength: 0)
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .top)
    }
}

final class Host: NSHostingView<Root> {
    override func acceptsFirstMouse(for event: NSEvent?) -> Bool { true }
    override var safeAreaInsets: NSEdgeInsets { .init() }  // drawn under the notch on purpose
}

/// Takes the keyboard while it asks, without becoming the active app, so the user's app stays in front.
final class Panel: NSPanel {
    let model: Model
    init(_ model: Model) {
        self.model = model
        super.init(contentRect: .zero, styleMask: [.borderless, .nonactivatingPanel], backing: .buffered, defer: false)
        level = .screenSaver
        isOpaque = false
        backgroundColor = .clear
        hasShadow = false
        hidesOnDeactivate = false
        collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary, .stationary, .ignoresCycle]
        contentView = Host(rootView: Root(model: model))
    }
    override var canBecomeKey: Bool { ["ask", "compose"].contains(model.message.state) }
    override func becomeKey() { super.becomeKey(); model.hasKeys = true }
    override func resignKey() { super.resignKey(); model.hasKeys = false }
    override func constrainFrameRect(_ rect: NSRect, to screen: NSScreen?) -> NSRect { rect }  // over the menu bar

    override func keyDown(with event: NSEvent) {
        guard model.message.state == "ask", !event.isARepeat, event.modifierFlags.intersection([.command, .control]).isEmpty else { return }
        switch event.keyCode {
        case 36, 76: model.answer("yes")
        case 53: model.answer("no")
        default: break
        }
    }
}

let safari = "com.apple.Safari"
let browsers: Set = [safari, "com.google.Chrome", "org.mozilla.firefox", "com.microsoft.edgemac", "com.brave.Browser",
                     "company.thebrowser.Browser", "company.thebrowser.dia", "com.operasoftware.Opera"]
let newTab = [17, 1 << 20], closeWindow = [13, 1 << 20 | 1 << 17], closeTab = [13, 1 << 20]
let hasTabs = browsers.union(["com.apple.Terminal", "com.googlecode.iterm2", "com.apple.finder", "com.mitchellh.ghostty"])

func press(_ strokes: [[Int]]) {
    for s in strokes where s.count == 2 {
        for down in [true, false] {
            let event = CGEvent(keyboardEventSource: nil, virtualKey: CGKeyCode(s[0]), keyDown: down)
            event?.flags = CGEventFlags(rawValue: UInt64(s[1]))
            event?.post(tap: .cghidEventTap)
        }
        usleep(30_000)  // three quick page downs are otherwise taken as one
    }
}

/// Types text as it is, whatever the keyboard layout.
func type(_ text: String) {
    for character in text {
        let units = Array(String(character).utf16)
        for down in [true, false] {
            let event = CGEvent(keyboardEventSource: nil, virtualKey: 0, keyDown: down)
            event?.flags = []  // or a key the user holds would turn it into a shortcut
            event?.keyboardSetUnicodeString(stringLength: units.count, unicodeString: units)
            event?.post(tap: .cghidEventTap)
        }
        usleep(4_000)
    }
}

/// The text in one piece: code editors add closing tags and brackets to what is typed. The clipboard is the user's, so it
/// gets back what was on it, unless they copied something in the meantime.
var giveBack: (() -> Void)?
func paste(_ text: String, picture: Data? = nil, on board: NSPasteboard = .general, then done: @escaping () -> Void) {
    giveBack?()  // from a paste just before
    let kept = (board.pasteboardItems ?? []).map { old in
        let item = NSPasteboardItem()
        for kind in old.types { if let data = old.data(forType: kind) { item.setData(data, forType: kind) } }
        return item
    }
    let ours = NSPasteboardItem()
    if let picture { ours.setData(picture, forType: .png) } else { ours.setString(text, forType: .string) }
    ours.setString("", forType: .init("org.nspasteboard.TransientType"))  // clipboard managers leave it out
    board.prepareForNewContents(with: .currentHostOnly)  // not to the user's phone
    board.writeObjects([ours])
    let count = board.changeCount
    giveBack = {
        giveBack = nil
        guard board.changeCount == count else { return }
        board.clearContents()
        if !kept.isEmpty { board.writeObjects(kept) }
    }
    press([[9, 1 << 20]])  // cmd+v
    DispatchQueue.main.asyncAfter(deadline: .now() + 0.7, execute: done)
    // A busy app reads the clipboard late, and would get the old one.
    DispatchQueue.main.asyncAfter(deadline: .now() + 2) { if board.changeCount == count { giveBack?() } }
}

/// In front, and showing a window: an app that is still starting would lose the keys. Safari's path is not the one it
/// runs from, so apps are compared by identifier.
func isReady(_ path: String) -> Bool {
    guard let front = NSWorkspace.shared.frontmostApplication, let id = front.bundleIdentifier,
          id == Bundle(path: path)?.bundleIdentifier else { return false }
    let windows = CGWindowListCopyWindowInfo([.optionOnScreenOnly, .excludeDesktopElements], kCGNullWindowID) as? [[String: Any]]
    return (windows ?? []).contains {
        $0[kCGWindowOwnerPID as String] as? pid_t == front.processIdentifier && $0[kCGWindowLayer as String] as? Int == 0
    }
}

func act(_ message: Message, in app: String, tries: Int = 100) {
    if isReady(app) {
        press(message.strokes ?? [])
        if let shapes = message.shapes { return paste("", picture: picture(of: shapes)) { say("ok") } }
        if message.paste == true { return paste(message.text ?? "") { say("ok") } }
        type(message.text ?? "")
        return say("ok")
    }
    if tries == 0 { return say("away") }
    DispatchQueue.main.asyncAfter(deadline: .now() + 0.05) { act(message, in: app, tries: tries - 1) }
}

/// Shortcuts go to the app in front, as if typed. Two of them depend on which app that is.
func pressInFront(_ strokes: [[Int]]) {
    let front = NSWorkspace.shared.frontmostApplication?.bundleIdentifier ?? ""
    if strokes == [closeWindow], !browsers.contains(front) { return press([closeTab]) }  // plain Cmd-W elsewhere
    guard strokes == [newTab], !hasTabs.contains(front),
          let browser = NSWorkspace.shared.urlForApplication(toOpen: URL(string: "https://example.com")!)
    else { return press(strokes) }
    NSWorkspace.shared.openApplication(at: browser, configuration: .init()) { running, _ in
        // Only once it is in front: before that the shortcut would go to the wrong app.
        for _ in 0..<40 where running?.isActive == false { usleep(50_000) }
        if running?.isActive == true { press(strokes) }
    }
}

func pressMedia(_ key: Int) {
    for state in [0xA, 0xB] {  // down, up
        NSEvent.otherEvent(with: .systemDefined, location: .zero, modifierFlags: .init(rawValue: UInt(state << 8)),
                           timestamp: 0, windowNumber: 0, context: nil, subtype: 8, data1: key << 16 | state << 8,
                           data2: -1)?.cgEvent?.post(tap: .cghidEventTap)
    }
}

// Reading and operating another app. The walk follows Freefall's AX.swift and LiveSupport.swift (MIT).

/// All of these in one round trip to the app; a missing one comes back as an AXValue holding an error.
func attributes(_ element: AXUIElement, _ names: [String]) -> [String: AnyObject] {
    var values: CFArray?
    AXUIElementCopyMultipleAttributeValues(element, names as CFArray, .init(), &values)
    guard let values = values as? [AnyObject], values.count == names.count else { return [:] }
    var out: [String: AnyObject] = [:]
    for (name, value) in zip(names, values) {
        if CFGetTypeID(value) == AXValueGetTypeID(), AXValueGetType(value as! AXValue) == .axError { continue }
        out[name] = value
    }
    return out
}

func attribute(_ element: AXUIElement, _ name: String) -> AnyObject? {
    var value: CFTypeRef?
    return AXUIElementCopyAttributeValue(element, name as CFString, &value) == .success ? value : nil
}

func elementAttribute(_ element: AXUIElement, _ name: String) -> AXUIElement? {
    guard let v = attribute(element, name), CFGetTypeID(v) == AXUIElementGetTypeID() else { return nil }
    return (v as! AXUIElement)
}

func rectangle(_ position: AnyObject?, _ size: AnyObject?) -> CGRect? {
    guard let p = position, let s = size, CFGetTypeID(p) == AXValueGetTypeID(), CFGetTypeID(s) == AXValueGetTypeID()
    else { return nil }
    var rect = CGRect.zero
    AXValueGetValue(p as! AXValue, .cgPoint, &rect.origin)
    AXValueGetValue(s as! AXValue, .cgSize, &rect.size)
    return rect
}

func now() -> Double { ProcessInfo.processInfo.systemUptime }

struct Node {
    let element: AXUIElement
    let role, subrole, title, description, placeholder, help, identifier, value: String
    let frame: CGRect?
    let children: [AXUIElement]
    let selected: Bool

    static let names = ["AXRole", "AXSubrole", "AXTitle", "AXDescription", "AXValue", "AXPlaceholderValue", "AXHelp",
                        "AXIdentifier", "AXPosition", "AXSize", "AXChildren", "AXSelected"]

    init(_ element: AXUIElement) {
        let a = attributes(element, Node.names)
        func text(_ name: String, _ most: Int = 120) -> String {
            let v = a[name]
            let s = v as? String ?? (v as? NSNumber)?.stringValue ?? ""
            return String(s.trimmingCharacters(in: .whitespacesAndNewlines).prefix(most))
        }
        self.element = element
        role = text("AXRole"); subrole = text("AXSubrole"); title = text("AXTitle"); description = text("AXDescription")
        placeholder = text("AXPlaceholderValue"); help = text("AXHelp")
        value = text("AXValue", role == "AXTextArea" ? 6000 : 120)  // all of the open document: changing it takes that
        let id = text("AXIdentifier")
        identifier = id.hasPrefix("_") ? "" : id  // AppKit's own numbering, not a name
        frame = rectangle(a["AXPosition"], a["AXSize"])
        children = a["AXChildren"] as? [AXUIElement] ?? []
        selected = a["AXSelected"] as? Bool ?? false
    }

    var name: String { [title, description, placeholder, help, identifier].first { !$0.isEmpty } ?? "" }
    var secure: Bool { subrole == "AXSecureTextField" || role == "AXSecureTextField" }
    var kind: String? {
        switch role {
        case "AXButton", "AXMenuButton", "AXDisclosureTriangle": return "button"
        case "AXPopUpButton": return "popup"
        case "AXTextField", "AXComboBox": return "field"
        case "AXTextArea": return "area"
        case "AXCheckBox": return "checkbox"
        case "AXRadioButton": return subrole == "AXTabButton" ? "tab" : "radio"
        case "AXLink": return "link"
        case "AXRow": return "row"
        case "AXCell": return "cell"
        case "AXImage": return "image"
        case "AXStaticText", "AXHeading": return "text"
        case "AXSlider": return "slider"
        case "AXMenuItem": return "menuitem"
        default: return nil
        }
    }
}

/// The text inside a row or cell, never from a password field.
func textInside(_ node: Node, until deadline: Double) -> String {
    var stack = node.children.reversed() as [AXUIElement], found: [String] = [], seen = 0
    while let e = stack.popLast(), seen < 60, now() < deadline {
        seen += 1
        let n = Node(e)
        if n.secure { continue }
        let text = n.role == "AXStaticText" || n.role == "AXTextField" ? (n.value.isEmpty ? n.name : n.value)
            : n.role == "AXImage" ? n.description : ""
        if !text.isEmpty, found.last != text { found.append(text) }
        stack += n.children.reversed()
    }
    return String(found.joined(separator: " ").prefix(120))
}

struct Item {
    let element: AXUIElement
    let kind, name, value: String
    let on, focused: Bool
    let at: CGPoint
    let over: Bool  // in a sheet, popover or open menu
}

/// Sheets, popovers, open menus and dialogs first, then the window; each top to bottom.
func readItems(_ app: AXUIElement, until deadline: Double) -> (title: String, items: [Item], web: Bool, url: String, loading: Bool) {
    let window = elementAttribute(app, "AXFocusedWindow") ?? elementAttribute(app, "AXMainWindow")
        ?? (attribute(app, "AXWindows") as? [AXUIElement])?.first
    let focus = elementAttribute(app, "AXFocusedUIElement")
    let over: Set = ["AXSheet", "AXPopover", "AXMenu"]
    func role(_ e: AXUIElement) -> String { attribute(e, "AXRole") as? String ?? "" }
    var fronts = (attribute(app, "AXChildren") as? [AXUIElement] ?? []).filter { role($0) == "AXMenu" }
    fronts += (attribute(app, "AXWindows") as? [AXUIElement] ?? []).filter {
        ["AXDialog", "AXSystemDialog"].contains(attribute($0, "AXSubrole") as? String ?? "")
    }
    let inWindow = window.flatMap { attribute($0, "AXChildren") as? [AXUIElement] } ?? []
    fronts += inWindow.filter { over.contains(role($0)) }
    var up = focus  // a popover deep in the window is where the focus went
    for _ in 0..<16 {
        guard let e = up else { break }
        if over.contains(role(e)) { fronts.append(e); break }
        up = elementAttribute(e, "AXParent")
    }

    var walked: [AXUIElement] = [], items: [Item] = [], seen = 0, web = false
    var page: (url: String, loading: Bool)?
    func walk(_ element: AXUIElement, clip: CGRect, inside: String, inRow: Bool, over onTop: Bool, depth: Int) {
        guard items.count < 250, seen < 5000, depth < 60, now() < deadline,
              !walked.contains(where: { CFEqual($0, element) }) else { return }
        seen += 1
        let n = Node(element)
        if n.secure { return }  // and nothing under it
        var clip = clip
        if let f = n.frame, f.width > 1, f.height > 1 {
            if !f.intersects(clip) { return }  // scrolled out of sight
            if n.role == "AXScrollArea" { clip = clip.intersection(f) }
        }
        if n.role == "AXWebArea", !n.children.isEmpty { web = true }
        if n.role == "AXWebArea", page == nil {  // the outermost: frames come later. No word about loading is no "loading"
            page = ((attribute(element, "AXURL") as? URL)?.absoluteString ?? "",
                    (attribute(element, "AXLoaded") as? Bool).map { !$0 } ?? false)
        }
        var inside = inside, inRow = inRow
        let onTop = onTop || over.contains(n.role)
        // Inside a row its text is already the row's name.
        let absorbed = inRow && ["AXStaticText", "AXTextField", "AXImage", "AXCell"].contains(n.role)
        if let kind = n.kind, !absorbed, let f = n.frame, f.width > 1, f.height > 1 {
            var name = n.name
            let value = ["field", "area", "popup", "slider"].contains(kind) ? n.value : ""
            if kind == "row" || kind == "cell" {
                let text = textInside(n, until: deadline)
                if !text.isEmpty { name = text }
                inRow = true
            }
            if kind == "text" || kind == "link", name.isEmpty { name = n.value }
            if kind == "text", !n.value.isEmpty { name = n.value }
            let repeated = (kind == "text" || kind == "image") && name == inside
            let keep = ["field", "area", "popup", "checkbox", "slider"].contains(kind) || !name.isEmpty
            if keep && !repeated {
                let on = ["checkbox", "radio", "tab"].contains(kind) ? n.value == "1" : kind == "row" && n.selected
                items.append(Item(element: element, kind: kind, name: name, value: value, on: on,
                                  focused: focus.map { CFEqual($0, element) } ?? false, at: f.origin, over: onTop))
                if !name.isEmpty { inside = name }
            }
        }
        var children = n.children
        // A long table hands over only the rows on screen.
        if ["AXTable", "AXOutline"].contains(n.role),
           let rows = attribute(element, "AXVisibleRows") as? [AXUIElement], !rows.isEmpty { children = rows }
        for child in children { walk(child, clip: clip, inside: inside, inRow: inRow, over: onTop, depth: depth + 1) }
    }

    var out: [Item] = []
    func take(_ root: AXUIElement) {
        items = []
        let n = Node(root)
        let clip = n.frame.flatMap { $0.width > 1 ? $0 : nil } ?? .infinite
        walk(root, clip: clip, inside: "", inRow: false, over: false, depth: 0)
        walked.append(root)
        out += items.sorted { ($0.over ? 0 : 1, $0.at.y, $0.at.x) < ($1.over ? 0 : 1, $1.at.y, $1.at.x) }
    }
    fronts.forEach(take)
    if let window { take(window) }
    let title = window.flatMap { attribute($0, "AXTitle") as? String } ?? ""
    return (String(title.prefix(120)), Array(out.prefix(250)), web, page?.url ?? "", page?.loading ?? false)
}

let keyNames: [Int: String] = [36: "return", 76: "return", 48: "tab", 49: "space", 51: "delete", 53: "escape",
                               117: "forwarddelete", 115: "home", 119: "end", 116: "pageup", 121: "pagedown",
                               123: "left", 124: "right", 125: "down", 126: "up", 122: "f1", 120: "f2", 99: "f3",
                               118: "f4", 96: "f5", 97: "f6", 98: "f7", 100: "f8", 101: "f9", 109: "f10", 103: "f11",
                               111: "f12"]
/// Menu glyph numbers (Menus.h) for keys that have no character.
let glyphNames: [Int: String] = [2: "tab", 4: "return", 9: "space", 10: "forwarddelete", 11: "return", 23: "delete",
                                 27: "escape", 98: "pageup", 100: "left", 101: "right", 104: "up", 106: "down",
                                 107: "pagedown", 102: "home", 105: "end"]
let characterNames: [String: String] = ["\r": "return", "\t": "tab", " ": "space",
                                          "\u{1b}": "escape", "\u{8}": "delete",
                                        "\u{7f}": "delete", "\u{f700}": "up", "\u{f701}": "down", "\u{f702}": "left",
                                        "\u{f703}": "right", "\u{f728}": "forwarddelete", "\u{f729}": "home",
                                        "\u{f72b}": "end", "\u{f72c}": "pageup", "\u{f72d}": "pagedown"]

/// In our form, "shift+cmd+n"; "" when the item has none.
func shortcut(_ a: [String: AnyObject]) -> String {
    let char = a["AXMenuItemCmdChar"] as? String ?? ""
    let code = (a["AXMenuItemCmdVirtualKey"] as? NSNumber)?.intValue
    let glyph = (a["AXMenuItemCmdGlyph"] as? NSNumber)?.intValue
    guard let key = glyph.flatMap({ glyphNames[$0] }) ?? characterNames[char]
            // F1 to F12 come as private characters.
            ?? char.unicodeScalars.first.flatMap({ (0xF704...0xF70F).contains($0.value) ? "f\($0.value - 0xF703)" : nil })
            ?? (char.isEmpty ? code.flatMap { keyNames[$0] } : char.lowercased()) else { return "" }
    let m = (a["AXMenuItemCmdModifiers"] as? NSNumber)?.intValue ?? 0
    var parts: [String] = []
    if m & 4 != 0 { parts.append("ctrl") }
    if m & 2 != 0 { parts.append("option") }
    if m & 1 != 0 { parts.append("shift") }
    if m & 16 != 0 { parts.append("fn") }
    if m & 8 == 0 { parts.append("cmd") }
    return (parts + [key]).joined(separator: "+")
}

/// History, bookmarks and recent files are private and long: only the commands that are always there are listed.
let fixedCommands: Set = ["Show All History", "Show Full History", "Clear History…", "Clear Menu", "Bookmark Manager",
                          "Add Bookmark…", "Edit Bookmarks",
                          "Bookmark This Tab…", "Bookmark All Tabs…", "Back", "Forward",
                          "Home", "Reopen Last Closed Tab", "Reopen Last Closed Window"]

/// The menu bar, read without opening it.
func readMenus(_ app: AXUIElement, until deadline: Double) -> [(path: String, key: String, element: AXUIElement)] {
    let names = ["AXTitle", "AXChildren", "AXMenuItemCmdChar", "AXMenuItemCmdModifiers",
                 "AXMenuItemCmdVirtualKey", "AXMenuItemCmdGlyph"]
    var out: [(path: String, key: String, element: AXUIElement)] = []
    func walk(_ menu: AXUIElement, _ path: String, depth: Int, hidden: Bool) {
        for item in attribute(menu, "AXChildren") as? [AXUIElement] ?? [] {
            if now() > deadline { return }
            let a = attributes(item, names)
            let title = a["AXTitle"] as? String ?? ""
            // Not whether it is greyed out: an app works that out when the menu opens, so before that it is often wrong.
            if title.isEmpty || ["Services", "Speech", "Substitutions"].contains(title) { continue }
            let here = path + " > " + title
            if let sub = (a["AXChildren"] as? [AXUIElement])?.first {
                if depth < 2, !hidden { walk(sub, here, depth: depth + 1, hidden: title.contains("Recent")) }
                continue
            }
            let key = shortcut(a)
            if !hidden || !key.isEmpty || fixedCommands.contains(title) { out.append((here, key, item)) }
        }
    }
    let bar = elementAttribute(app, "AXMenuBar").flatMap { attribute($0, "AXChildren") as? [AXUIElement] } ?? []
    for top in bar {
        let title = attribute(top, "AXTitle") as? String ?? ""
        guard !title.isEmpty, let menu = (attribute(top, "AXChildren") as? [AXUIElement])?.first else { continue }
        walk(menu, title, depth: 0, hidden: ["History", "Bookmarks"].contains(title) || title.contains("Recent"))
    }
    return out
}

let axQueue = DispatchQueue(label: "ax")  // an app that hangs must not stop the keys
var lastRead: (app: String, items: [AXUIElement]) = ("", [])
var woken: Set<pid_t> = [], enhanced: Set<pid_t> = []  // each is asked, and waited for, once

func running(_ path: String) -> NSRunningApplication? {
    guard let id = Bundle(path: path)?.bundleIdentifier else { return nil }
    return NSRunningApplication.runningApplications(withBundleIdentifier: id).first
}

/// Chromium and Electron build their accessibility tree only when asked.
func isChromium(_ app: NSRunningApplication) -> Bool {
    if let id = app.bundleIdentifier, browsers.subtracting([safari, "org.mozilla.firefox"]).contains(id) { return true }
    guard let frameworks = app.bundleURL?.appendingPathComponent("Contents/Frameworks") else { return false }
    return ["Electron Framework.framework", "Chromium Embedded Framework.framework"].contains {
        FileManager.default.fileExists(atPath: frameworks.appendingPathComponent($0).path)
    }
}

func read(_ path: String) -> String {
    let start = now()
    guard let target = running(path) else { return "away" }
    let app = AXUIElementCreateApplication(target.processIdentifier)
    let chromium = isChromium(target)
    AXUIElementSetAttributeValue(app, "AXManualAccessibility" as CFString, kCFBooleanTrue)
    if chromium, woken.insert(target.processIdentifier).inserted { usleep(250_000) }
    var seen = readItems(app, until: start + 1)
    if chromium, !seen.web, now() < start + 0.6, enhanced.insert(target.processIdentifier).inserted {
        AXUIElementSetAttributeValue(app, "AXEnhancedUserInterface" as CFString, kCFBooleanTrue)
        usleep(250_000)
        seen = readItems(app, until: start + 1)
    }
    lastRead = (path, seen.items.map(\.element))
    let state: [String: Any] = [
        "app": (path as NSString).lastPathComponent.replacingOccurrences(of: ".app", with: ""),
        "title": seen.title,
        "web": seen.web, "url": seen.url, "loading": seen.loading,  // only for waiting: never shown to a model
        "menus": readMenus(app, until: start + 1.3).map { [$0.path, $0.key] },
        "items": seen.items.enumerated().map { i, item in
            ["n": i + 1, "role": item.kind, "name": item.name, "value": item.value, "on": item.on,
             "focused": item.focused] as [String: Any]
        },
    ]
    let data = try? JSONSerialization.data(withJSONObject: state, options: [.withoutEscapingSlashes])
    return data.map { String(decoding: $0, as: UTF8.self) } ?? "gone"
}

/// An app that opens a dialog answers only when it closes: no answer in time still means it was pressed.
func perform(_ element: AXUIElement) -> String {
    let result = AXUIElementPerformAction(element, "AXPress" as CFString)
    return result == .success || result == .cannotComplete ? "ok" : "gone"
}

func inFront(_ path: String) -> Bool {
    for _ in 0..<20 where !isReady(path) { usleep(50_000) }
    return isReady(path)
}

/// The element, or something inside it.
func isWithin(_ element: AXUIElement?, _ outer: AXUIElement) -> Bool {
    var e = element
    for _ in 0..<16 {
        guard let here = e else { break }
        if CFEqual(here, outer) { return true }
        e = elementAttribute(here, "AXParent")
    }
    return false
}

func click(_ element: AXUIElement, count: Int, in path: String) -> String {
    var names: CFArray?
    guard AXUIElementCopyActionNames(element, &names) == .success else { return "gone" }
    if count == 1 {
        if (names as? [String] ?? []).contains("AXPress") { return perform(element) }
        if attribute(element, "AXRole") as? String == "AXRow",
           AXUIElementSetAttributeValue(element, "AXSelected" as CFString, kCFBooleanTrue) == .success { return "ok" }
    }
    guard inFront(path) else { return "away" }
    let place = rectangle(attribute(element, "AXPosition"), attribute(element, "AXSize"))
    guard let f = place, f.width > 1 else { return "gone" }
    let point = CGPoint(x: f.midX, y: f.midY)
    guard let pid = running(path)?.processIdentifier, uncovered(point, pid),
          isWithin(hitTest(pid, point), element) else { return "gone" }  // something else is on top of it
    mouseClick(point, count: count)
    return "ok"
}

func mouse(_ kind: CGEventType, _ point: CGPoint, click: Int = 1) {
    let event = CGEvent(mouseEventSource: nil, mouseType: kind, mouseCursorPosition: point, mouseButton: .left)
    event?.flags = []
    event?.setIntegerValueField(.mouseEventClickState, value: Int64(click))
    event?.post(tap: .cghidEventTap)
}

func mouseClick(_ point: CGPoint, count: Int) {
    for i in 1...max(1, min(count, 3)) {
        mouse(.leftMouseDown, point, click: i)
        mouse(.leftMouseUp, point, click: i)
        usleep(30_000)
    }
}

func set(_ element: AXUIElement, to text: String, in path: String) -> String {
    let n = Node(element)
    if n.kind == "slider" {  // "80" is 80 on a slider to 100, and 80 percent of one to 1
        guard var x = Double(text.trimmingCharacters(in: CharacterSet(charactersIn: "% "))),
              let high = (attribute(element, "AXMaxValue") as? NSNumber)?.doubleValue else { return "gone" }
        let low = (attribute(element, "AXMinValue") as? NSNumber)?.doubleValue ?? 0
        if x > high || text.contains("%") { x = low + (high - low) * min(x, 100) / 100 }
        let done = AXUIElementSetAttributeValue(element, "AXValue" as CFString, max(low, x) as CFNumber)
        return done == .success ? "ok" : "gone"
    }
    guard ["field", "area"].contains(n.kind), !n.secure else { return "gone" }
    AXUIElementSetAttributeValue(element, "AXFocused" as CFString, kCFBooleanTrue)
    func took() -> Bool { attribute(element, "AXValue") as? String == text }
    if AXUIElementSetAttributeValue(element, "AXValue" as CFString, text as CFString) == .success {
        if took() { return "ok" }
        usleep(50_000)
        if took() { return "ok" }
    }
    guard inFront(path), let app = running(path) else { return "away" }
    usleep(50_000)
    // Never type unless the keyboard is really in that field.
    let focus = elementAttribute(AXUIElementCreateApplication(app.processIdentifier), "AXFocusedUIElement")
    guard isWithin(focus, element) else { return "gone" }
    press([[0, 1 << 20]])  // cmd+a
    if text.isEmpty { press([[51, 0]]) } else { type(text) }
    return "ok"
}

// Pictures of one window, and pointing at what is in them.

struct OnScreen { let id: CGWindowID; let pid: pid_t; let frame: CGRect; let layer: Int; let alpha: Double }

/// Front to back, all layers.
func onScreen() -> [OnScreen] {
    let rows = CGWindowListCopyWindowInfo([.optionOnScreenOnly, .excludeDesktopElements], kCGNullWindowID) as? [[String: Any]]
    return (rows ?? []).compactMap { w in
        guard let id = w[kCGWindowNumber as String] as? CGWindowID, let pid = w[kCGWindowOwnerPID as String] as? pid_t,
              let bounds = w[kCGWindowBounds as String] as? NSDictionary, let frame = CGRect(dictionaryRepresentation: bounds)
        else { return nil }
        return OnScreen(id: id, pid: pid, frame: frame, layer: w[kCGWindowLayer as String] as? Int ?? 0,
                        alpha: (w[kCGWindowAlpha as String] as? NSNumber)?.doubleValue ?? 1)
    }
}

/// Would a click there reach this app? macOS says which window it reaches: not a box that lets clicks through, nor the
/// Dock's see-through window over the whole screen. Our own box is put away first when it is in the way.
func uncovered(_ point: CGPoint, _ pid: pid_t) -> Bool {
    let fromBelow = CGPoint(x: point.x, y: CGDisplayBounds(CGMainDisplayID()).height - point.y)
    func top() -> pid_t? {
        let id = NSWindow.windowNumber(at: fromBelow, belowWindowWithWindowNumber: 0)
        return onScreen().first { Int($0.id) == id }?.pid
    }
    if top() == ProcessInfo.processInfo.processIdentifier {
        DispatchQueue.main.sync { model.open = false; panel.orderOut(nil) }
        usleep(100_000)
    }
    return top() == pid
}

func hitTest(_ pid: pid_t, _ point: CGPoint) -> AXUIElement? {
    var hit: AXUIElement?
    AXUIElementCopyElementAtPosition(AXUIElementCreateApplication(pid), Float(point.x), Float(point.y), &hit)
    return hit
}

/// The window of the last picture, and the part of the screen the picture shows.
var lastShot: (app: String, pid: pid_t, id: CGWindowID, frame: CGRect, area: CGRect)?

/// The JPEG and the rectangle it shows: the window alone, or with what is open over it (a sheet, menu or popover of the
/// same app). Single-window capture as in Freefall's Capture.swift (MIT).
func capture(_ main: OnScreen, _ extras: [OnScreen]) async throws -> (jpeg: Data, area: CGRect)? {
    let content = try await SCShareableContent.excludingDesktopWindows(true, onScreenWindowsOnly: true)
    let ids = Set([main.id] + extras.map(\.id))
    let windows = content.windows.filter { ids.contains($0.windowID) }
    guard let window = windows.first(where: { $0.windowID == main.id }) else { return nil }
    var area = main.frame
    let filter: SCContentFilter
    let config = SCStreamConfiguration()
    if windows.count == 1 {
        filter = SCContentFilter(desktopIndependentWindow: window)
        config.ignoreShadowsSingleWindow = true  // or the picture is not the window's frame
    } else {
        let middle = CGPoint(x: main.frame.midX, y: main.frame.midY)
        guard let display = content.displays.first(where: { $0.frame.contains(middle) }) else { return nil }
        area = extras.reduce(area) { $0.union($1.frame) }.intersection(display.frame)
        filter = SCContentFilter(display: display, including: windows)
        config.sourceRect = area.offsetBy(dx: -display.frame.minX, dy: -display.frame.minY)
        config.ignoreShadowsDisplay = true
    }
    let scale = min(CGFloat(filter.pointPixelScale), 1280 / max(area.width, area.height))
    config.width = max(1, Int(area.width * scale))
    config.height = max(1, Int(area.height * scale))
    config.showsCursor = false
    let image = try await SCScreenshotManager.captureImage(contentFilter: filter, configuration: config)
    let jpeg = NSBitmapImageRep(cgImage: image).representation(using: .jpeg, properties: [.compressionFactor: 0.7])
    return jpeg.map { ($0, area) }
}

/// Waited for on the ax queue, so that answers stay in the order they were asked, but never more than 3 s.
func shot(_ path: String) -> String {
    lastShot = nil
    guard CGPreflightScreenCaptureAccess() else { return "denied" }
    guard let target = running(path) else { return "away" }
    let pid = target.processIdentifier, app = AXUIElementCreateApplication(pid)
    var window = elementAttribute(app, "AXFocusedWindow")
    if window.map({ attribute($0, "AXRole") as? String == "AXSheet" }) ?? true {
        window = elementAttribute(app, "AXMainWindow") ?? window
    }
    let place = window.flatMap { rectangle(attribute($0, "AXPosition"), attribute($0, "AXSize")) }
    let mine = onScreen().filter { $0.pid == pid && $0.alpha > 0 && $0.frame.width > 1 && $0.frame.height > 1 }
    guard let main = mine.first(where: { $0.frame == place }) ?? mine.first(where: { $0.layer == 0 }) else { return "away" }
    let menuLayer = Int(CGWindowLevelForKey(.popUpMenuWindow))
    let extras = mine.prefix { $0.id != main.id }.filter { $0.layer == menuLayer || $0.frame.intersects(main.frame) }
    let done = DispatchSemaphore(value: 0)
    var result: (jpeg: Data, area: CGRect)?
    let task = Task.detached {
        let taken = try? await capture(main, Array(extras))
        result = taken
        done.signal()
    }
    guard done.wait(timeout: .now() + 3) == .success else { task.cancel(); return "late" }
    guard let taken = result else { return "away" }
    lastShot = (path, pid, main.id, main.frame, taken.area)
    return taken.jpeg.base64EncodedString()
}

func point(_ message: Message, in path: String) -> String {
    guard let target = running(path) else { return "away" }
    let pid = target.processIdentifier
    guard let last = lastShot, last.app == path, last.pid == pid,
          onScreen().contains(where: { $0.id == last.id && $0.frame == last.frame }) else { return "gone" }
    func place(_ x: Int?, _ y: Int?) -> CGPoint? {
        guard let x, let y, (0...1000).contains(x), (0...1000).contains(y) else { return nil }
        return CGPoint(x: last.area.minX + last.area.width * CGFloat(min(x, 999)) / 1000,
                       y: last.area.minY + last.area.height * CGFloat(min(y, 999)) / 1000)
    }
    guard let from = place(message.x, message.y) else { return "gone" }
    if message.state == "under" {
        guard let hit = hitTest(pid, from) else { return "{}" }
        var element = hit, node = Node(hit)
        // A button's label or picture is named by the button.
        for _ in 0..<3 where !node.secure && node.name.isEmpty && node.value.isEmpty {
            guard let up = elementAttribute(element, "AXParent"), Node(up).role != "AXWindow" else { break }
            element = up; node = Node(up)
        }
        let found = node.secure ? ["role": "AXSecureTextField", "name": ""]
            : ["role": node.kind ?? node.role, "name": node.name.isEmpty && node.kind == "text" ? node.value : node.name]
        let data = try? JSONSerialization.data(withJSONObject: found, options: [.withoutEscapingSlashes])
        return data.map { String(decoding: $0, as: UTF8.self) } ?? "{}"
    }
    let to = message.state == "drag" ? place(message.x2, message.y2) : from
    // ponytail: scrolling wants the app in front too; posting to its pid from behind has not been tried.
    guard let to, inFront(path), uncovered(from, pid), uncovered(to, pid) else { return "gone" }
    let count = message.count ?? 1
    if message.state == "at", count == 1, let hit = hitTest(pid, from) {
        var names: CFArray?
        AXUIElementCopyActionNames(hit, &names)
        if (names as? [String] ?? []).contains("AXPress") { return perform(hit) }
    }
    let pointer = CGEvent(source: nil)?.location
    switch message.state {
    case "at": mouseClick(from, count: count)
    case "drag":
        mouse(.leftMouseDown, from)
        for i in 1...8 {
            usleep(20_000)
            let t = CGFloat(i) / 8
            mouse(.leftMouseDragged, CGPoint(x: from.x + (to.x - from.x) * t, y: from.y + (to.y - from.y) * t))
        }
        mouse(.leftMouseUp, to)
    default:
        mouse(.mouseMoved, from)
        let wheel = CGEvent(scrollWheelEvent2Source: nil, units: .pixel, wheelCount: 1,
                            wheel1: Int32(clamping: -(message.dy ?? 0)), wheel2: 0, wheel3: 0)
        wheel?.location = from
        wheel?.flags = []
        wheel?.post(tap: .cghidEventTap)
    }
    usleep(50_000)  // the app gets the events before the pointer goes back
    if let pointer { CGWarpMouseCursorPosition(pointer) }
    return "ok"
}

/// A circle around something, with a few words, over everything. Clicks and pictures go past it.
struct Circled: View {
    let text: String, size: CGSize, below: Bool
    var body: some View {
        VStack(spacing: 6) {
            if !below { note }
            RoundedRectangle(cornerRadius: min(16, size.height / 2)).strokeBorder(canopy, lineWidth: 3)
                .shadow(color: .black.opacity(0.4), radius: 3).frame(width: size.width, height: size.height)
            if below { note }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: below ? .top : .bottom)
    }
    @ViewBuilder var note: some View {
        if !text.isEmpty {
            Text(verbatim: text).font(.system(size: 13, weight: .semibold)).foregroundStyle(ink).lineLimit(3)
                .padding(.horizontal, 10).padding(.vertical, 6).background(RoundedRectangle(cornerRadius: 8).fill(.black))
        }
    }
}

var circle: NSPanel?, circles = 0

/// place: from the top left of the main screen, as Accessibility has it.
func ring(_ place: CGRect, _ text: String, _ seconds: Double) {
    circles += 1
    let this = circles, r = place.insetBy(dx: -8, dy: -8), note: CGFloat = 90, wide = max(r.width, 320)
    let height = CGDisplayBounds(CGMainDisplayID()).height, below = r.maxY + note < height
    let frame = CGRect(x: r.midX - wide / 2, y: height - (below ? r.maxY + note : r.maxY), width: wide, height: r.height + note)
    let p = circle ?? NSPanel(contentRect: frame, styleMask: [.borderless, .nonactivatingPanel], backing: .buffered, defer: false)
    p.level = .screenSaver
    p.isOpaque = false
    p.backgroundColor = .clear
    p.hasShadow = false
    p.hidesOnDeactivate = false
    p.ignoresMouseEvents = true
    p.sharingType = .none
    p.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary, .stationary, .ignoresCycle]
    p.contentView = NSHostingView(rootView: Circled(text: text, size: r.size, below: below))
    p.setFrame(frame, display: true)
    p.orderFrontRegardless()
    circle = p
    DispatchQueue.main.asyncAfter(deadline: .now() + max(0.2, min(seconds, 20))) { if circles == this { p.orderOut(nil) } }
}

/// Draws shapes in a view whose y goes down. area: where 0 to 1000 is. shown: from 0 to 1, how much is there already.
func render(_ shapes: [Mark], in area: CGRect, shown: Double = 1) {
    let sx = area.width / 1000, sy = area.height / 1000, s = min(sx, sy)
    func point(_ x: Double, _ y: Double) -> CGPoint { CGPoint(x: area.minX + x * sx, y: area.minY + y * sy) }
    func corners(_ at: [Double]) -> [CGPoint] { stride(from: 0, to: at.count - 1, by: 2).map { point(at[$0], at[$0 + 1]) } }
    let each = shown * Double(shapes.count)
    for (i, shape) in shapes.enumerated() where Double(i) < each {
        let part = min(1, each - Double(i)), at = shape.at
        let color = NSColor(srgbRed: Double(shape.color >> 16 & 0xFF) / 255, green: Double(shape.color >> 8 & 0xFF) / 255,
                            blue: Double(shape.color & 0xFF) / 255, alpha: 1)
        color.set()
        let line = NSBezierPath()
        line.lineWidth = max(3, 7 * s)
        line.lineCapStyle = .round
        line.lineJoinStyle = .round
        let words = String(shape.text.prefix(Int((Double(shape.text.count) * part).rounded(.up))))
        switch shape.kind {
        case "rect", "oval", "box", "ring":
            guard at.count == 4 else { continue }
            let r = CGRect(origin: point(at[0], at[1]), size: CGSize(width: at[2] * sx, height: at[3] * sy)).standardized
            let round = ["oval", "ring"].contains(shape.kind)
            let path = round ? NSBezierPath(ovalIn: r) : NSBezierPath(rect: r)
            path.lineWidth = line.lineWidth
            if ["rect", "oval"].contains(shape.kind) { path.fill() } else { path.stroke() }
        case "shape":
            for (n, p) in corners(at).enumerated() { if n == 0 { line.move(to: p) } else { line.line(to: p) } }
            line.close()
            line.fill()
        case "line", "arrow", "path":
            let p = corners(at)
            guard p.count > 1 else { continue }
            line.move(to: p[0])
            if shape.kind == "path", p.count > 2 {  // through the middles, bent by the points
                for n in 1..<(p.count - 1) {
                    let to = n == p.count - 2 ? p[n + 1] : CGPoint(x: (p[n].x + p[n + 1].x) / 2, y: (p[n].y + p[n + 1].y) / 2)
                    let from = line.currentPoint, c = p[n]
                    line.curve(to: to, controlPoint1: CGPoint(x: from.x + (c.x - from.x) * 2 / 3, y: from.y + (c.y - from.y) * 2 / 3),
                               controlPoint2: CGPoint(x: to.x + (c.x - to.x) * 2 / 3, y: to.y + (c.y - to.y) * 2 / 3))
                }
            } else {
                p.dropFirst().forEach { line.line(to: $0) }
            }
            if shape.kind == "arrow" {
                let a = atan2(p[1].y - p[0].y, p[1].x - p[0].x), size = max(14, 32 * s)
                for turn in [2.6, -2.6] {
                    line.move(to: p[1])
                    line.line(to: CGPoint(x: p[1].x + cos(a + turn) * size, y: p[1].y + sin(a + turn) * size))
                }
            }
            line.stroke()
        case "text":
            guard at.count == 3 else { continue }
            let font = NSFont.systemFont(ofSize: max(11, min(300, at[2]) * s), weight: .bold)
            words.draw(at: point(at[0], at[1]), withAttributes: [.font: font, .foregroundColor: color])
        case "note":
            guard at.count == 2 else { continue }
            let light = 0.3 * color.redComponent + 0.59 * color.greenComponent + 0.11 * color.blueComponent > 0.55
            let how: [NSAttributedString.Key: Any] = [.font: NSFont.systemFont(ofSize: max(14, 30 * s), weight: .medium),
                                                      .foregroundColor: light ? NSColor.black : NSColor.white]
            // As big as all of its words, so that the card stands still while they are typed on it.
            let size = shape.text.boundingRect(with: CGSize(width: max(200, 420 * s), height: 4000), options: .usesLineFragmentOrigin, attributes: how).size
            let r = CGRect(origin: point(at[0], at[1]), size: CGSize(width: ceil(size.width) + 24, height: ceil(size.height) + 18))
            NSBezierPath(roundedRect: r, xRadius: 10, yRadius: 10).fill()
            words.draw(with: r.insetBy(dx: 12, dy: 9), options: .usesLineFragmentOrigin, attributes: how)
        default: continue
        }
    }
}

/// The drawing alone, on nothing, as a PNG.
func picture(of shapes: [Mark]) -> Data? {
    guard let bitmap = NSBitmapImageRep(bitmapDataPlanes: nil, pixelsWide: 1200, pixelsHigh: 1200, bitsPerSample: 8, samplesPerPixel: 4,
                                        hasAlpha: true, isPlanar: false, colorSpaceName: .deviceRGB, bytesPerRow: 0, bitsPerPixel: 0),
          let plain = NSGraphicsContext(bitmapImageRep: bitmap) else { return nil }
    bitmap.size = CGSize(width: 600, height: 600)
    NSGraphicsContext.saveGraphicsState()
    defer { NSGraphicsContext.restoreGraphicsState() }
    plain.cgContext.translateBy(x: 0, y: 1200)
    plain.cgContext.scaleBy(x: 1, y: -1)
    NSGraphicsContext.current = NSGraphicsContext(cgContext: plain.cgContext, flipped: true)
    render(shapes, in: CGRect(x: 0, y: 0, width: 1200, height: 1200))
    return bitmap.representation(using: .png, properties: [:])
}

final class Sketch: NSView {
    var shapes: [Mark] = [], area = CGRect.zero, shown = 1.0
    override var isFlipped: Bool { true }
    override func draw(_ dirty: NSRect) { render(shapes, in: area, shown: shown) }
}

final class Closer: NSObject {
    @objc func close() { wipe() }
}
let closer = Closer()
var sheet: NSPanel?, cross: NSPanel?, drawing: Timer?

func layer(_ frame: CGRect, clicks: Bool) -> NSPanel {
    let p = NSPanel(contentRect: frame, styleMask: [.borderless, .nonactivatingPanel], backing: .buffered, defer: false)
    p.level = .screenSaver
    p.isOpaque = false
    p.backgroundColor = .clear
    p.hasShadow = false
    p.hidesOnDeactivate = false
    p.ignoresMouseEvents = !clicks
    p.sharingType = .none
    p.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary, .stationary, .ignoresCycle]
    return p
}

func wipe() {
    drawing?.invalidate()
    sheet?.orderOut(nil)
    cross?.orderOut(nil)
    (drawing, sheet, cross) = (nil, nil, nil)
}

/// On the main screen, appearing bit by bit unless they asked macOS for less movement.
func sketch(_ shapes: [Mark], in place: CGRect?) {
    let height = CGDisplayBounds(CGMainDisplayID()).height, screen = CGDisplayBounds(CGMainDisplayID())
    let side = height * 0.72
    let area = place ?? CGRect(x: screen.midX - side / 2, y: screen.midY - side / 2, width: side, height: side)
    let before = (sheet?.contentView as? Sketch).map { $0.area == area ? $0.shapes : [] } ?? []
    let same = !before.isEmpty && shapes.count > before.count && Array(shapes.prefix(before.count)) == before
    wipe()
    let view = Sketch(frame: CGRect(origin: .zero, size: screen.size)), p = layer(CGRect(x: 0, y: 0, width: screen.width, height: height), clicks: false)
    (view.shapes, view.area) = (shapes, area)
    view.shown = same ? Double(before.count) / Double(shapes.count) : 0  // only what is new appears
    p.contentView = view
    p.orderFrontRegardless()
    sheet = p
    let corner = CGPoint(x: max(4, area.minX - 14), y: min(height - 28, height - area.minY - 10))
    let c = layer(CGRect(x: corner.x, y: corner.y, width: 24, height: 24), clicks: true)
    let button = NSButton(title: "✕", target: closer, action: #selector(Closer.close))
    button.isBordered = false
    button.wantsLayer = true
    button.layer?.backgroundColor = NSColor.black.withAlphaComponent(0.8).cgColor
    button.layer?.cornerRadius = 12
    button.contentTintColor = .white
    button.toolTip = "Clear the drawing"
    c.contentView = button
    c.orderFrontRegardless()
    cross = c
    if NSWorkspace.shared.accessibilityDisplayShouldReduceMotion { view.shown = 1; return }
    let from = view.shown, letters = shapes.map(\.text.count).reduce(0, +)
    let seconds = min(2.5, 0.5 + 0.06 * Double(shapes.count) + 0.012 * Double(letters)), start = now()
    drawing = Timer.scheduledTimer(withTimeInterval: 1 / 30, repeats: true) { timer in
        view.shown = min(1, from + (1 - from) * (now() - start) / seconds)
        view.needsDisplay = true
        if view.shown >= 1 { timer.invalidate() }
    }
}

/// Where item n of the last read is, or a place in the last picture.
func circled(_ message: Message, in path: String) -> String {
    var place: CGRect?
    if let n = message.n, lastRead.app == path, lastRead.items.indices.contains(n - 1) {
        let e = lastRead.items[n - 1]
        place = rectangle(attribute(e, "AXPosition"), attribute(e, "AXSize"))
    } else if let x = message.x, let y = message.y, (0...1000).contains(x), (0...1000).contains(y), let last = lastShot, last.app == path {
        place = CGRect(x: last.area.minX + last.area.width * CGFloat(x) / 1000 - 22,
                       y: last.area.minY + last.area.height * CGFloat(y) / 1000 - 22, width: 44, height: 44)
    }
    guard let place, place.width > 1 else { return "gone" }
    DispatchQueue.main.sync { ring(place, message.text ?? "", message.seconds ?? 8) }
    return "ok"
}

func missing() -> String {
    var out: [String] = []
    if !AXIsProcessTrusted() { out.append("Accessibility") }
    if !CGPreflightScreenCaptureAccess() { out.append("Screen Recording") }
    return "[" + out.map { "\"\($0)\"" }.joined(separator: ",") + "]"
}

func operate(_ message: Message, in path: String) -> String {
    if message.state == "shot" { return shot(path) }
    if message.state == "ring" { return circled(message, in: path) }
    if ["under", "at", "drag", "scroll"].contains(message.state) { return point(message, in: path) }
    if message.state == "read" { return read(path) }
    guard let target = running(path) else { return "away" }
    if message.state == "menu" {
        let app = AXUIElementCreateApplication(target.processIdentifier)
        let item = readMenus(app, until: now() + 1.3).first { $0.path == message.text }
        return item.map { perform($0.element) } ?? "gone"
    }
    guard lastRead.app == path, let n = message.n, lastRead.items.indices.contains(n - 1) else { return "gone" }
    let element = lastRead.items[n - 1]
    if message.state == "set" { return set(element, to: message.text ?? "", in: path) }
    return click(element, count: message.count ?? 1, in: path)
}

AXUIElementSetMessagingTimeout(AXUIElementCreateSystemWide(), 0.2)  // for every element
let app = NSApplication.shared
app.setActivationPolicy(.accessory)
let model = Model(), panel = Panel(model)
var shown = 0

/// The screen with a notch; without one (lid closed, older Mac) the box drops from the top of the main screen.
func place() {
    let screen = NSScreen.screens.first { $0.safeAreaInsets.top > 0 } ?? NSScreen.main ?? NSScreen.screens[0]
    let f = screen.frame
    if let left = screen.auxiliaryTopLeftArea, let right = screen.auxiliaryTopRightArea {
        model.notch = CGSize(width: f.width - left.width - right.width, height: screen.safeAreaInsets.top)
    } else {
        model.notch = CGSize(width: 190, height: 6)
    }
    let size = CGSize(width: 520, height: 300)  // room for the box, its shadow and its bounce
    panel.setFrame(CGRect(x: f.midX - size.width / 2, y: f.maxY - size.height, width: size.width, height: size.height),
                   display: true)
}

func show(_ message: Message) {
    if message.state == "front" { return say(NSWorkspace.shared.frontmostApplication?.bundleURL?.path ?? "") }
    if message.state == "missing" { return say(missing()) }
    if message.state == "lips" { return model.lips = Array(model.lips.dropFirst()) + [CGFloat(min(100, max(0, message.n ?? 0))) / 100] }
    if message.state == "drawn" { return say(sheet == nil ? "no" : "yes") }
    if message.state == "wipe" { wipe(); return say("ok") }
    if message.state == "draw" {
        let over = message.text ?? ""
        return axQueue.async {  // that is where the last shot is kept
            let last = over.isEmpty ? nil : lastShot.flatMap { s in s.app == over && onScreen().contains { $0.id == s.id && $0.frame == s.frame } ? s.area : nil }
            if !over.isEmpty, last == nil { return say("gone") }
            DispatchQueue.main.async { sketch(message.shapes ?? [], in: last); say("ok") }
        }
    }
    if let app = message.app {
        if ["read", "menu", "click", "set", "shot", "under", "at", "drag", "scroll", "ring"].contains(message.state) {
            return axQueue.async { say(operate(message, in: app)) }
        }
        return act(message, in: app)
    }
    if message.state == "type" {
        return DispatchQueue.main.asyncAfter(deadline: .now() + 0.05) { type(message.text ?? "") }
    }
    if let strokes = message.strokes {
        // The question, if there was one, has just closed: give the keyboard a moment to go back to the user's app.
        return DispatchQueue.main.asyncAfter(deadline: .now() + 0.05) {
            if message.state == "media" { strokes.forEach { pressMedia($0[0]) } } else { pressInFront(strokes) }
        }
    }
    shown += 1
    let this = shown, asking = ["ask", "compose"].contains(message.state), wasAsking = panel.isKeyWindow
    let still = NSWorkspace.shared.accessibilityDisplayShouldReduceMotion
    if message.state == "hide" {
        withAnimation(still ? nil : .easeIn(duration: 0.18)) { model.open = false }
        if wasAsking { panel.orderOut(nil) }  // the keyboard goes back at once
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.25) { if shown == this { panel.orderOut(nil) } }
        return
    }
    if !model.open { place() }
    panel.ignoresMouseEvents = !asking
    if wasAsking && !asking { panel.orderOut(nil) }
    if message.state == "compose" { model.words = message.text ?? "" }
    if message.state == "go" { model.lips = Model.still }
    let all = [message.title ?? "", message.text ?? ""].filter { !$0.isEmpty }.joined(separator: ". ")
    if message != model.message || !model.open {  // the box never takes the focus just to be read out
        let urgent: NSAccessibilityPriorityLevel = asking || message.state == "error" ? .high : .medium
        NSAccessibility.post(element: panel, notification: .announcementRequested,
                             userInfo: [.announcement: all, .priority: urgent.rawValue])
    }
    withAnimation(still ? nil : .spring(response: 0.32, dampingFraction: 0.8)) {
        model.message = message
        model.open = true
    }
    if asking {  // it takes clicks now, also where it is see-through: so no lower than the box
        let height = NSHostingView(rootView: Content(model: model)).fittingSize.height + 12, top = panel.frame.maxY
        panel.setFrame(CGRect(x: panel.frame.minX, y: top - height, width: panel.frame.width, height: height), display: true)
        panel.makeKeyAndOrderFront(nil)
    } else { panel.orderFrontRegardless() }
    if ["done", "stop", "error"].contains(message.state) {
        let reading = min(12, Double(all.count) / 14)  // an answer has to be read
        DispatchQueue.main.asyncAfter(deadline: .now() + max(message.state == "error" ? 4 : 3, reading)) {
            if shown == this { show(Message(state: "hide")) }
        }
    }
}

// Only once it has started: a box shown earlier makes this the app in front, and it stays so.
let started = DispatchSemaphore(value: 0)
let starting = NotificationCenter.default.addObserver(forName: NSApplication.didFinishLaunchingNotification, object: app,
                                                      queue: nil) { _ in started.signal() }
Thread.detachNewThread {
    started.wait()
    while let line = readLine() {
        guard let message = try? JSONDecoder().decode(Message.self, from: Data(line.utf8)) else { continue }
        DispatchQueue.main.async { show(message) }
    }
    DispatchQueue.main.sync { giveBack?() }
    exit(0)  // Silent Dive is gone
}
app.run()
