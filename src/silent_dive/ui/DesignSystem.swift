// What the overlay shows, apart from how it looks (QuietInk.swift).
import AppKit
import SwiftUI

/// Places from 0 to 1000 (sketch.py).
struct Mark: Decodable, Equatable {
    var kind: String
    var color: Int
    var at: [Double]
    var text: String
}

struct Message: Decodable, Equatable {
    var state: String  // wait, go, lost, think, act, ask, compose, done, stop, error, hide, bubble_status
    var title: String?
    var text: String?
    var note: String?
    var strokes: [[Int]]?
    var app: String?
    var n: Int?
    var count: Int?
    var paste: Bool?
    var x, y, x2, y2, dy: Int?
    var seconds: Double?
    var shapes: [Mark]?
    var path: [Double]?
}

func hexColor(_ hex: UInt32, alpha: Double = 1.0) -> Color {
    Color(
        .sRGB,
        red: Double((hex >> 16) & 0xFF) / 255.0,
        green: Double((hex >> 8) & 0xFF) / 255.0,
        blue: Double(hex & 0xFF) / 255.0,
        opacity: alpha
    )
}

enum AccessibilityDisplay {
    static var reduceMotion: Bool { NSWorkspace.shared.accessibilityDisplayShouldReduceMotion }
    static var increaseContrast: Bool { NSWorkspace.shared.accessibilityDisplayShouldIncreaseContrast }
}

final class Model: ObservableObject {
    @Published var message = Message(state: "hide")
    @Published var open = false
    @Published var listeningInPrompt = false
    @Published var promptStatus = ""
    @Published var hovered = false
    @Published var words = ""  // Typed request or reply so far
    @Published var lips = Model.still
    @Published var hasKeys = true  // True while the overlay owns keyboard focus
    static let still = [CGFloat](repeating: 0, count: 18)
    var notch = CGSize(width: 190, height: 32)
    var dismiss: (() -> Void)?
    var onHoverChange: ((Bool) -> Void)?
    var onAnswer: ((String) -> Void)?

    var isInteractivePrompt: Bool {
        ["ask", "compose"].contains(message.state)
    }

    var isQuestionCompose: Bool {
        guard message.state == "compose" else { return false }
        let t = (message.title ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
        return !(message.note ?? "").isEmpty || t.hasSuffix("?")
    }

    var isReadyNotice: Bool {
        message.state == "done" && (message.title ?? "").trimmingCharacters(in: .whitespacesAndNewlines).hasPrefix("Ready")
    }

    var isRichCard: Bool {
        switch message.state {
        case "ask", "error": return true
        case "compose": return true
        case "done": return !isReadyNotice && !(message.title ?? "").trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        default: return false
        }
    }

    var isDryRun: Bool {
        let t = message.title ?? ""
        return t.hasPrefix("Dry run.") || t.hasPrefix("Ready. Dry run:")
    }

    /// Without its leading "Dry run. ", which the card says beside it.
    var cleanTitle: String {
        let raw = message.title ?? ""
        if raw.hasPrefix("Dry run. ") {
            return String(raw.dropFirst("Dry run. ".count))
        }
        return raw
    }

    /// The typed words, or a no when there are none.
    func send() {
        let line = words.split(whereSeparator: \.isWhitespace).joined(separator: " ")
        answer(line.isEmpty ? "no" : "typed " + line.prefix(500))
    }

    func answer(_ text: String) {
        guard open, ["ask", "compose"].contains(message.state) else { return }
        message.state = "think"
        listeningInPrompt = false
        promptStatus = ""
        hovered = false
        if let onAnswer {
            onAnswer(text)
        } else {
            say(text)
        }
    }
}

/// Whether the pointer is over something, and the like. Not @State: that needs all of Xcode to build. Use it with @StateObject.
final class Flag: ObservableObject { @Published var on = false }

/// It wraps, so that a long request stays readable; Return still sends.
struct SharedComposeField: View {
    @ObservedObject var model: Model
    let placeholder: String
    let size: CGFloat
    let ink: Color, hint: Color, tint: Color
    let scheme: ColorScheme
    @FocusState private var typing: Bool

    var body: some View {
        VStack(alignment: .leading, spacing: 3) {
            // Words that were there already hide the placeholder, but not what to do with them.
            if !(model.message.text ?? "").isEmpty { Text(verbatim: placeholder).font(.system(size: 11.5)).foregroundStyle(hint) }
            ZStack(alignment: .topLeading) {
                // Not TextField's own placeholder: that one is cut, not wrapped.
                if model.words.isEmpty {
                    Text(verbatim: placeholder).font(.system(size: size)).foregroundStyle(hint).allowsHitTesting(false)
                }
                field
            }
        }
        .fixedSize(horizontal: false, vertical: true)
        .frame(maxWidth: .infinity, alignment: .leading)
        .accessibilityElement(children: .contain)
    }

    private var field: some View {
        TextField("", text: $model.words, axis: .vertical)
            .lineLimit(1...8)
            .textFieldStyle(.plain)
            .font(.system(size: size))
            .foregroundStyle(ink)
            .tint(tint)
            .colorScheme(scheme)
            .focused($typing)
            .onAppear { DispatchQueue.main.async { typing = true } }
            .onSubmit { model.send() }
            .onExitCommand { model.answer("no") }
            .accessibilityLabel(Text(verbatim: placeholder))
    }
}

/// Quadratic Bezier flight arcing smoothly toward each real click/drag target (Quartz top-left coordinates).
struct DiveFlight {
    let start: CGPoint, control: CGPoint, end: CGPoint, duration: Double, startTime: Double

    static func plan(from s: CGPoint, to t: CGPoint, at time: Double, duration given: Double? = nil) -> DiveFlight {
        let dx = t.x - s.x, dy = t.y - s.y, d = max(0.001, hypot(dx, dy))
        let mid = CGPoint(x: (s.x + t.x) / 2, y: (s.y + t.y) / 2)
        var n = CGPoint(x: -dy / d, y: dx / d)
        if n.y > 0 || (n.y == 0 && n.x > 0) { n = CGPoint(x: -n.x, y: -n.y) }
        let lift = min(d * 0.16, 72)
        let c = CGPoint(x: mid.x + n.x * lift, y: mid.y + n.y * lift)
        let dur = given ?? min(max(Double(d) / 1550, 0.14), 0.28)
        return DiveFlight(start: s, control: c, end: t, duration: dur, startTime: time)
    }

    static func ease(_ u: Double) -> Double {
        // Critically smooth cubic ease-out-heavy deceleration (Emil Kowalski principle: responsive start, settled landing).
        1 - pow(1 - u, 3)
    }

    func progress(at t: Double) -> Double {
        duration <= 0 ? 1 : min(max((t - startTime) / duration, 0), 1)
    }

    func finished(at t: Double) -> Bool {
        t >= startTime + duration
    }

    func point(_ e: Double) -> CGPoint {
        let a = (1 - e) * (1 - e), b = 2 * (1 - e) * e, c = e * e
        return CGPoint(x: a * start.x + b * control.x + c * end.x, y: a * start.y + b * control.y + c * end.y)
    }

    func pose(at t: Double) -> (point: CGPoint, scale: Double) {
        let u = progress(at: t)
        return (point(Self.ease(u)), 1 + 0.06 * sin(.pi * u))
    }
}

final class CompanionModel: ObservableObject {
    @Published var dropVisible = false
    @Published var tip = CGPoint.zero
    @Published var scale: CGFloat = 1
    @Published var ripple: (point: CGPoint, time: Double)?
    @Published var pillText = ""
    @Published var time: Double = 0

    var flight: DiveFlight?
    var hideAt: Double = 0
    private var timer: Timer?
    private weak var hostPanel: NSPanel?

    func attach(_ panel: NSPanel) { hostPanel = panel }

    func setAura(_ state: String, detail: String = "") {
        let active = ["go", "think", "act", "ask"].contains(state)
        if !detail.isEmpty && ["think", "act"].contains(state) {
            pillText = String(detail.prefix(32))
        } else if !active {
            pillText = ""
            if dropVisible { hideAt = min(hideAt, CACurrentMediaTime() + 0.45) }
        }
        // Only run the 60fps companion loop when there is actual pointer/ripple activity — calm by default, zero wasted energy.
        if dropVisible || ripple != nil {
            ensureRunning()
        } else {
            tick()
        }
    }

    func fly(from start: CGPoint, to end: CGPoint, duration: Double?, click: Bool) {
        let t = CACurrentMediaTime()
        let reduce = AccessibilityDisplay.reduceMotion
        let origin = dropVisible ? tip : start
        if reduce || hypot(end.x - origin.x, end.y - origin.y) < 3 {
            flight = nil
            tip = end
            scale = 1
        } else {
            flight = DiveFlight.plan(from: origin, to: end, at: t, duration: duration)
            tip = origin
        }
        if click { ripple = (end, t) }
        dropVisible = true
        hideAt = t + 2.2
        ensureRunning()
    }

    private func ensureRunning() {
        let bounds = CGDisplayBounds(CGMainDisplayID())
        if let p = hostPanel {
            if p.frame != bounds { p.setFrame(bounds, display: false) }
            if !p.isVisible { p.orderFrontRegardless() }
        }
        if timer == nil {
            let t = Timer(timeInterval: 1.0 / 60.0, repeats: true) { [weak self] _ in self?.tick() }
            RunLoop.main.add(t, forMode: .common)
            timer = t
        }
        tick()
    }

    func tick() {
        let t = CACurrentMediaTime()
        time = t
        if let f = flight {
            let pose = f.pose(at: t)
            tip = pose.point
            scale = CGFloat(pose.scale)
            if f.finished(at: t) {
                flight = nil
                tip = f.end
                scale = 1
            }
        }
        if let r = ripple, t - r.time > 0.46 { ripple = nil }
        if dropVisible && t >= hideAt && flight == nil {
            dropVisible = false
        }
        if !dropVisible && ripple == nil {
            timer?.invalidate()
            timer = nil
            hostPanel?.orderOut(nil)
        }
    }
}

struct OverlayStageRoot: View {
    @ObservedObject var model: Model

    var body: some View {
        let reduce = AccessibilityDisplay.reduceMotion
        let transition: AnyTransition = reduce
            ? .opacity
            : .asymmetric(
                insertion: .scale(scale: 0.96, anchor: .top).combined(with: .opacity),
                removal: .opacity
            )
        VStack(spacing: 0) {
            if model.open {
                OverlayView(model: model)
                    .transition(transition)
            }
            Spacer(minLength: 0)
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .top)
    }
}
