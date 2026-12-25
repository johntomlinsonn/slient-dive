// Quiet Ink, how the overlay looks: a sheet of paper, one drawing at the left and one column of type.
import AppKit
import SwiftUI

/// One colour for the system's light mode and one for its dark mode, changing with it.
func tone(_ light: UInt32, _ dark: UInt32) -> Color {
    Color(nsColor: NSColor(name: nil) { look in
        NSColor(hexColor(look.bestMatch(from: [.aqua, .darkAqua]) == .darkAqua ? dark : light))
    })
}

enum Paper {
    static let surface = tone(0xFAFAF8, 0x1E1E1C)
    static let elevated = tone(0xFFFFFF, 0x252522)
    static let well = tone(0xF1F0EB, 0x292926)
    static let ink = tone(0x18181A, 0xF3F3EF)
    static let secondary = tone(0x52525B, 0xBDBDB6)
    static let hint = tone(0x64646B, 0xA3A39C)
    static let ochre = tone(0xA8660A, 0xE5A443)
    static let sage = tone(0x1F7A55, 0x74CBA1)
    static let rose = tone(0xB4233F, 0xF58A98)
    static var edge: Color { ink.opacity(AccessibilityDisplay.increaseContrast ? 0.4 : 0.14) }
    static let pens = DoodlePens(ink: ink, paper: surface, ochre: ochre, sage: sage, rose: rose)
}

private let rail: CGFloat = 46

extension View {
    func paper<S: InsettableShape>(_ shape: S) -> some View {
        background(shape.fill(Paper.surface))
            .overlay(shape.strokeBorder(Paper.edge, lineWidth: 0.75))
            .shadow(color: .black.opacity(0.22), radius: 16, y: 8)
            .shadow(color: .black.opacity(0.10), radius: 3, y: 1)
    }
}

/// Offers its child at most `cap` points of height, whatever the panel offers, so ViewThatFits can choose.
private struct Capped: Layout {
    let cap: CGFloat
    func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize {
        subviews[0].sizeThatFits(ProposedViewSize(width: proposal.width, height: cap))
    }
    func placeSubviews(in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) {
        subviews[0].place(at: bounds.origin, proposal: ProposedViewSize(bounds.size))
    }
}

/// The lips as one hairline: flat when still.
private struct Trace: View {
    let lips: [CGFloat]

    var body: some View {
        let mean = lips.reduce(0, +) / CGFloat(max(lips.count, 1))
        let samples = AccessibilityDisplay.reduceMotion ? lips.map { _ in mean } : lips
        Canvas { context, size in
            let mid = size.height / 2
            let step = size.width / CGFloat(samples.count + 1)
            var points = [CGPoint(x: 0, y: mid)]
            for (i, sample) in samples.enumerated() {
                let envelope = sin(.pi * CGFloat(i + 1) / CGFloat(samples.count + 1))
                let swing = min(max(sample, 0), 1) * envelope * (mid - 1) * (i % 2 == 0 ? -1 : 1)
                points.append(CGPoint(x: step * CGFloat(i + 1), y: mid + swing))
            }
            points.append(CGPoint(x: size.width, y: mid))
            var path = Path()
            path.move(to: points[0])
            for i in 1..<points.count {
                let a = points[i - 1], b = points[i], x = (a.x + b.x) / 2
                path.addCurve(to: b, control1: CGPoint(x: x, y: a.y), control2: CGPoint(x: x, y: b.y))
            }
            context.stroke(path, with: .color(Paper.ink), style: StrokeStyle(lineWidth: 1.5, lineCap: .round))
        }
        .frame(width: 64, height: 22)
        .accessibilityLabel("Lip movement")
    }
}

struct InkButton: View {
    let title: String
    var key: String = ""
    let solid: Bool
    var disabled: Bool = false
    let action: () -> Void
    @StateObject private var hovering = Flag()

    var body: some View {
        let shape = RoundedRectangle(cornerRadius: 7, style: .continuous)
        Button(action: action) {
            HStack(spacing: 8) {
                Text(verbatim: title).font(.system(size: 13, weight: .semibold))
                if !key.isEmpty {
                    Text(verbatim: key).font(.system(size: 11, weight: .medium)).opacity(0.75)
                }
            }
            .foregroundStyle(solid ? Paper.surface : Paper.ink)
            .padding(.horizontal, 14)
            .frame(height: 30)
            .background(shape.fill(solid ? Paper.ink.opacity(hovering.on && !disabled ? 0.84 : 1) : Paper.ink.opacity(hovering.on && !disabled ? 0.08 : 0)))
            .overlay(shape.strokeBorder(solid ? .clear : Paper.edge, lineWidth: 0.75))
            .contentShape(shape)
            .opacity(disabled ? 0.45 : 1)
        }
        .buttonStyle(.plain)
        .disabled(disabled)
        .onHover { hovering.on = $0 }
        .accessibilityLabel(title)
    }
}

struct OverlayView: View {
    @ObservedObject var model: Model
    @StateObject private var closeHovering = Flag()
    @Environment(\.colorScheme) private var scheme

    private var doodle: Doodle {
        switch model.message.state {
        case "wait": .starting
        case "go": .listening
        case "lost": .lost
        case "think": .thinking
        case "act": .acting
        case "ask": .confirm
        case "compose": model.isQuestionCompose ? .question : .typing
        case "error": .unsure
        case "stop": .stopped
        default: model.isReadyNotice ? .ready : .done
        }
    }

    var body: some View {
        let m = model.message
        let shape = RoundedRectangle(cornerRadius: 14, style: .continuous)

        HStack(alignment: .top, spacing: 0) {
            DoodleIcon(doodle: doodle, pens: Paper.pens)
                .frame(width: 34, height: 34)
                .frame(width: rail, alignment: .leading)
                .accessibilityHidden(true)
            VStack(alignment: .leading, spacing: 0) {
                switch m.state {
                case "ask": ask
                case "compose": compose
                case "error": report
                case "done" where model.isRichCard: report
                default: strip
                }
            }
            .frame(maxWidth: .infinity, minHeight: 34, alignment: .leading)
        }
        .padding(.leading, 16)
        .padding(.trailing, 18)
        .padding(.vertical, model.isRichCard ? 16 : 13)
        .frame(width: 440)
        .overlay(alignment: .leading) {
            if m.state == "ask" || m.state == "lost" {
                Capsule().fill(Paper.ochre).frame(width: 2.5).padding(.vertical, 12).padding(.leading, 6)
            }
        }
        .paper(shape)
        .onHover { hovering in
            model.hovered = hovering
            model.onHoverChange?(hovering)
        }
        .padding(.horizontal, 24)
        .padding(.top, 10)
        .padding(.bottom, 26)
    }

    // MARK: Words

    /// Title and text at whatever length: hugged up to `cap`, scrolled beyond it.
    private func words(size: CGFloat, weight: Font.Weight, cap: CGFloat) -> some View {
        let m = model.message
        let title = model.cleanTitle, text = m.text ?? ""
        let block = VStack(alignment: .leading, spacing: 5) {
            if !title.isEmpty || model.isDryRun {
                (Text(verbatim: title)
                    + Text(verbatim: model.isDryRun ? "  Dry\u{00a0}run" : "")
                        .font(.system(size: 12).italic()).foregroundColor(Paper.hint))
                    .font(.system(size: size, weight: weight))
                    .foregroundStyle(Paper.ink)
                    .lineSpacing(size >= 14 ? 4 : 2)
            }
            if !text.isEmpty {
                Text(verbatim: text)
                    .font(.system(size: 12.5))
                    .foregroundStyle(Paper.secondary)
                    .lineSpacing(2)
            }
        }
        .fixedSize(horizontal: false, vertical: true)
        .frame(maxWidth: .infinity, alignment: .leading)

        return Capped(cap: cap) {
            ViewThatFits(in: .vertical) {
                block
                ScrollView { block.padding(.trailing, 10) }.scrollIndicators(.visible)
            }
        }
    }

    // MARK: Compact strip

    private var strip: some View {
        let state = model.message.state
        return HStack(spacing: 14) {
            words(size: 13.5, weight: .medium, cap: 420)
            if state == "go" {
                Trace(lips: model.lips)
            } else if state == "think" || state == "act" {
                Text(verbatim: "right ⌥ cancels")
                    .font(.system(size: 11))
                    .foregroundStyle(Paper.hint)
                    .fixedSize()
            }
        }
    }

    // MARK: Sheets

    /// Mouth-reply instruction, replaced in place by the live status while listening.
    private func mouthRow(_ instruction: String) -> some View {
        HStack(spacing: 12) {
            if model.listeningInPrompt {
                Trace(lips: model.lips)
                status(model.promptStatus.isEmpty ? "Listening…" : model.promptStatus, Paper.ink)
            } else if !model.promptStatus.isEmpty {
                status(model.promptStatus, Paper.ink)
            } else {
                status(instruction, Paper.hint)
            }
        }
        .frame(maxWidth: .infinity, minHeight: 22, alignment: .leading)
    }

    private func status(_ text: String, _ color: Color) -> some View {
        Text(verbatim: text)
            .font(.system(size: 12))
            .foregroundStyle(color)
            .fixedSize(horizontal: false, vertical: true)
    }

    private var rule: some View {
        Rectangle().fill(Paper.edge).frame(height: 0.75)
    }

    @ViewBuilder private var ask: some View {
        words(size: 15, weight: model.cleanTitle.count > 160 ? .regular : .medium, cap: 260)
        mouthRow("Hold right ⌥ to mouth yes or no").padding(.top, 12)
        rule.padding(.vertical, 10)
        HStack(spacing: 8) {
            Spacer()
            InkButton(title: "Cancel", key: "esc", solid: false) { model.answer("no") }
            InkButton(title: "Confirm", key: "↩", solid: true) { model.answer("yes") }
        }
    }

    @ViewBuilder private var compose: some View {
        let m = model.message
        let title = m.title ?? "", note = m.note ?? ""
        let question = model.isQuestionCompose

        if question {
            Capped(cap: 200) {
                ViewThatFits(in: .vertical) {
                    questionWords(title, note)
                    ScrollView { questionWords(title, note) }.scrollIndicators(.visible)
                }
            }
            .padding(.bottom, 14)
        }
        let listening = model.listeningInPrompt || !model.promptStatus.isEmpty
        let field = VStack(spacing: 6) {
            SharedComposeField(model: model, placeholder: question ? "Type your reply" : title, size: 14,
                               ink: Paper.ink, hint: Paper.hint, tint: Paper.ink, scheme: scheme)
            Rectangle().fill(model.hasKeys ? Paper.ink : Paper.edge).frame(height: 1)
        }
        let keys = status(model.hasKeys ? "↩ send   esc cancel" : "Click to type", Paper.hint)
        if question || listening {
            field
            mouthRow("Hold right ⌥ to mouth a reply").padding(.top, 8)
            keys.frame(maxWidth: .infinity, alignment: .trailing).padding(.top, 6)
        } else {
            // One quick line: the hint sits beside the field.
            HStack(alignment: .firstTextBaseline, spacing: 10) {
                field
                status(model.hasKeys ? "↩  esc" : "Click to type", Paper.hint)
                    .fixedSize()
                    .accessibilityLabel(model.hasKeys ? "Return sends, Escape cancels" : "Click to type")
            }
        }
    }

    private func questionWords(_ title: String, _ note: String) -> some View {
        VStack(alignment: .leading, spacing: 5) {
            Text(verbatim: title).font(.system(size: 15, weight: .medium)).foregroundStyle(Paper.ink)
            if !note.isEmpty {
                Text(verbatim: note).font(.system(size: 12.5)).foregroundStyle(Paper.secondary)
            }
        }
        .lineSpacing(3)
        .fixedSize(horizontal: false, vertical: true)
        .frame(maxWidth: .infinity, alignment: .leading)
    }

    /// Finished answers and errors.
    private var report: some View {
        HStack(alignment: .top, spacing: 8) {
            // A long answer reads as body text; a short result reads as a headline.
            words(size: 14, weight: model.cleanTitle.count > 90 ? .regular : .medium, cap: 300)
            Button { model.dismiss?() } label: {
                Image(systemName: "xmark")
                    .font(.system(size: 10, weight: .semibold))
                    .foregroundStyle(closeHovering.on ? Paper.ink : Paper.hint)
                    .frame(width: 22, height: 22)
                    .background(Circle().fill(Paper.ink.opacity(closeHovering.on ? 0.08 : 0)))
                    .contentShape(Circle())
            }
            .buttonStyle(.plain)
            .onHover { closeHovering.on = $0 }
            .accessibilityLabel("Dismiss")
            .padding(.top, -3)
            .padding(.trailing, -6)
        }
    }
}

// MARK: - Target ring

struct RingView: View {
    let text: String
    let size: CGSize
    let below: Bool

    var body: some View {
        let shape = RoundedRectangle(cornerRadius: min(8, size.height / 2), style: .continuous)
        VStack(spacing: 8) {
            if !below { caption }
            // Paper halo under the ink line, so it shows on dark and on white.
            shape
                .strokeBorder(Paper.surface, lineWidth: 4)
                .overlay(shape.inset(by: 1.25).strokeBorder(Paper.ink, lineWidth: 1.5))
                .shadow(color: .black.opacity(0.3), radius: 4, y: 1)
                .frame(width: size.width, height: size.height)
            if below { caption }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: below ? .top : .bottom)
    }

    @ViewBuilder private var caption: some View {
        if !text.isEmpty {
            Text(verbatim: text)
                .font(.system(size: 12, weight: .medium))
                .foregroundStyle(Paper.ink)
                .multilineTextAlignment(.center)
                .fixedSize(horizontal: false, vertical: true)
                .padding(.horizontal, 10)
                .padding(.vertical, 5)
                .paper(RoundedRectangle(cornerRadius: 7, style: .continuous))
        }
    }
}

// MARK: - Companion pointer

struct CompanionView: View {
    @ObservedObject var c: CompanionModel
    let size: CGSize

    var body: some View {
        ZStack(alignment: .topLeading) {
            Color.clear
            if let r = c.ripple {
                let u = max(0, min(1, (c.time - r.time) / 0.46))
                let d = AccessibilityDisplay.reduceMotion ? 34 : 24 + 24 * (1 - pow(1 - u, 2))
                ZStack {
                    Circle().stroke(Paper.surface.opacity(1 - u), lineWidth: 3)
                    Circle().stroke(Paper.ink.opacity(1 - u), lineWidth: 1.25)
                }
                .frame(width: d, height: d)
                .position(r.point)
            }
            if c.dropVisible {
                // Its fingertip is at the top centre of the drawing.
                DoodleIcon(doodle: .pointer, pens: Paper.pens)
                    .frame(width: 36, height: 36)
                    .shadow(color: .black.opacity(0.3), radius: 3, y: 1)
                    .position(x: c.tip.x, y: c.tip.y + 18)
                if !c.pillText.isEmpty {
                    Text(verbatim: c.pillText)
                        .font(.system(size: 11.5, weight: .medium))
                        .foregroundStyle(Paper.ink)
                        .lineLimit(1)
                        .padding(.horizontal, 9)
                        .padding(.vertical, 4)
                        .paper(RoundedRectangle(cornerRadius: 7, style: .continuous))
                        .fixedSize()
                        .position(x: min(max(96, c.tip.x), size.width - 96), y: min(size.height - 26, c.tip.y + 52))
                }
            }
        }
        .frame(width: size.width, height: size.height)
        .allowsHitTesting(false)
        .accessibilityHidden(true)
    }
}
