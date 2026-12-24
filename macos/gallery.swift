// Draws every state of the overlay to PNG, without a camera or a session. gallery.sh builds and runs it.
import AppKit
import SwiftUI

func say(_ text: String) {}  // panel.swift's, which the answer buttons use

let out = URL(fileURLWithPath: CommandLine.arguments[1])
let dark = ProcessInfo.processInfo.environment["DARK"] == "1"
let stage = CGSize(width: 640, height: 560), bar: CGFloat = 32
let lips: [CGFloat] = [0.05, 0.1, 0.3, 0.55, 0.4, 0.2, 0.35, 0.7, 0.9, 0.65, 0.3, 0.15, 0.45, 0.8, 0.6, 0.35, 0.5, 0.75]
let long = "The three flights I compared leave Friday morning. Delta is $212 and lands at 11:40, United is $189 with a stop in Denver, "
    + "and Southwest is $204 nonstop with two free bags. Southwest is the best value if you check a bag. "
    + "United is cheapest on paper, but the stop adds two hours and a bag costs $40 each way, so it ends up dearer. "
    + "Delta is the one to take if you must be there before noon. I left all three open in tabs, in that order, so you can book the one you want."

struct Shot { let name: String; let message: Message; var words = "", listening = false, status = "" }
func m(_ state: String, _ title: String, _ text: String = "", note: String? = nil) -> Message {
    Message(state: state, title: title, text: text, note: note)
}
let shots = [
    Shot(name: "01-wait", message: m("wait", "Getting ready", "This takes about a minute")),
    Shot(name: "02-ready", message: m("done", "Ready", "Try it: hold right ⌥, mouth “what time is it”, let go.\nTap right ⌥ to type, such as “help”")),
    Shot(name: "03-go", message: m("go", "Listening", "Let go when you are done")),
    Shot(name: "04-lost", message: m("lost", "I can't see your mouth", "Face the camera, in the middle, in good light")),
    Shot(name: "05-think", message: m("think", "Reply to Sam that I'm running ten minutes late", "Planning")),
    Shot(name: "06-act", message: m("act", "Open Mail and reply to Sam", "Clicking Reply")),
    Shot(name: "07-act-dry", message: m("act", "Dry run. Open Mail and reply to Sam", "Clicking Reply")),
    Shot(name: "08-ask", message: m("ask", "Send “Running ten minutes late, sorry!” to Sam Rivera?", "Understood: tell Sam I'm late")),
    Shot(name: "09-ask-listening", message: m("ask", "Move 14 files to the Trash?", "Understood: clean up my downloads"), listening: true, status: "Listening… let go when done"),
    Shot(name: "10-compose", message: m("compose", "Type a request, such as “what time is it”", note: "")),
    Shot(name: "11-compose-typed", message: m("compose", "Put it right, or type something else", "add lunch with Priya on Thursday at noon", note: ""), words: "add lunch with Priya on Thursday at noon"),
    Shot(name: "12-question", message: m("compose", "Which Alex do you mean?", note: "Alex Chen or Alex Romero")),
    Shot(name: "13-done", message: m("done", "Added “Lunch with Priya” to Thursday at 12:00", "Understood: lunch with Priya Thursday noon")),
    Shot(name: "14-done-long", message: m("done", long, "Understood: compare flights to Austin")),
    Shot(name: "15-error", message: m("error", "I did not get that", "It looked like “open the males”. Hold right ⌥ to say it again, or tap it to type")),
    Shot(name: "16-stop", message: m("stop", "Cancelled", "Tap right ⌥ to type it instead")),
    Shot(name: "18-done-huge", message: m("done", long + "\n\n" + long + "\n\n" + long, "Understood: compare flights to Austin")),
    Shot(name: "19-ask-huge", message: m("ask", "Send “" + long + " " + long + "” to Sam Rivera?", "Understood: tell Sam about the flights")),
    Shot(name: "20-compose-long", message: m("compose", "Type a request", note: ""), words: String(long.prefix(230))),
]

/// Top of a Mac's screen: wallpaper, menu bar, notch and, on the right half, a white page. The hardest backgrounds for legibility.
struct Desk<Overlay: View>: View {
    let overlay: Overlay
    var body: some View {
        ZStack(alignment: .top) {
            Image(nsImage: NSImage(contentsOfFile: "/System/Library/Desktop Pictures/\(dark ? "iMac Purple" : "iMac Blue").heic") ?? NSImage())
                .resizable().scaledToFill().frame(width: stage.width, height: stage.height).clipped()
            HStack(spacing: 0) {
                Color.clear
                VStack(alignment: .leading, spacing: 10) {
                    ForEach(0..<14, id: \.self) { i in
                        RoundedRectangle(cornerRadius: 2).fill((dark ? Color.white : .black).opacity(i % 5 == 0 ? 0.7 : 0.25)).frame(width: i % 3 == 0 ? 210 : 260, height: 8)
                    }
                }.padding(24).frame(width: stage.width / 2, height: stage.height - bar - 24, alignment: .topLeading).background(dark ? hexColor(0x1B1B1D) : .white)
            }.padding(.top, bar + 12)
            Color.black.opacity(0.18).frame(height: bar)
            UnevenRoundedRectangle(bottomLeadingRadius: 9, bottomTrailingRadius: 9).fill(.black).frame(width: 190, height: bar)
            overlay
        }
        .frame(width: stage.width, height: stage.height)
        .clipped()
    }
}

let app = NSApplication.shared
app.setActivationPolicy(.accessory)
app.appearance = NSAppearance(named: dark ? .darkAqua : .aqua)
// macOS takes no picture of a window that is wholly off the screen: one point of it stays on, at the bottom left.
let corner = NSScreen.screens[0].frame.origin
let window = NSWindow(contentRect: CGRect(origin: CGPoint(x: corner.x - stage.width + 1, y: corner.y - stage.height + 1), size: stage), styleMask: .borderless, backing: .buffered, defer: false)
window.isReleasedWhenClosed = false

func draw(_ name: String, _ view: some View) {
    window.contentView = NSHostingView(rootView: Desk(overlay: view))
    window.orderFrontRegardless()
    RunLoop.main.run(until: Date().addingTimeInterval(0.45))
    let shot = Process()
    shot.executableURL = URL(fileURLWithPath: "/usr/sbin/screencapture")
    shot.arguments = ["-x", "-o", "-l", "\(window.windowNumber)", out.appendingPathComponent("\(name).png").path]
    try! shot.run()
    shot.waitUntilExit()
    guard shot.terminationStatus == 0 else { print("No picture of \(name): does the terminal have Screen Recording?"); exit(1) }
}

/// Where panel.swift's placeOverlay puts it.
let top = bar + 2
for shot in shots {
    let model = Model()
    (model.message, model.open, model.words) = (shot.message, true, shot.words)
    (model.listeningInPrompt, model.promptStatus) = (shot.listening, shot.status)
    if shot.listening || shot.message.state == "go" { model.lips = lips }
    model.notch = CGSize(width: 190, height: bar)
    let fit = NSHostingView(rootView: OverlayView(model: model)).fittingSize
    if fit.height + 8 > 540 || fit.width > stage.width { print("\(shot.name): \(fit) does not fit the panel") }
    draw(shot.name, OverlayView(model: model).padding(.top, top))
}
let pointer = CompanionModel()
(pointer.dropVisible, pointer.tip, pointer.pillText) = (true, CGPoint(x: 150, y: 260), "Clicking Reply")
(pointer.time, pointer.ripple) = (100.15, (CGPoint(x: 150, y: 260), 100))
draw("17-pointer", ZStack {
    RingView(text: "Reply", size: CGSize(width: 120, height: 34), below: true)
        .frame(width: 340, height: 34 + 90).position(x: 480, y: 160)  // the size of ring()'s window
    CompanionView(c: pointer, size: stage)
})
do {  // else this tone hides the one in QuietInk.swift
    let tone: (UInt32, UInt32) -> Color = { hexColor(dark ? $1 : $0) }
    let pens = DoodlePens(ink: tone(0x18181A, 0xF3F3EF), paper: tone(0xFAFAF8, 0x1E1E1C), ochre: tone(0xA8660A, 0xE5A443),
                          sage: tone(0x1F7A55, 0x74CBA1), rose: tone(0xB4233F, 0xF58A98))
    draw("21-doodles", LazyVGrid(columns: Array(repeating: GridItem(.fixed(118)), count: 5), spacing: 14) {
        ForEach(Doodle.allCases, id: \.self) { doodle in
            VStack(spacing: 5) {
                HStack(alignment: .bottom, spacing: 6) {
                    DoodleIcon(doodle: doodle, pens: pens).frame(width: 72, height: 72)
                    DoodleIcon(doodle: doodle, pens: pens).frame(width: 34, height: 34)
                }
                Text(doodle.rawValue).font(.system(size: 11)).foregroundStyle(pens.ink)
            }
        }
    }.frame(width: stage.width, height: stage.height).background(pens.paper))
}
