// Renders PNG previews of every Quiet Ink app window (popover, startup chooser, all settings tabs, dialog).
import AppKit
import SwiftUI

func say(_ text: String) {}

let out = URL(fileURLWithPath: CommandLine.arguments[1])
let dark = ProcessInfo.processInfo.environment["DARK"] == "1"

let app = NSApplication.shared
app.setActivationPolicy(.accessory)
app.appearance = NSAppearance(named: dark ? .darkAqua : .aqua)

KeychainStore.useMemoryOnly = true
let tmpHome = URL(fileURLWithPath: NSTemporaryDirectory()).appending(path: "sd-gallery-\(UUID().uuidString)")
try? FileManager.default.createDirectory(at: tmpHome, withIntermediateDirectories: true)
let prefs = Preferences(home: tmpHome, defaults: UserDefaults(suiteName: "sd.gallery.\(UUID().uuidString)")!)
prefs.provider = "claude"
prefs.models["claude"] = "sonnet"
prefs.speed = "balanced"
prefs.askLevel = "balanced"
prefs.blockedApps = ["1Password", "Keychain Access"]
prefs.instructions = "Use Apple Mail for email.\nNever post publicly without asking."
prefs.profiles = ["default", "p1", "p2"]
prefs.participant = "p2"
prefs.availability = [
    "off": ProviderAvailability(available: true, badge: "Ready"),
    "claude": ProviderAvailability(available: true, badge: "Installed"),
    "codex": ProviderAvailability(available: true, badge: "Installed"),
    "opencode": ProviderAvailability(available: true, badge: "Installed"),
    "ollama": ProviderAvailability(available: true, badge: "Running locally"),
    "lmstudio": ProviderAvailability(available: false, badge: "Server off"),
    "local": ProviderAvailability(available: true, badge: "Installed"),
    "openrouter": ProviderAvailability(available: false, badge: "API key"),
    "openai": ProviderAvailability(available: true, badge: "Key saved"),
    "anthropic": ProviderAvailability(available: false, badge: "API key"),
]
prefs.permissions = PermissionsSnapshot(accessibility: true, camera: true, screenRecording: false)
prefs.connectionCheck = ConnectionCheck(ok: true, message: "Found `claude` at /opt/homebrew/bin/claude.")

let appState = AppState()
appState.running = true
appState.acting = false
appState.statusText = "Active · Dry run"
appState.devMode = true
let actions = AppActions()

func render(_ name: String, width: CGFloat, height: CGFloat, _ view: some View) {
    let corner = NSScreen.screens[0].frame.origin
    let win = NSWindow(
        contentRect: CGRect(x: corner.x - width + 2, y: corner.y - height + 2, width: width, height: height),
        styleMask: .borderless, backing: .buffered, defer: false
    )
    win.isReleasedWhenClosed = false
    win.contentView = NSHostingView(rootView: view.frame(width: width, height: height))
    win.orderFrontRegardless()
    RunLoop.main.run(until: Date().addingTimeInterval(0.35))
    let shot = Process()
    shot.executableURL = URL(fileURLWithPath: "/usr/sbin/screencapture")
    shot.arguments = ["-x", "-o", "-l", "\(win.windowNumber)", out.appendingPathComponent("\(name).png").path]
    try! shot.run()
    shot.waitUntilExit()
    win.close()
    guard shot.terminationStatus == 0 else {
        print("Failed to capture \(name) (Screen Recording permission may be required)")
        exit(1)
    }
}

render("01-popover", width: 348, height: 360, StatusPopoverView(prefs: prefs, appState: appState, actions: actions))
let setupProvider = SetupNavState()
setupProvider.step = .provider
render("02-startup-provider", width: 600, height: 660, StartupChooserView(prefs: prefs, setupNav: setupProvider, actions: actions))
let setupWeights = SetupNavState()
setupWeights.step = .weights
render("02b-startup-weights", width: 600, height: 660, StartupChooserView(prefs: prefs, setupNav: setupWeights, actions: actions))
for (idx, tab) in SettingsTab.allCases.enumerated() {
    let nav = SettingsNavState()
    nav.tab = tab
    render("0\(idx + 3)-settings-\(tab.rawValue.lowercased().replacingOccurrences(of: " ", with: "-"))",
           width: 720, height: 600,
           SettingsWindowView(prefs: prefs, appState: appState, nav: nav, actions: actions))
}
render("07-confirm-dialog", width: 440, height: 215, QuietDialogView(
    doodle: .confirm,
    title: "Start Silent Dive in dry run?",
    detail: "Using your local repo environment. The camera stays on until you deactivate.\n\nProvider: Claude Code · sonnet",
    accent: Paper.ochre,
    primaryTitle: "Activate",
    secondaryTitle: "Cancel",
    onPrimary: {},
    onSecondary: {}
))
func onboarding(_ name: String, _ state: RecorderState?, replaces: Bool = false, set: (OnboardingModel) -> Void = { _ in }) {
    let model = OnboardingModel(profile: "p2", replaces: replaces, port: 0)
    model.server = state
    set(model)
    let view = OnboardingView(model: model, prefs: prefs, close: {})
    let size = NSHostingView(rootView: view).fittingSize
    render(name, width: size.width, height: size.height, view)
}
onboarding("08-onboarding-recording", RecorderState(at: 2, total: 20, left: 18, phrase: "could you open the settings please", redo: true,
    ready: true, tuning: false, tuned: false, message: "", log: ""), replaces: true)
onboarding("09-onboarding-training", RecorderState(at: 20, total: 20, left: 0, phrase: nil, redo: false,
    ready: true, tuning: true, tuned: false, message: "", log: "", progress: 0.46, eta: 17))
onboarding("10-onboarding-done", RecorderState(at: 20, total: 20, left: 0, phrase: nil, redo: false,
    ready: true, tuning: false, tuned: true, message: "", log: ""))
let tested = RecorderState(at: 20, total: 20, left: 0, phrase: nil, redo: false, ready: true, tuning: false,
    tuned: true, message: "", log: "", test: ["open mail app", "scroll down a page"])
onboarding("11-test", tested) { $0.testing = true; $0.testAt = 1; $0.right = 2; $0.total = 3; $0.lastHeard = "“open male app” · 2 of 3 words" }
onboarding("12-test-result", tested) { $0.testing = true; $0.testAt = 2; $0.right = 5; $0.total = 7 }
try? FileManager.default.removeItem(at: tmpHome)
print("Rendered app gallery to \(out.path)")
