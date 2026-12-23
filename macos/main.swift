import AppKit
import SwiftUI
import ApplicationServices

let providers = ["off", "local", "claude", "codex", "openrouter"]
let labels = ["Known commands only", "Local · oMLX", "Claude Code", "Codex", "OpenRouter"]
let hints = [
    "Runs locally without a planning model. Unrecognized requests are declined.",
    "Requires oMLX and a local model. Your requests stay on this Mac.",
    "Requires the signed-in Claude CLI. Requests, recent history and window content may go to Anthropic.",
    "Requires the signed-in Codex CLI. Requests, recent history and window content may go to OpenAI.",
    "Requests, recent history and window content may go to OpenRouter and its model host. Usage may cost money."
]

final class Preferences: ObservableObject {
    @Published var provider = UserDefaults.standard.string(forKey: "provider") ?? "off" {
        didSet { UserDefaults.standard.set(provider, forKey: "provider") }
    }
    @Published var speed = UserDefaults.standard.string(forKey: "speed") ?? "balanced" {
        didSet { UserDefaults.standard.set(speed, forKey: "speed") }
    }
    @Published var extra = UserDefaults.standard.bool(forKey: "extra") {
        didSet { UserDefaults.standard.set(extra, forKey: "extra") }
    }
    @Published var free = UserDefaults.standard.bool(forKey: "free") {
        didSet { UserDefaults.standard.set(free, forKey: "free") }
    }
    @Published var participant = UserDefaults.standard.string(forKey: "participant") ?? "default" {
        didSet { UserDefaults.standard.set(participant, forKey: "participant") }
    }
    @Published var key = ""
    @Published var act = false

    var arguments: [String] {
        var args = ["--participant", participant]
        if provider == "off" {
            args.append("--no-planner")
            if free { args.append("--free-text") }
        }
        if extra { args.append("--more-commands") }
        if act { args.append("--act") }
        return args
    }

    func environment() -> [String: String] {
        var env = ProcessInfo.processInfo.environment
        let home = NSHomeDirectory()
        env["PATH"] = "/usr/bin:/bin:/usr/sbin:/sbin:/opt/homebrew/bin:/usr/local/bin:\(home)/.local/bin:\(home)/.cargo/bin:/Applications/Codex.app/Contents/Resources"
        env["SILENT_DIVE_BRAIN"] = provider
        env["SILENT_DIVE_MODEL"] = UserDefaults.standard.string(forKey: "model-\(provider)")
        env["SILENT_DIVE_SPEED"] = speed
        env["OPENROUTER_API_KEY"] = provider == "openrouter" ? key : nil
        return env
    }
}

struct ModelField: View {
    @AppStorage var model: String
    init(_ provider: String) {
        _model = AppStorage(wrappedValue: "", "model-\(provider)")
    }
    var body: some View { TextField("Model", text: $model, prompt: Text("Provider default")) }
}

struct Settings: View {
    @ObservedObject var prefs: Preferences
    var body: some View {
        Form {
            Section("Planning") {
                Picker("Provider", selection: $prefs.provider) {
                    ForEach(providers.indices, id: \.self) { i in Text(labels[i]).tag(providers[i]) }
                }
                if prefs.provider != "off" { ModelField(prefs.provider).id(prefs.provider) }
                if prefs.provider == "openrouter" {
                    SecureField("API key", text: $prefs.key, prompt: Text("Until you quit"))
                }
                Text(hints[providers.firstIndex(of: prefs.provider) ?? 0]).foregroundStyle(.secondary)
            }
            Section("Commands") {
                Toggle("Allow real actions until I quit", isOn: $prefs.act)
                Text(prefs.act ? "Misread commands can click or type immediately." : "Dry run shows what would happen without acting.").foregroundStyle(.secondary)
                Picker("Action speed", selection: $prefs.speed) {
                    ForEach(["deliberate", "balanced", "fast"], id: \.self) { Text($0.capitalized) }
                }
                Toggle("Extra commands (more misreads)", isOn: $prefs.extra)
                if prefs.provider == "off" { Toggle("Confirm free text with Return", isOn: $prefs.free) }
                TextField("Reader profile", text: $prefs.participant)
            }
            Section {
                Text("Changes apply on the next activation. Hold right ⌥ to mouth a command or tap it to type. Deactivate to turn the camera off.")
                Link("Setup and permissions", destination: URL(string: "https://github.com/johntomlinsonn/slient-dive#mac-app")!)
            }
        }.formStyle(.grouped).frame(width: 470, height: 615)
    }
}

final class Delegate: NSObject, NSApplicationDelegate {
    let prefs = Preferences()
    var window: NSWindow?
    var worker: Process?
    var stopping = false
    var quitting = false
    var showing = false
    var status = "Inactive"
    var recent = ""
    let home = URL.applicationSupportDirectory.appending(path: "Silent Dive")

    func applicationDidFinishLaunching(_ notification: Notification) {
        let bar = NSMenu()
        let app = NSMenu()
        bar.addItem(withTitle: "Silent Dive", action: nil, keyEquivalent: "").submenu = app
        app.addItem(withTitle: "Settings…", action: #selector(settings), keyEquivalent: ",").target = self
        app.addItem(withTitle: "Quit Silent Dive", action: #selector(NSApplication.terminate(_:)), keyEquivalent: "q")
        let edit = NSMenu(title: "Edit")
        bar.addItem(withTitle: "Edit", action: nil, keyEquivalent: "").submenu = edit
        for (name, key) in [("Cut","x"), ("Copy","c"), ("Paste","v"), ("SelectAll","a")] {
            edit.addItem(withTitle: name == "SelectAll" ? "Select All" : name,
                         action: NSSelectorFromString(name.prefix(1).lowercased() + name.dropFirst() + ":"), keyEquivalent: key)
        }
        NSApp.mainMenu = bar
        DispatchQueue.main.async { self.popup() }
    }

    func applicationShouldHandleReopen(_ sender: NSApplication, hasVisibleWindows flag: Bool) -> Bool {
        popup()
        return false
    }

    func applicationDockMenu(_ sender: NSApplication) -> NSMenu? { menu() }

    func menu() -> NSMenu {
        let menu = NSMenu()
        menu.addItem(withTitle: status, action: nil, keyEquivalent: "")
        menu.addItem(.separator())
        let toggle = menu.addItem(withTitle: worker == nil ? "Activate" : "Deactivate",
                                  action: stopping ? nil : #selector(toggle), keyEquivalent: "")
        toggle.target = self
        menu.addItem(withTitle: "Settings…", action: #selector(settings), keyEquivalent: ",").target = self
        menu.addItem(.separator())
        menu.addItem(withTitle: "Quit Silent Dive", action: #selector(NSApplication.terminate(_:)), keyEquivalent: "q")
        return menu
    }

    func popup() {
        guard !showing else { return }
        showing = true
        menu().popUp(positioning: nil, at: NSEvent.mouseLocation, in: nil)
        showing = false
        if window?.isVisible != true { NSApp.hide(nil) }
    }

    @objc func settings() {
        if window == nil {
            window = NSWindow(contentViewController: NSHostingController(rootView: Settings(prefs: prefs)))
            window?.title = "Silent Dive Settings"
            window?.styleMask = [.titled, .closable, .miniaturizable]
            window?.isReleasedWhenClosed = false
            window?.setContentSize(NSSize(width: 470, height: 615))
            window?.center()
        }
        NSApp.activate(ignoringOtherApps: true)
        window?.makeKeyAndOrderFront(nil)
    }

    func alert(_ title: String, _ detail: String, confirm: Bool = false) -> Bool {
        NSApp.activate(ignoringOtherApps: true)
        let box = NSAlert()
        box.messageText = title
        box.informativeText = detail
        box.addButton(withTitle: confirm ? "Activate" : "OK")
        if confirm { box.addButton(withTitle: "Cancel") }
        return box.runModal() == .alertFirstButtonReturn
    }

    @objc func toggle() {
        if worker != nil { stop(); return }
        guard prefs.participant.range(of: "^[A-Za-z0-9_][A-Za-z0-9_-]*$", options: .regularExpression) != nil,
              prefs.provider != "openrouter" || !prefs.key.isEmpty else {
            _ = alert("Check Settings", "Enter a profile name using letters, numbers or underscores and supply a key for OpenRouter.")
            settings()
            return
        }
        let mode = prefs.act ? "Allow real clicks and typing even if misread?" : "Start a dry run?"
        let info = hints[providers.firstIndex(of: prefs.provider) ?? 0]
        guard alert(mode, "First use downloads the reader and runtime. Allow about 6 GB. The camera stays on until you deactivate. Grant Accessibility to Silent Dive for right Option.\n\n" + info, confirm: true) else { return }
        let prompt = kAXTrustedCheckOptionPrompt.takeUnretainedValue() as String
        guard AXIsProcessTrustedWithOptions([prompt: true] as CFDictionary) else {
            _ = alert("Enable Accessibility", "Allow Silent Dive in System Settings → Privacy & Security → Accessibility. Then quit and reopen Silent Dive.")
            return
        }
        window?.close()
        NSApp.hide(nil)
        start()
    }

    func start() {
        let task = Process()
        task.executableURL = URL(fileURLWithPath: "/bin/bash")
        task.arguments = [Bundle.main.resourceURL!.appending(path: "start.sh").path] + prefs.arguments
        task.currentDirectoryURL = home
        task.environment = prefs.environment()
        let output = Pipe()
        task.standardOutput = output
        task.standardError = output
        task.standardInput = FileHandle.nullDevice
        let acting = prefs.act
        recent = ""
        do {
            try FileManager.default.createDirectory(at: home, withIntermediateDirectories: true,
                                                    attributes: [.posixPermissions: 0o700])
            try task.run()
        } catch {
            _ = alert("Couldn’t start", error.localizedDescription)
            return
        }
        worker = task
        status = "Starting…"
        NSApp.dockTile.badgeLabel = "…"
        DispatchQueue.global().async {
            let reader = output.fileHandleForReading
            while true {
                let data = reader.availableData
                if data.isEmpty { break }
                let chunk = String(decoding: data, as: UTF8.self)
                DispatchQueue.main.async { self.update(chunk, acting) }
            }
            task.waitUntilExit()
            DispatchQueue.main.async { self.finished() }
        }
    }

    func update(_ chunk: String, _ acting: Bool) {
        guard !stopping else { return }
        recent = String((recent + chunk).suffix(1800))
        if recent.contains("Hold right Option, mouth") {
            status = acting ? "Active · Real actions" : "Active · Dry run"
            NSApp.dockTile.badgeLabel = acting ? "ON" : "Dry"
        } else if let line = chunk.split(separator: "\n").last,
                  ["Downloading ", "Installing ", "Loading "].contains(where: { line.hasPrefix($0) }) {
            status = String(line)
        }
    }

    func stop() {
        guard let task = worker, !stopping else { return }
        stopping = true
        status = "Stopping…"
        if task.isRunning { task.interrupt() }
        DispatchQueue.main.asyncAfter(deadline: .now() + 3) {
            guard task.isRunning else { return }
            let pid = task.processIdentifier
            kill(getpgid(pid) == pid ? -pid : pid, SIGKILL)
        }
    }

    func finished() {
        worker = nil
        NSApp.dockTile.badgeLabel = nil
        status = "Inactive"
        let unexpected = !stopping
        stopping = false
        if quitting { NSApp.reply(toApplicationShouldTerminate: true) }
        else if unexpected { _ = alert("Silent Dive stopped", recent) }
        recent = ""
    }

    func applicationShouldTerminate(_ sender: NSApplication) -> NSApplication.TerminateReply {
        guard worker != nil else { return .terminateNow }
        quitting = true
        stop()
        return .terminateLater
    }
}

let app = NSApplication.shared
let delegate = Delegate()
app.delegate = delegate
app.setActivationPolicy(.regular)
#if DOCK_TEST
testDock(delegate)
#else
app.run()
#endif
