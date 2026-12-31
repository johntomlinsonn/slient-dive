// Silent Dive macOS status bar app: lives in the menu bar, styled in Quiet Ink, shared by the deployed .app and Terminal startup.
import AVFoundation
import AppKit
import ApplicationServices
import SwiftUI

func say(_ text: String) {}  // Satisfies DesignSystem.swift's shared overlay helper

/// Hosting view that accepts first-mouse clicks immediately, even when another app is active (same fix as panel.swift).
final class FirstMouseHost<Content: View>: NSHostingView<Content> {
    override func acceptsFirstMouse(for event: NSEvent?) -> Bool { true }
}

/// Quiet Ink floating menu panel anchored directly beneath the status bar icon.
/// Replaces NSPopover so clicks never get swallowed when another app (e.g. Terminal) is frontmost,
/// and visually matches the Quiet Ink agent popups pixel-for-pixel.
final class StatusPanel: NSPanel {
    var onEscape: (() -> Void)?

    init(contentView: NSView) {
        super.init(
            contentRect: NSRect(x: 0, y: 0, width: 384, height: 390),
            styleMask: [.borderless, .nonactivatingPanel],
            backing: .buffered,
            defer: false
        )
        level = .popUpMenu
        isOpaque = false
        backgroundColor = .clear
        hasShadow = false
        hidesOnDeactivate = false
        isFloatingPanel = true
        becomesKeyOnlyIfNeeded = false
        ignoresMouseEvents = false
        isReleasedWhenClosed = false
        collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary, .transient]
        self.contentView = contentView
    }

    override var canBecomeKey: Bool { true }
    override var canBecomeMain: Bool { false }

    override func cancelOperation(_ sender: Any?) {
        onEscape?()
    }

    override func keyDown(with event: NSEvent) {
        if event.keyCode == 53 {
            onEscape?()
            return
        }
        super.keyDown(with: event)
    }
}

/// Non-blocking Quiet Ink confirmation/notice panel (matches OverlayPanel in panel.swift: accepts first click and Return/Esc without freezing the app).
final class DialogPanel: NSPanel {
    var onConfirm: (() -> Void)?
    var onCancel: (() -> Void)?

    init(contentView: NSView) {
        super.init(
            contentRect: NSRect(x: 0, y: 0, width: 476, height: 240),
            styleMask: [.borderless, .nonactivatingPanel],
            backing: .buffered,
            defer: false
        )
        level = .floating
        isOpaque = false
        backgroundColor = .clear
        hasShadow = false
        hidesOnDeactivate = false
        isFloatingPanel = true
        becomesKeyOnlyIfNeeded = false
        ignoresMouseEvents = false
        isReleasedWhenClosed = false
        collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary]
        self.contentView = contentView
    }

    override var canBecomeKey: Bool { true }
    override var canBecomeMain: Bool { false }

    override func cancelOperation(_ sender: Any?) {
        onCancel?()
    }

    override func keyDown(with event: NSEvent) {
        guard !event.isARepeat, event.modifierFlags.intersection([.command, .control]).isEmpty else {
            super.keyDown(with: event)
            return
        }
        switch event.keyCode {
        case 36, 76: onConfirm?()
        case 53: onCancel?()
        default: super.keyDown(with: event)
        }
    }
}

/// Crisp monochrome Pebble silhouette for the macOS status bar (template image adapts to light/dark menu bars).
func statusBarIcon(active: Bool, starting: Bool) -> NSImage {
    let size = NSSize(width: 20, height: 18)
    let image = NSImage(size: size, flipped: false) { rect in
        let color = NSColor.labelColor
        color.setStroke()
        color.setFill()

        // Hand-crafted pebble oval slightly off-true, matching PebbleBrush.pebble()
        let pebble = NSBezierPath()
        let cx: CGFloat = active || starting ? 8.5 : 10.0
        let cy: CGFloat = 9.0
        let rx: CGFloat = 6.6
        let ry: CGFloat = 5.4
        pebble.move(to: NSPoint(x: cx - rx, y: cy - 0.5))
        pebble.curve(to: NSPoint(x: cx, y: cy + ry),
                     controlPoint1: NSPoint(x: cx - rx, y: cy + ry * 0.78),
                     controlPoint2: NSPoint(x: cx - rx * 0.55, y: cy + ry))
        pebble.curve(to: NSPoint(x: cx + rx, y: cy + 0.3),
                     controlPoint1: NSPoint(x: cx + rx * 0.62, y: cy + ry),
                     controlPoint2: NSPoint(x: cx + rx, y: cy + ry * 0.72))
        pebble.curve(to: NSPoint(x: cx, y: cy - ry),
                     controlPoint1: NSPoint(x: cx + rx, y: cy - ry * 0.78),
                     controlPoint2: NSPoint(x: cx + rx * 0.52, y: cy - ry))
        pebble.curve(to: NSPoint(x: cx - rx, y: cy - 0.5),
                     controlPoint1: NSPoint(x: cx - rx * 0.62, y: cy - ry),
                     controlPoint2: NSPoint(x: cx - rx, y: cy - ry * 0.68))
        pebble.close()
        pebble.lineWidth = 1.65
        pebble.stroke()

        // Two Pebble eyes
        NSBezierPath(ovalIn: NSRect(x: cx - 3.3, y: cy + 0.2, width: 2.1, height: 2.3)).fill()
        NSBezierPath(ovalIn: NSRect(x: cx + 1.1, y: cy + 0.6, width: 2.0, height: 2.2)).fill()

        // Small state indicator dot at top-right when active or starting
        if active {
            NSBezierPath(ovalIn: NSRect(x: 15.2, y: 12.2, width: 4.2, height: 4.2)).fill()
        } else if starting {
            let ring = NSBezierPath(ovalIn: NSRect(x: 15.4, y: 12.4, width: 3.8, height: 3.8))
            ring.lineWidth = 1.2
            ring.stroke()
        }
        return true
    }
    image.isTemplate = true
    return image
}

final class Delegate: NSObject, NSApplicationDelegate {
    let prefs = Preferences()
    let appState = AppState()
    let nav = SettingsNavState()
    let setupNav = SetupNavState()
    let actions = AppActions()

    var statusItem: NSStatusItem?
    var statusPanel: StatusPanel?
    var dialogPanel: DialogPanel?
    var settingsWindow: NSWindow?
    var startupWindow: NSWindow?
    var window: NSWindow? { settingsWindow }  // compatibility alias for native tests

    private var globalClickMonitor: Any?
    private var localClickMonitor: Any?
    var worker: Process?
    var weightDownloadTask: Process?
    var recorderTask: Process?
    var onboarding: OnboardingWindow?
    var stopping = false
    var quitting = false
    var restarting = false
    var status = "Inactive" {
        didSet {
            appState.statusText = status
            updateStatusItem()
        }
    }
    var recent = ""
    private var signalSources: [DispatchSourceSignal] = []

    override init() {
        super.init()
        wireActions()
    }

    private func wireActions() {
        actions.toggle = { [weak self] in DispatchQueue.main.async { self?.toggle() } }
        actions.restart = { [weak self] in DispatchQueue.main.async { self?.restart() } }
        actions.openSettings = { [weak self] tab in DispatchQueue.main.async { self?.openSettings(tab: tab) } }
        actions.openChooser = { [weak self] step in DispatchQueue.main.async { self?.openStartupChooser(step: step) } }
        actions.closeChooser = { [weak self] in
            DispatchQueue.main.async {
                self?.startupWindow?.close()
                self?.showPopover()
            }
        }
        actions.saveAndActivate = { [weak self] in
            DispatchQueue.main.async {
                guard let self else { return }
                if let err = self.prefs.validationError() {
                    self.showDialog(doodle: .unsure, title: "Check Provider Settings", detail: err, accent: Paper.rose, primary: "OK")
                    return
                }
                self.prefs.refreshWeights()
                guard self.prefs.weightStatus.hasBaseWeights else {
                    self.openStartupChooser(step: .weights)
                    return
                }
                self.startupWindow?.close()
                if self.worker == nil {
                    self.toggle()
                } else {
                    self.restart()
                }
            }
        }
        actions.importWeights = { [weak self] in DispatchQueue.main.async { self?.pickAndImportWeights() } }
        actions.downloadBaseWeights = { [weak self] in DispatchQueue.main.async { self?.downloadBaseWeights() } }
        actions.cancelWeightDownload = { [weak self] in DispatchQueue.main.async { self?.cancelWeightDownload() } }
        actions.startRecorder = { [weak self] profile in DispatchQueue.main.async { self?.startRecorder(profile: profile) } }
        actions.stopRecorder = { [weak self] in DispatchQueue.main.async { self?.stopRecorder() } }
        actions.testAccuracy = { [weak self] profile in DispatchQueue.main.async { self?.startRecorder(profile: profile, test: true) } }
        actions.showOnboarding = { [weak self] in DispatchQueue.main.async { self?.showOnboarding() } }
        actions.quit = { DispatchQueue.main.async { NSApp.terminate(nil) } }
        actions.revealDataFolder = { [weak self] in
            guard let self else { return }
            try? FileManager.default.createDirectory(at: self.prefs.home, withIntermediateDirectories: true)
            NSWorkspace.shared.activateFileViewerSelecting([self.prefs.home])
        }
        actions.openPrivacyPane = { pane in
            if let url = URL(string: "x-apple.systempreferences:com.apple.preference.security?\(pane)") {
                NSWorkspace.shared.open(url)
            }
        }
    }

    func applicationDidFinishLaunching(_ notification: Notification) {
        installMainMenu()
        installStatusItem()
        installSignalHandlers()

        let launch = prefs.applyLaunchArguments(CommandLine.arguments)
        prefs.refreshAvailability()
        prefs.refreshProfiles()
        prefs.refreshPermissions()
        requestPermissions()

        DispatchQueue.main.async {
            if launch.forceSetup || !self.prefs.hasCompletedSetup || self.prefs.showChooserOnStartup {
                self.openStartupChooser(step: .provider)
            } else if !self.prefs.weightStatus.hasBaseWeights {
                self.openStartupChooser(step: .weights)
            } else if launch.autoActivate {
                self.toggle(skipConfirm: true)
            } else {
                self.showPopover()
            }
        }
    }

    /// Ask for everything on opening. macOS shows each prompt only while that permission is still undecided or missing.
    private func requestPermissions() {
        AVCaptureDevice.requestAccess(for: .video) { _ in
            AVCaptureDevice.requestAccess(for: .audio) { _ in
                DispatchQueue.main.async {
                    let prompt = kAXTrustedCheckOptionPrompt.takeUnretainedValue() as String
                    _ = AXIsProcessTrustedWithOptions([prompt: true] as CFDictionary)
                    _ = CGRequestScreenCaptureAccess()
                    self.prefs.refreshPermissions()
                }
            }
        }
    }

    private func installMainMenu() {
        let bar = NSMenu()
        let appMenu = NSMenu()
        bar.addItem(withTitle: "Silent Dive", action: nil, keyEquivalent: "").submenu = appMenu
        let settingsItem = appMenu.addItem(withTitle: "Settings…", action: #selector(settings), keyEquivalent: ",")
        settingsItem.target = self
        let chooserItem = appMenu.addItem(withTitle: "Choose Provider…", action: #selector(chooseProviderAction), keyEquivalent: "p")
        chooserItem.keyEquivalentModifierMask = [.command, .shift]
        chooserItem.target = self
        appMenu.addItem(.separator())
        appMenu.addItem(withTitle: "Quit Silent Dive", action: #selector(NSApplication.terminate(_:)), keyEquivalent: "q")

        let edit = NSMenu(title: "Edit")
        bar.addItem(withTitle: "Edit", action: nil, keyEquivalent: "").submenu = edit
        for (title, sel, key, mods) in [
            ("Undo", "undo:", "z", NSEvent.ModifierFlags.command),
            ("Redo", "redo:", "Z", [.command, .shift]),
            ("Cut", "cut:", "x", .command),
            ("Copy", "copy:", "c", .command),
            ("Paste", "paste:", "v", .command),
            ("Select All", "selectAll:", "a", .command),
        ] {
            let item = edit.addItem(withTitle: title, action: NSSelectorFromString(sel), keyEquivalent: key)
            item.keyEquivalentModifierMask = mods
        }
        NSApp.mainMenu = bar
    }

    func installStatusItem() {
        guard statusItem == nil else { return }
        let item = NSStatusBar.system.statusItem(withLength: NSStatusItem.variableLength)
        if let button = item.button {
            button.image = statusBarIcon(active: false, starting: false)
            button.imagePosition = .imageLeading
            button.toolTip = "Silent Dive"
            button.target = self
            button.action = #selector(statusItemClicked(_:))
            button.sendAction(on: [.leftMouseDown, .rightMouseUp])
        }
        statusItem = item
        updateStatusItem()
    }

    func updateStatusItem() {
        guard let button = statusItem?.button else { return }
        button.image = statusBarIcon(active: appState.running, starting: appState.starting)
        if appState.starting {
            button.title = " …"
        } else if appState.running {
            button.title = appState.acting ? " ON" : " Dry"
        } else {
            button.title = ""
        }
        button.toolTip = "Silent Dive — \(status)"
    }

    private func installSignalHandlers() {
        // When launched from Terminal, Ctrl-C (SIGINT) or SIGTERM exits cleanly.
        for sig in [SIGINT, SIGTERM] {
            signal(sig, SIG_IGN)
            let src = DispatchSource.makeSignalSource(signal: sig, queue: .main)
            src.setEventHandler { NSApp.terminate(nil) }
            src.resume()
            signalSources.append(src)
        }
    }

    private func activateApp() {
        NSRunningApplication.current.activate(options: .activateAllWindows)
        NSApp.activate()
    }

    @objc func statusItemClicked(_ sender: Any?) {
        if let event = NSApp.currentEvent,
           event.type == .rightMouseUp || event.modifierFlags.contains(.control) {
            closeStatusPanel()
            if let button = statusItem?.button {
                let m = menu()
                m.popUp(positioning: nil, at: NSPoint(x: 0, y: button.bounds.height + 4), in: button)
            }
            return
        }
        togglePopover()
    }

    func ensureStatusPanel() -> StatusPanel {
        if let statusPanel { return statusPanel }
        let host = FirstMouseHost(
            rootView: StatusPopoverView(
                prefs: prefs,
                appState: appState,
                actions: actions,
                floatingCard: true,
                onLayoutChange: { [weak self] in self?.positionStatusPanel() }
            )
        )
        let panel = StatusPanel(contentView: host)
        panel.onEscape = { [weak self] in self?.closeStatusPanel() }
        statusPanel = panel
        return panel
    }

    func positionStatusPanel() {
        guard let panel = statusPanel, let content = panel.contentView else { return }
        content.layoutSubtreeIfNeeded()
        let fit = content.fittingSize
        let width = max(384, fit.width)
        let height = max(240, fit.height)

        var origin = NSPoint(x: 200, y: 200)
        if let button = statusItem?.button, let btnWin = button.window {
            let btnFrame = btnWin.frame
            let screen = btnWin.screen ?? NSScreen.main ?? NSScreen.screens.first
            let visible = screen?.visibleFrame ?? NSRect(x: 0, y: 0, width: 1440, height: 900)
            let centeredX = btnFrame.midX - width / 2
            let clampedX = min(max(visible.minX + 6, centeredX), visible.maxX - width - 6)
            let topY = btnFrame.minY
            origin = NSPoint(x: clampedX, y: max(visible.minY + 6, topY - height))
        }
        panel.setFrame(NSRect(origin: origin, size: NSSize(width: width, height: height)), display: true)
    }

    func togglePopover() {
        let panel = ensureStatusPanel()
        if panel.isVisible {
            closeStatusPanel()
        } else {
            showPopover()
        }
    }

    func showPopover() {
        let panel = ensureStatusPanel()
        prefs.refreshAvailability()
        prefs.refreshWeights()
        positionStatusPanel()
        activateApp()
        panel.makeKeyAndOrderFront(nil)
        panel.orderFrontRegardless()
        installDismissMonitors()
    }

    func closeStatusPanel() {
        statusPanel?.orderOut(nil)
        removeDismissMonitors()
    }

    private func isPointInStatusUI(_ point: NSPoint) -> Bool {
        if let panel = statusPanel, panel.isVisible, panel.frame.contains(point) { return true }
        if let btnFrame = statusItem?.button?.window?.frame, btnFrame.contains(point) { return true }
        return false
    }

    private func installDismissMonitors() {
        removeDismissMonitors()
        globalClickMonitor = NSEvent.addGlobalMonitorForEvents(matching: [.leftMouseDown, .rightMouseDown]) { [weak self] _ in
            guard let self, !self.isPointInStatusUI(NSEvent.mouseLocation) else { return }
            self.closeStatusPanel()
        }
        localClickMonitor = NSEvent.addLocalMonitorForEvents(matching: [.leftMouseDown, .rightMouseDown]) { [weak self] event in
            guard let self, let panel = self.statusPanel, panel.isVisible else { return event }
            let win = event.window
            if win === panel || win === self.statusItem?.button?.window || self.isPointInStatusUI(NSEvent.mouseLocation) {
                return event
            }
            self.closeStatusPanel()
            return event
        }
    }

    private func removeDismissMonitors() {
        if let m = globalClickMonitor { NSEvent.removeMonitor(m); globalClickMonitor = nil }
        if let m = localClickMonitor { NSEvent.removeMonitor(m); localClickMonitor = nil }
    }

    func menu() -> NSMenu {
        let menu = NSMenu()
        let statusItem = menu.addItem(withTitle: status, action: nil, keyEquivalent: "")
        statusItem.isEnabled = false
        menu.addItem(.separator())
        let toggleItem = menu.addItem(
            withTitle: worker == nil ? "Activate" : "Deactivate",
            action: stopping ? nil : #selector(toggleAction),
            keyEquivalent: ""
        )
        toggleItem.target = self

        let providerItem = menu.addItem(withTitle: "Provider: \(prefs.currentSpec.name)", action: nil, keyEquivalent: "")
        let sub = NSMenu()
        for spec in allProviders where spec.featured || spec.id == prefs.provider {
            let entry = sub.addItem(withTitle: spec.name, action: #selector(pickProviderFromMenu(_:)), keyEquivalent: "")
            entry.target = self
            entry.representedObject = spec.id
            entry.state = spec.id == prefs.provider ? .on : .off
        }
        sub.addItem(.separator())
        let allItem = sub.addItem(withTitle: "Choose Provider…", action: #selector(chooseProviderAction), keyEquivalent: "")
        allItem.target = self
        providerItem.submenu = sub

        menu.addItem(.separator())
        let settingsItem = menu.addItem(withTitle: "Settings…", action: #selector(settings), keyEquivalent: ",")
        settingsItem.target = self
        menu.addItem(.separator())
        menu.addItem(withTitle: "Quit Silent Dive", action: #selector(NSApplication.terminate(_:)), keyEquivalent: "q")
        return menu
    }

    @objc func pickProviderFromMenu(_ sender: NSMenuItem) {
        guard let id = sender.representedObject as? String else { return }
        prefs.provider = id
        prefs.needsRestartToApply = true
        let spec = providerSpec(id)
        if spec.needsKey && prefs.apiKey(for: id).isEmpty {
            openSettings(tab: .provider)
        }
    }

    @objc func chooseProviderAction() {
        openStartupChooser(step: .provider)
    }

    func openStartupChooser(step: SetupStep = .provider) {
        closeStatusPanel()
        setupNav.step = step
        prefs.refreshAvailability()
        prefs.refreshWeights()
        if startupWindow == nil {
            let win = NSWindow(
                contentRect: NSRect(x: 0, y: 0, width: 600, height: 660),
                styleMask: [.titled, .closable, .miniaturizable, .resizable],
                backing: .buffered,
                defer: false
            )
            win.contentView = FirstMouseHost(rootView: StartupChooserView(prefs: prefs, setupNav: setupNav, actions: actions))
            win.title = "Silent Dive · Setup"
            win.titlebarAppearsTransparent = true
            win.minSize = NSSize(width: 580, height: 580)
            win.setContentSize(NSSize(width: 600, height: 660))
            win.isReleasedWhenClosed = false
            win.center()
            startupWindow = win
        }
        activateApp()
        startupWindow?.makeKeyAndOrderFront(nil)
        startupWindow?.orderFrontRegardless()
    }

    // MARK: - Lip-Reader Weights (Upload / Download Base / Record & Tune)

    func pickAndImportWeights() {
        NSApp.activate(ignoringOtherApps: true)
        let panel = NSOpenPanel()
        panel.title = "Choose Lip-Reader Weight Files or Folder"
        panel.message = "Select tuned-*.pth / tuned-*.json files, base chaplin/lm weights, or a folder containing them."
        panel.canChooseFiles = true
        panel.canChooseDirectories = true
        panel.allowsMultipleSelection = true
        guard panel.runModal() == .OK, !panel.urls.isEmpty else { return }
        _ = prefs.importWeights(from: panel.urls)
    }

    func downloadBaseWeights() {
        guard weightDownloadTask == nil else { return }
        let task = Process()
        if let devRoot = RuntimePaths.devRoot {
            // Dev/terminal mode: download missing verified base weights straight into home/weights.
            let shaFile = devRoot.appending(path: "macos/weights.sha256").path
            let script = """
            set -euo pipefail
            mkdir -p weights
            while read -r digest file; do
                [[ -f "$file" ]] && continue
                echo "Downloading $file..."
                case "$file" in
                    weights/chaplin.*) model=LRS3_V_WER19.1 ;;
                    weights/lm.*) model=lm_en_subword ;;
                esac
                /usr/bin/curl --fail --silent --show-error --location --retry 3 --connect-timeout 30 "https://huggingface.co/Amanvir/$model/resolve/main/model.${file##*.}" -o "$file.part"
                echo "$digest  $file.part" | /usr/bin/shasum -a 256 -c -
                mv "$file.part" "$file"
            done < "$1"
            echo "Weights ready"
            """
            task.executableURL = URL(fileURLWithPath: "/bin/bash")
            task.arguments = ["-c", script, "download_weights", shaFile]
            task.currentDirectoryURL = prefs.home
        } else if let startScript = Bundle.main.resourceURL?.appending(path: "start.sh").path,
                  FileManager.default.fileExists(atPath: startScript) {
            task.executableURL = URL(fileURLWithPath: "/bin/bash")
            task.arguments = [startScript, "--download-weights"]
            task.currentDirectoryURL = prefs.home
        } else {
            prefs.weightActionOK = false
            prefs.weightActionMessage = "Could not locate start.sh or weights.sha256 to download base weights."
            return
        }
        task.environment = prefs.environment()
        let pipe = Pipe()
        task.standardOutput = pipe
        task.standardError = pipe
        task.standardInput = FileHandle.nullDevice
        try? FileManager.default.createDirectory(at: prefs.home, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700])
        do {
            try task.run()
        } catch {
            prefs.weightActionOK = false
            prefs.weightActionMessage = "Download failed to start: \(error.localizedDescription)"
            return
        }
        weightDownloadTask = task
        prefs.downloadingWeights = true
        prefs.downloadStatus = "Preparing base weights download…"
        prefs.weightActionMessage = ""

        DispatchQueue.global().async {
            let reader = pipe.fileHandleForReading
            var tail = ""
            while true {
                let data = reader.availableData
                if data.isEmpty { break }
                let chunk = String(decoding: data, as: UTF8.self)
                tail = String((tail + chunk).suffix(800))
                if let last = chunk.split(separator: "\n").last {
                    let line = String(last).trimmingCharacters(in: .whitespacesAndNewlines)
                    if !line.isEmpty {
                        DispatchQueue.main.async { self.prefs.downloadStatus = line }
                    }
                }
            }
            task.waitUntilExit()
            let ok = task.terminationStatus == 0
            DispatchQueue.main.async {
                self.weightDownloadTask = nil
                self.prefs.downloadingWeights = false
                self.prefs.downloadStatus = ""
                self.prefs.refreshWeights()
                if ok && self.prefs.weightStatus.hasBaseWeights {
                    self.prefs.weightActionOK = true
                    self.prefs.weightActionMessage = "Untuned base weights installed. You can activate now or tune to your lips anytime."
                } else {
                    self.prefs.weightActionOK = false
                    self.prefs.weightActionMessage = tail.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                        ? "Base weight download was cancelled or failed."
                        : tail.trimmingCharacters(in: .whitespacesAndNewlines)
                }
            }
        }
    }

    func cancelWeightDownload() {
        guard let task = weightDownloadTask else { return }
        if task.isRunning { task.terminate() }
        weightDownloadTask = nil
        prefs.downloadingWeights = false
        prefs.downloadStatus = ""
    }

    func startRecorder(profile: String, test: Bool = false) {
        // A window left from before is replaced, unless it is training.
        if recorderTask != nil {
            if onboarding?.model.training == true { return showOnboarding() }
            stopRecorder()
        }
        let clean = profile.trimmingCharacters(in: .whitespacesAndNewlines)
        guard clean.range(of: "^[a-z0-9-]{1,20}$", options: .regularExpression) != nil else {
            prefs.weightActionOK = false
            prefs.weightActionMessage = "Profile name must be 1 to 20 lowercase letters, numbers or hyphens."
            return
        }
        let port = freeLocalPort()
        let flags = ["--kind", "onboard", "--port", "\(port)"]
        let task = Process()
        if let devRoot = RuntimePaths.devRoot, let py = RuntimePaths.pythonExecutable {
            task.executableURL = py
            task.arguments = ["-u", "-m", "silent_dive.record", "--participant", clean] + flags
            task.currentDirectoryURL = devRoot
        } else if let startScript = Bundle.main.resourceURL?.appending(path: "start.sh").path,
                  FileManager.default.fileExists(atPath: startScript) {
            task.executableURL = URL(fileURLWithPath: "/bin/bash")
            task.arguments = [startScript, "--record", clean] + flags
            task.currentDirectoryURL = prefs.home
        } else {
            prefs.weightActionOK = false
            prefs.weightActionMessage = "Could not start the recorder: missing Python runtime."
            return
        }
        task.environment = prefs.environment()
        let pipe = Pipe()
        task.standardOutput = pipe
        task.standardError = pipe
        task.standardInput = FileHandle.nullDevice
        try? FileManager.default.createDirectory(at: prefs.home, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700])
        do {
            try task.run()
        } catch {
            prefs.weightActionOK = false
            prefs.weightActionMessage = "Recorder failed to start: \(error.localizedDescription)"
            return
        }
        recorderTask = task
        prefs.participant = clean
        prefs.recordingProfile = clean
        prefs.recorderStatus = "Starting recorder for “\(clean)”…"
        prefs.weightActionMessage = ""

        let model = OnboardingModel(profile: clean, replaces: prefs.weightStatus.isProfileTuned(clean), port: port)
        model.onTrained = { [weak self] in
            guard let self else { return }
            self.prefs.refreshProfiles()
            self.prefs.refreshWeights()
            self.prefs.participant = clean
            if self.onboarding?.window.isVisible != true { self.stopRecorder() }  // trained with the window closed
        }
        model.testing = test
        onboarding = OnboardingWindow(model: model, prefs: prefs)
        onboarding?.onFinished = { [weak self] in self?.stopRecorder() }
        showOnboarding()

        DispatchQueue.global().async {
            let reader = pipe.fileHandleForReading
            var lastLine = ""
            while true {
                let data = reader.availableData
                if data.isEmpty { break }
                if RuntimePaths.isDevMode { FileHandle.standardOutput.write(data) }
                guard let last = String(decoding: data, as: UTF8.self).split(separator: "\n").last else { continue }
                let line = String(last).trimmingCharacters(in: .whitespacesAndNewlines)
                lastLine = line
                if ["Installing ", "Downloading ", "Starting "].contains(where: { line.hasPrefix($0) }) {
                    DispatchQueue.main.async { self.prefs.recorderStatus = line }
                }
            }
            task.waitUntilExit()
            DispatchQueue.main.async {
                guard self.recorderTask === task else { return }  // stopped by us
                self.recorderTask = nil
                self.prefs.recordingProfile = ""
                self.prefs.recorderStatus = ""
                model.note = "The recorder stopped. Close this window and try again. \(lastLine)"
                self.prefs.refreshProfiles()
                self.prefs.refreshWeights()
            }
        }
    }

    func showOnboarding() {
        closeStatusPanel()
        activateApp()
        onboarding?.show()
    }

    func stopRecorder() {
        onboarding?.stop()
        onboarding = nil
        guard let task = recorderTask else { return }
        if task.isRunning { task.interrupt() }
        DispatchQueue.main.asyncAfter(deadline: .now() + 2) {
            if task.isRunning { task.terminate() }
        }
        recorderTask = nil
        prefs.recordingProfile = ""
        prefs.recorderStatus = ""
        prefs.refreshProfiles()
        prefs.refreshWeights()
    }

    @objc func settings() {
        openSettings(tab: .provider)
    }

    func openSettings(tab: SettingsTab) {
        closeStatusPanel()
        nav.tab = tab
        prefs.refreshAvailability()
        prefs.refreshProfiles()
        prefs.refreshPermissions()
        if settingsWindow == nil {
            let win = NSWindow(
                contentRect: NSRect(x: 0, y: 0, width: 720, height: 600),
                styleMask: [.titled, .closable, .miniaturizable, .resizable],
                backing: .buffered,
                defer: false
            )
            win.contentView = FirstMouseHost(
                rootView: SettingsWindowView(prefs: prefs, appState: appState, nav: nav, actions: actions)
            )
            win.title = "Silent Dive Settings"
            win.titlebarAppearsTransparent = true
            win.minSize = NSSize(width: 660, height: 540)
            win.setContentSize(NSSize(width: 720, height: 600))
            win.isReleasedWhenClosed = false
            win.center()
            settingsWindow = win
        }
        activateApp()
        settingsWindow?.makeKeyAndOrderFront(nil)
        settingsWindow?.orderFrontRegardless()
    }

    func closeDialog() {
        dialogPanel?.orderOut(nil)
        dialogPanel = nil
    }

    /// Shows a non-blocking Quiet Ink confirmation or notice dialog (never freezes the status bar or app).
    func showDialog(
        doodle: Doodle,
        title: String,
        detail: String,
        accent: Color,
        primary: String,
        secondary: String? = nil,
        onPrimary: @escaping () -> Void = {},
        onCancel: @escaping () -> Void = {}
    ) {
        closeStatusPanel()
        closeDialog()

        let finishPrimary = { [weak self] in
            self?.closeDialog()
            DispatchQueue.main.async { onPrimary() }
        }
        let finishCancel = { [weak self] in
            self?.closeDialog()
            DispatchQueue.main.async { onCancel() }
        }

        let view = QuietDialogView(
            doodle: doodle,
            title: title,
            detail: detail,
            accent: accent,
            primaryTitle: primary,
            secondaryTitle: secondary,
            floatingCard: true,
            onPrimary: finishPrimary,
            onSecondary: secondary == nil ? nil : finishCancel
        )
        let host = FirstMouseHost(rootView: view)
        let panel = DialogPanel(contentView: host)
        panel.onConfirm = finishPrimary
        panel.onCancel = secondary == nil ? finishPrimary : finishCancel
        host.layoutSubtreeIfNeeded()
        let fit = host.fittingSize
        panel.setContentSize(NSSize(width: max(476, fit.width), height: max(190, min(fit.height, 440))))
        panel.center()
        dialogPanel = panel
        #if !(APP_TEST || DOCK_TEST)
        activateApp()
        panel.makeKeyAndOrderFront(nil)
        panel.orderFrontRegardless()
        #endif
    }

    @objc func toggleAction() {
        toggle()
    }

    func toggle(skipConfirm: Bool = false) {
        closeStatusPanel()
        if worker != nil { stop(); return }
        if let err = prefs.validationError() {
            showDialog(
                doodle: .unsure,
                title: "Check Settings",
                detail: err,
                accent: Paper.rose,
                primary: "Open Settings",
                secondary: "Cancel",
                onPrimary: { [weak self] in self?.openSettings(tab: .provider) }
            )
            return
        }
        prefs.refreshWeights()
        guard prefs.weightStatus.hasBaseWeights else {
            openStartupChooser(step: .weights)
            return
        }
        if !skipConfirm {
            let mode = prefs.act ? "Allow real clicks and typing even if misread?" : "Start Silent Dive in dry run?"
            let weightSummary = prefs.weightStatus.summary(for: prefs.participant).label
            let setupHint = RuntimePaths.isDevMode
                ? "Using your local repo environment (\(prefs.home.path)). The camera stays on until you deactivate."
                : "The camera stays on until you deactivate. Grant Accessibility to Silent Dive for right Option."
            let detail = "\(setupHint)\n\nProvider: \(prefs.providerSummary())\nWeights: \(weightSummary)\n\(prefs.currentSpec.hint)"
            showDialog(
                doodle: .confirm,
                title: mode,
                detail: detail,
                accent: Paper.ochre,
                primary: "Activate",
                secondary: "Cancel",
                onPrimary: { [weak self] in self?.finishActivate() }
            )
            return
        }
        finishActivate()
    }

    private func finishActivate() {
        let prompt = kAXTrustedCheckOptionPrompt.takeUnretainedValue() as String
        guard AXIsProcessTrustedWithOptions([prompt: true] as CFDictionary) else {
            showDialog(
                doodle: .unsure,
                title: "Enable Accessibility",
                detail: "Allow Silent Dive (or Terminal when running from Terminal) in System Settings → Privacy & Security → Accessibility. Then reopen Silent Dive.",
                accent: Paper.ochre,
                primary: "Open Settings",
                secondary: "Close",
                onPrimary: { [weak self] in self?.actions.openPrivacyPane("Privacy_Accessibility") }
            )
            return
        }
        closeStatusPanel()
        start()
    }

    func restart() {
        guard worker != nil else { toggle(skipConfirm: true); return }
        restarting = true
        stop()
    }

    func start() {
        let task = Process()
        if let devRoot = RuntimePaths.devRoot, let py = RuntimePaths.pythonExecutable {
            task.executableURL = py
            task.arguments = ["-u", "-m", "silent_dive.live"] + prefs.arguments
            task.currentDirectoryURL = devRoot
        } else {
            guard let startScript = Bundle.main.resourceURL?.appending(path: "start.sh").path,
                  FileManager.default.fileExists(atPath: startScript) else {
                showDialog(
                    doodle: .unsure,
                    title: "Couldn’t start",
                    detail: "Missing start.sh inside the app bundle (and SILENT_DIVE_DEV_ROOT is not set).",
                    accent: Paper.rose,
                    primary: "OK"
                )
                return
            }
            task.executableURL = URL(fileURLWithPath: "/bin/bash")
            task.arguments = [startScript] + prefs.arguments
            task.currentDirectoryURL = prefs.home
        }
        task.environment = prefs.environment()
        let output = Pipe()
        task.standardOutput = output
        task.standardError = output
        task.standardInput = FileHandle.nullDevice
        let acting = prefs.act
        let mirrorToTerminal = RuntimePaths.isDevMode
        recent = ""
        appState.lastError = ""
        prefs.needsRestartToApply = false
        do {
            try FileManager.default.createDirectory(
                at: prefs.home,
                withIntermediateDirectories: true,
                attributes: [.posixPermissions: 0o700]
            )
            try task.run()
        } catch {
            appState.lastError = error.localizedDescription
            showDialog(doodle: .unsure, title: "Couldn’t start", detail: error.localizedDescription, accent: Paper.rose, primary: "OK")
            return
        }
        worker = task
        appState.starting = true
        appState.running = false
        appState.stopping = false
        appState.acting = acting
        status = "Starting…"
        DispatchQueue.global().async {
            let reader = output.fileHandleForReading
            while true {
                let data = reader.availableData
                if data.isEmpty { break }
                if mirrorToTerminal {
                    FileHandle.standardOutput.write(data)
                }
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
            appState.starting = false
            appState.running = true
            appState.acting = acting
            status = acting ? "Active · Real actions" : "Active · Dry run"
        } else if let line = chunk.split(separator: "\n").last,
                  ["Downloading ", "Installing ", "Loading ", "Building "].contains(where: { line.hasPrefix($0) }) {
            status = String(line)
        }
    }

    func stop() {
        guard let task = worker, !stopping else { return }
        stopping = true
        appState.stopping = true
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
        let unexpected = !stopping
        let shouldRestart = restarting
        stopping = false
        restarting = false
        appState.running = false
        appState.starting = false
        appState.stopping = false
        appState.acting = false
        status = "Inactive"
        if quitting {
            NSApp.reply(toApplicationShouldTerminate: true)
        } else if shouldRestart {
            recent = ""
            start()
        } else if unexpected {
            let trimmed = recent.trimmingCharacters(in: .whitespacesAndNewlines)
            appState.lastError = trimmed.isEmpty ? "Worker exited unexpectedly." : trimmed
            showDialog(doodle: .unsure, title: "Silent Dive stopped", detail: appState.lastError, accent: Paper.rose, primary: "OK")
        }
        recent = ""
    }

    func applicationShouldTerminate(_ sender: NSApplication) -> NSApplication.TerminateReply {
        cancelWeightDownload()
        stopRecorder()
        if prefs.resetActOnQuit {
            prefs.act = false
        }
        guard worker != nil else { return .terminateNow }
        quitting = true
        stop()
        return .terminateLater
    }
}

let app = NSApplication.shared
let delegate = Delegate()
app.delegate = delegate
app.setActivationPolicy(.accessory)
#if APP_TEST || DOCK_TEST
testApp(delegate)
#else
app.run()
#endif
