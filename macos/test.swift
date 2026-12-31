import AppKit

// Native automated checks for the Silent Dive status bar app (compiled into a temporary executable).
func testApp(_ delegate: Delegate) {
    KeychainStore.useMemoryOnly = true
    precondition(NSApp.activationPolicy() == .accessory, "Silent Dive must run as a status bar (.accessory) app, not in the Dock")

    delegate.installStatusItem()
    precondition(delegate.statusItem != nil, "Status item must be created")
    precondition(delegate.statusItem?.button?.image?.isTemplate == true, "Status bar icon must be a template image")

    let tmpHome = URL(fileURLWithPath: NSTemporaryDirectory()).appending(path: "sd-app-test-\(UUID().uuidString)")
    try! FileManager.default.createDirectory(at: tmpHome, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: tmpHome) }

    let domain = "com.johntomlinsonn.SilentDive.test.\(UUID().uuidString)"
    let ud = UserDefaults(suiteName: domain)!
    defer { ud.removePersistentDomain(forName: domain) }

    let prefs = Preferences(home: tmpHome, defaults: ud)
    prefs.provider = "off"
    prefs.participant = "default"
    prefs.extra = false
    prefs.free = false
    prefs.askLevel = "balanced"
    prefs.blockedApps = []
    precondition(prefs.arguments == ["--participant", "default", "--ask", "balanced", "--no-planner"])

    // Menu & Quiet Ink floating status panel checks
    precondition(delegate.menu().item(withTitle: "Activate")?.target === delegate)
    let statusPanel = delegate.ensureStatusPanel()
    precondition(statusPanel.canBecomeKey, "Status panel must be able to become key")
    precondition(statusPanel.styleMask.contains(.nonactivatingPanel), "Status panel must be a non-activating panel for instant first-click")
    precondition(statusPanel.contentView?.acceptsFirstMouse(for: nil) == true, "Status panel must accept first mouse clicks")
    delegate.positionStatusPanel()
    precondition(statusPanel.frame.width >= 348 && statusPanel.frame.height >= 240)

    // Non-blocking Quiet Ink dialog panel check (never freezes the app with runModal)
    var confirmed = false
    delegate.showDialog(
        doodle: .confirm,
        title: "Test dialog?",
        detail: "Verify non-blocking Quiet Ink panel",
        accent: Paper.ochre,
        primary: "Confirm",
        secondary: "Cancel",
        onPrimary: { confirmed = true }
    )
    precondition(delegate.dialogPanel != nil && delegate.dialogPanel?.canBecomeKey == true)
    precondition(delegate.dialogPanel?.styleMask.contains(.nonactivatingPanel) == true)
    delegate.dialogPanel?.onConfirm?()
    RunLoop.main.run(until: Date().addingTimeInterval(0.05))
    precondition(confirmed && delegate.dialogPanel == nil)

    // Startup Setup window (both Step 1 Provider and Step 2 Weights)
    delegate.openStartupChooser(step: .provider)
    delegate.startupWindow?.layoutIfNeeded()
    precondition((delegate.startupWindow?.contentView?.bounds.width ?? 0) >= 580)
    delegate.openStartupChooser(step: .weights)
    delegate.startupWindow?.layoutIfNeeded()
    precondition(delegate.setupNav.step == .weights)
    delegate.startupWindow?.close()

    // Lip-reader weights: starts empty (never auto-downloaded), then supports importing user weights
    precondition(!prefs.weightStatus.hasBaseWeights)
    let srcDir = tmpHome.appending(path: "ImportSource")
    try! FileManager.default.createDirectory(at: srcDir, withIntermediateDirectories: true)
    for name in ["chaplin.pth", "chaplin.json", "lm.pth", "lm.json", "tuned-alice.pth", "tuned-alice.json"] {
        try! Data("stub".utf8).write(to: srcDir.appending(path: name))
    }
    let imported = prefs.importWeights(from: [srcDir])
    precondition(imported.ok, "Expected weight import to succeed: \(imported.message)")
    precondition(prefs.weightStatus.hasBaseWeights)
    precondition(prefs.weightStatus.isProfileTuned("alice"))
    precondition(prefs.participant == "alice")
    prefs.participant = "default"

    // Settings window across all 4 tabs
    for tab in SettingsTab.allCases {
        delegate.openSettings(tab: tab)
        delegate.settingsWindow?.layoutIfNeeded()
        precondition((delegate.settingsWindow?.contentView?.bounds.width ?? 0) >= 640)
    }
    delegate.settingsWindow?.close()

    // Ask levels, blocked apps, speed, extra flags, instructions persistence
    prefs.extra = true
    prefs.free = true
    prefs.saveTakes = true
    prefs.askLevel = "relaxed"
    prefs.addBlockedApp("1Password")
    prefs.addBlockedApp("Terminal")
    prefs.instructions = "Use Apple Mail for email."
    let args = prefs.arguments
    precondition(args.contains("--no-planner"))
    precondition(args.contains("--free-text"))
    precondition(args.contains("--more-commands"))
    precondition(args.contains("--save-takes"))
    precondition(args.contains("--no-trust-checks"))
    precondition(args.contains("--ask") && args.contains("relaxed"))
    precondition(args.contains("--block-app") && args.contains("1Password") && args.contains("Terminal"))

    // Reload from runs/config.json + runs/instructions.txt
    let freshUD = UserDefaults(suiteName: domain + ".reload")!
    defer { freshUD.removePersistentDomain(forName: domain + ".reload") }
    let reloaded = Preferences(home: tmpHome, defaults: freshUD)
    precondition(reloaded.askLevel == "relaxed")
    precondition(reloaded.blockedApps == ["1Password", "Terminal"])
    precondition(reloaded.instructions == "Use Apple Mail for email.")

    // Universal provider environment & key isolation checks
    prefs.setAPIKey("sk-openrouter-test", for: "openrouter")
    prefs.setAPIKey("sk-openai-test", for: "openai")
    prefs.setAPIKey("sk-anthropic-test", for: "anthropic")
    prefs.setAPIKey("sk-gemini-test", for: "gemini")
    prefs.baseURLs["openai-compatible"] = "https://gateway.example.com/v1"
    prefs.models["openai"] = "gpt-4.1-mini"

    for spec in allProviders where spec.id != "off" {
        prefs.provider = spec.id
        let env = prefs.environment()
        precondition(env["SILENT_DIVE_BRAIN"] == spec.id)
        precondition(env["SILENT_DIVE_APP"] == "1")
        precondition((env["OPENROUTER_API_KEY"] != nil) == (spec.id == "openrouter"))
        precondition((env["OPENAI_API_KEY"] != nil) == (spec.id == "openai"))
        precondition((env["ANTHROPIC_API_KEY"] != nil) == (spec.id == "anthropic"))
        precondition((env["GEMINI_API_KEY"] != nil) == (spec.id == "gemini"))
        if spec.id == "openai" {
            precondition(env["SILENT_DIVE_MODEL"] == "gpt-4.1-mini")
        }
        if spec.id == "openai-compatible" {
            precondition(env["SILENT_DIVE_BASE_URL"] == "https://gateway.example.com/v1")
        }
    }

    // Worker lifecycle checks
    let task = Process()
    task.executableURL = URL(fileURLWithPath: "/bin/sleep")
    task.arguments = ["15"]
    try! task.run()
    delegate.worker = task
    delegate.appState.starting = true
    precondition(delegate.menu().item(withTitle: "Deactivate") != nil)
    delegate.update("Hold right Option, mouth a request", false)
    precondition(delegate.status == "Active · Dry run")
    precondition(delegate.appState.running && !delegate.appState.starting)
    delegate.stop()
    task.waitUntilExit()
    precondition(task.terminationReason == .uncaughtSignal)
    delegate.finished()
    precondition(delegate.status == "Inactive" && delegate.worker == nil && !delegate.appState.running)

    // Onboarding: reads the recorder's state, and counts saved phrases from what is left
    let json = #"{"at":3,"total":20,"left":17,"kind":"onboard","mode":"mouthed","phrase":"hi","take":1,"redo":true,"ready":true,"can_tune":true,"message":"Saved.","tuning":false,"tuned":false,"log":"","progress":null,"eta":null,"test":["hi"]}"#
    let onboarding = OnboardingModel(profile: "me", replaces: false, port: freeLocalPort())
    onboarding.server = try! JSONDecoder().decode(RecorderState.self, from: Data(json.utf8))
    precondition(onboarding.saved == 3 && !onboarding.canRecord, "No recording without a camera")
    delegate.onboarding = OnboardingWindow(model: onboarding, prefs: prefs)
    precondition((delegate.onboarding?.window.frame.width ?? 0) >= 560)
    delegate.stopRecorder()
    precondition(delegate.onboarding == nil)

    print("Status bar app checks passed")
}
