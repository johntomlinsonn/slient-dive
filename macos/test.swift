import AppKit

// Compile into a temporary test executable with its own defaults domain.
func testDock(_ delegate: Delegate) {
    let prefs = delegate.prefs
    prefs.provider = "off"
    prefs.participant = "default"
    prefs.extra = false
    prefs.free = false
    precondition(prefs.arguments == ["--participant", "default", "--no-planner"])
    precondition(delegate.menu().item(withTitle: "Activate")?.target === delegate)
    delegate.settings()
    delegate.window?.layoutIfNeeded()
    NSLog("Settings bounds %@", NSStringFromRect(delegate.window!.contentView!.bounds))
    precondition(delegate.window?.contentView?.bounds.width == 470)
    prefs.extra = true
    prefs.free = true
    precondition(prefs.arguments.suffix(2) == ["--free-text", "--more-commands"])
    prefs.key = "test-only"
    for provider in providers.dropFirst() {
        prefs.provider = provider
        let env = prefs.environment()
        precondition(env["SILENT_DIVE_BRAIN"] == provider)
        precondition((env["OPENROUTER_API_KEY"] != nil) == (provider == "openrouter"))
        precondition(prefs.arguments == ["--participant", "default", "--more-commands"])
        precondition(Preferences().provider == provider)
    }
    delegate.window?.close()
    let task = Process()
    task.executableURL = URL(fileURLWithPath: "/bin/sleep")
    task.arguments = ["15"]
    try! task.run()
    delegate.worker = task
    precondition(delegate.menu().item(withTitle: "Deactivate") != nil)
    delegate.update("Hold right Option, mouth a request", false)
    precondition(delegate.status == "Active · Dry run")
    delegate.stop()
    task.waitUntilExit()
    precondition(task.terminationReason == .uncaughtSignal)
    delegate.finished()
    precondition(delegate.status == "Inactive" && delegate.worker == nil)
    print("Dock checks passed")
}
