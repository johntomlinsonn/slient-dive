// The onboarding window: record the short phrase set and train on it, without leaving Silent Dive.
// It drives the same local recorder as the browser page (`silent_dive.record --kind onboard`).
import AVFoundation
import AppKit
import CoreAudio
import SwiftUI

struct RecorderState: Decodable, Equatable {
    var at, total, left: Int
    var phrase: String?
    var redo, ready, tuning, tuned: Bool
    var message, log: String
    var progress: Double? = nil
    var eta: Int? = nil
    var test: [String] = []
}

struct TestTake: Decodable, Equatable {
    var message: String
    var heard: String? = nil
    var right: Int? = nil
    var of: Int? = nil
}

/// A port nothing listens on, so that we never talk to some other recorder.
func freeLocalPort() -> UInt16 {
    let fd = socket(AF_INET, SOCK_STREAM, 0)
    defer { close(fd) }
    var address = sockaddr_in()
    address.sin_family = sa_family_t(AF_INET)
    address.sin_addr.s_addr = inet_addr("127.0.0.1")
    var size = socklen_t(MemoryLayout<sockaddr_in>.size)
    let ok = withUnsafeMutablePointer(to: &address) {
        $0.withMemoryRebound(to: sockaddr.self, capacity: 1) { bind(fd, $0, size) == 0 && getsockname(fd, $0, &size) == 0 }
    }
    return ok ? UInt16(bigEndian: address.sin_port) : 8767
}

final class OnboardingModel: NSObject, ObservableObject, AVCaptureFileOutputRecordingDelegate {
    static let phrases = 20
    static let enough = 15  // fewer takes than this make a poor reader

    @Published var server: RecorderState?
    @Published var note = ""
    @Published var cameraOn = false
    @Published var recording = false
    @Published var busy = false
    @Published var testing = false
    @Published var testAt = 0
    @Published var right = 0
    @Published var total = 0
    @Published var lastHeard = ""
    @Published var readingSince: Date?

    let profile: String
    let replaces: Bool
    let session = AVCaptureSession()
    private let output = AVCaptureMovieFileOutput()
    private let port: UInt16
    private var poller: Timer?
    private var configured = false
    private var calibrating = false
    private var tries = 0  // per camera opening, so a dead microphone does not loop
    var onTrained: () -> Void = {}

    init(profile: String, replaces: Bool, port: UInt16) {
        self.profile = profile
        self.replaces = replaces
        self.port = port
    }

    var saved: Int { server.map { Self.phrases - $0.left } ?? 0 }
    var training: Bool { server?.tuning ?? false }
    var trained: Bool { server?.tuned ?? false }
    var testPhrase: String? { server.flatMap { testAt < $0.test.count ? $0.test[testAt] : nil } }
    var score: Int? { total > 0 ? Int((100 * Double(right) / Double(total)).rounded()) : nil }
    var canRecord: Bool {
        guard cameraOn && !busy && !training else { return false }
        return testing ? testPhrase != nil : server?.ready == true && server?.phrase != nil
    }

    func beginTest() {
        testing = true
        testAt = 0
        right = 0
        total = 0
        lastHeard = ""
        note = ""
        if !cameraOn { openCamera() }
    }

    func skipTest() {
        testAt += 1
        note = ""
    }

    private func check(_ video: Data) {
        readingSince = Date()
        note = ""
        var request = URLRequest(url: URL(string: "http://127.0.0.1:\(port)/test?\(testAt)")!)
        request.httpMethod = "POST"
        request.httpBody = video
        request.timeoutInterval = 300  // the first one loads the models
        URLSession.shared.dataTask(with: request) { data, _, _ in
            let take = data.flatMap { try? JSONDecoder().decode(TestTake.self, from: $0) }
            DispatchQueue.main.async {
                self.busy = false
                self.readingSince = nil
                guard let take, let right = take.right, let of = take.of else {
                    self.note = take?.message ?? "The reader is not answering."
                    return
                }
                self.right += right
                self.total += of
                self.lastHeard = "“\(take.heard ?? "")” · \(right) of \(of) words"
                self.testAt += 1
            }
        }.resume()
    }

    func start() {
        poller = Timer.scheduledTimer(withTimeInterval: 0.7, repeats: true) { [weak self] _ in self?.poll() }
        openCamera()
    }

    func stop() {
        poller?.invalidate()
        poller = nil
        closeCamera()
    }

    func openCamera() {
        tries = 0
        AVCaptureDevice.requestAccess(for: .video) { video in
            AVCaptureDevice.requestAccess(for: .audio) { audio in
                DispatchQueue.main.async {
                    guard video, audio else {
                        self.note = "Allow Camera and Microphone for Silent Dive in System Settings > Privacy & Security."
                        // macOS asks only once, so after a "no" the settings page is the way back.
                        let pane = video ? "Privacy_Microphone" : "Privacy_Camera"
                        NSWorkspace.shared.open(URL(string: "x-apple.systempreferences:com.apple.preference.security?\(pane)")!)
                        return
                    }
                    self.configure()
                    guard self.configured else { return }
                    DispatchQueue.global().async {
                        self.session.startRunning()
                        DispatchQueue.main.async { self.cameraOn = self.session.isRunning }
                    }
                }
            }
        }
    }

    private func configure() {
        guard !configured else { return }
        session.beginConfiguration()
        defer { session.commitConfiguration() }
        session.sessionPreset = .hd1280x720
        for type in [AVMediaType.video, .audio] {
            guard let device = type == .audio ? Self.microphone() : AVCaptureDevice.default(for: type),
                  let input = try? AVCaptureDeviceInput(device: device), session.canAddInput(input) else {
                note = type == .video ? "No camera found." : "No microphone found."
                return
            }
            session.addInput(input)
        }
        guard session.canAddOutput(output) else { return }
        session.addOutput(output)
        configured = true
    }

    /// The Mac's own microphone when it has one: earbuds cut silence to nothing, which reads as no microphone.
    static func microphone() -> AVCaptureDevice? {
        AVCaptureDevice.DiscoverySession(deviceTypes: [.microphone], mediaType: .audio, position: .unspecified)
            .devices.first { UInt32(bitPattern: $0.transportType) == kAudioDeviceTransportTypeBuiltIn }
            ?? AVCaptureDevice.default(for: .audio)
    }

    func closeCamera() {
        if output.isRecording { output.stopRecording() }
        if session.isRunning { session.stopRunning() }
        cameraOn = false
        recording = false
    }

    private func poll() {
        send("/state") { state in
            // The room's noise is measured once the camera and the recorder are both there.
            if !self.testing && self.cameraOn && !state.ready && !state.tuning && self.tries < 3 && !self.output.isRecording {
                self.calibrate()
            }
        }
    }

    private func calibrate() {
        calibrating = true
        tries += 1
        note = "Stay quiet for a moment…"
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.6) {
            guard self.cameraOn else { self.calibrating = false; return }
            self.record()
            DispatchQueue.main.asyncAfter(deadline: .now() + 1.2) { self.output.stopRecording() }
        }
    }

    private func record() {
        let file = FileManager.default.temporaryDirectory.appending(path: "sd-take-\(UUID().uuidString).mov")
        output.startRecording(to: file, recordingDelegate: self)
    }

    func startTake() {
        guard canRecord, !output.isRecording else { return }
        recording = true
        note = ""
        record()
    }

    func endTake() {
        guard recording else { return }
        busy = true
        note = "Checking and saving…"
        output.stopRecording()
    }

    func fileOutput(_ o: AVCaptureFileOutput, didFinishRecordingTo url: URL, from: [AVCaptureConnection], error: Error?) {
        let data = try? Data(contentsOf: url)
        try? FileManager.default.removeItem(at: url)  // the recorder keeps what it accepts; we keep nothing
        DispatchQueue.main.async {
            let action = self.calibrating ? "noise" : "take"
            // A take cut off by closing the camera is dropped.
            let wanted = self.calibrating || self.busy
            self.recording = false
            guard wanted, self.cameraOn, let data else {
                self.calibrating = false
                self.busy = false
                return
            }
            if self.testing { self.check(data) } else { self.act(action, data) }
        }
    }

    func act(_ action: String, _ body: Data = Data()) {
        guard let at = server?.at else { return }
        busy = true
        send("/\(action)?\(at)", body: body) { state in
            self.note = state.message
            self.busy = false
            self.calibrating = false
        } failed: {
            self.note = "The recorder is not answering."
            self.busy = false
            self.calibrating = false
        }
    }

    private func send(_ path: String, body: Data? = nil, done: @escaping (RecorderState) -> Void, failed: @escaping () -> Void = {}) {
        var request = URLRequest(url: URL(string: "http://127.0.0.1:\(port)\(path)")!)
        if let body { request.httpMethod = "POST"; request.httpBody = body }
        URLSession.shared.dataTask(with: request) { data, _, _ in
            let state = data.flatMap { try? JSONDecoder().decode(RecorderState.self, from: $0) }
            DispatchQueue.main.async {
                guard let state else { return failed() }
                let wasTraining = self.training
                self.server = state
                if state.tuning && self.cameraOn { self.closeCamera() }  // nothing left to film
                if wasTraining && !state.tuning {
                    if state.tuned { self.onTrained() } else {
                        self.note = "Training failed. A copy of your earlier reader is in the runs folder."
                        self.openCamera()
                    }
                }
                done(state)
            }
        }.resume()
    }
}

private struct CameraPreview: NSViewRepresentable {
    let session: AVCaptureSession

    func makeNSView(context: Context) -> NSView {
        let view = NSView()
        let layer = AVCaptureVideoPreviewLayer(session: session)
        layer.videoGravity = .resizeAspectFill
        layer.connection?.automaticallyAdjustsVideoMirroring = false
        layer.connection?.isVideoMirrored = true  // a mirror, as people expect
        view.layer = layer
        view.wantsLayer = true
        return view
    }

    func updateNSView(_ view: NSView, context: Context) {}
}

struct OnboardingView: View {
    @ObservedObject var model: OnboardingModel
    /// What the app knows before the recorder answers, such as "Installing…".
    @ObservedObject var prefs: Preferences
    let close: () -> Void

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            HStack(spacing: 12) {
                DoodleIcon(doodle: doodle, pens: Paper.pens).frame(width: 40, height: 40)
                VStack(alignment: .leading, spacing: 2) {
                    Text(verbatim: "Teach Silent Dive your lips")
                        .font(.system(size: 17, weight: .semibold)).foregroundStyle(Paper.ink)
                    Text(verbatim: "\(OnboardingModel.phrases) short phrases, mouthed without sound. Everything stays on this Mac.")
                        .font(.system(size: 12)).foregroundStyle(Paper.secondary)
                }
                Spacer()
                InkPill(text: "Profile · \(model.profile)")
            }
            camera
            InkCard {
                Text(verbatim: headline)
                    .font(.system(size: 18, weight: .semibold)).foregroundStyle(Paper.ink)
                    .fixedSize(horizontal: false, vertical: true)
                Text(verbatim: detail)
                    .font(.system(size: 12)).foregroundStyle(Paper.secondary)
                    .fixedSize(horizontal: false, vertical: true)
                GeometryReader { space in
                    Capsule().fill(Paper.well)
                    Capsule().fill(Paper.sage)
                        .frame(width: space.size.width * fraction)
                }
                .frame(height: 5)
                .accessibilityElement()
                .accessibilityLabel(barLabel)
            }
            TimelineView(.periodic(from: .now, by: 1)) { clock in
                Text(verbatim: waiting(at: clock.date) ?? message)
            }
                .font(.system(size: 12)).foregroundStyle(Paper.ochre)
                .lineLimit(2).frame(maxWidth: .infinity, minHeight: 30, alignment: .topLeading)
            controls
        }
        .padding(22)
        .frame(width: 560)
        .background(Paper.surface)
    }

    private var camera: some View {
        let shape = RoundedRectangle(cornerRadius: 12, style: .continuous)
        return ZStack(alignment: .topLeading) {
            shape.fill(Paper.well)
            if model.cameraOn { CameraPreview(session: model.session) }
            InkPill(
                text: model.recording ? "● Recording" : (model.cameraOn ? "Camera and mic on" : "Camera off"),
                tint: model.recording ? Paper.rose : Paper.ink, fillOpacity: 0.16
            )
            .background(Capsule().fill(Paper.surface))
            .padding(10)
        }
        .frame(height: 290)
        .clipShape(shape)
        .overlay(shape.strokeBorder(model.recording ? Paper.rose : Paper.edge, lineWidth: model.recording ? 2 : 0.75))
    }

    private var fraction: CGFloat {
        if model.testing { return CGFloat(model.testAt) / CGFloat(max(model.server?.test.count ?? 1, 1)) }
        if model.training { return CGFloat(model.server?.progress ?? 0.04) }
        return model.trained ? 1 : CGFloat(model.saved) / CGFloat(OnboardingModel.phrases)
    }

    private var barLabel: String {
        if model.training { return "Training \(Int(fraction * 100)) percent done" }
        if model.testing { return "\(model.testAt) phrases tested" }
        return "\(model.saved) of \(OnboardingModel.phrases) saved"
    }

    private var doodle: Doodle {
        if model.testing { return model.readingSince != nil ? .thinking : (model.testPhrase == nil && model.server != nil ? .done : .ready) }
        if model.trained { return .done }
        if model.training { return .thinking }
        if model.server == nil { return .starting }
        return model.recording ? .listening : .ready
    }

    private var headline: String {
        guard let state = model.server else { return "Getting ready…" }
        if model.testing {
            if let phrase = model.testPhrase { return phrase }
            return model.score.map { "\($0)% of words read right" } ?? "No phrase was tested."
        }
        if state.tuned { return "Done. Silent Dive now reads you." }
        if state.tuning { return "Training on this Mac…" }
        return state.phrase ?? "All phrases recorded."
    }

    private var detail: String {
        guard let state = model.server else {
            return prefs.recorderStatus.isEmpty ? "The first time can take a few minutes." : prefs.recorderStatus
        }
        if model.testing {
            let sofar = model.score.map { " So far \($0)% of words." } ?? ""
            if model.testPhrase == nil {
                return "\(model.right) of \(model.total) words, on phrases it was not trained on. Silent Dive's known commands are easier than this."
            }
            return "Test \(model.testAt + 1) of \(state.test.count). Hold Space and mouth it.\(sofar)"
        }
        if state.tuned { return "Test it to see how well it reads you. Deactivate and activate Silent Dive again if it was running." }
        if state.tuning {
            let left = state.eta.map { "About \($0) seconds left" } ?? "Working"
            return "\(left) · \(Int((state.progress ?? 0) * 100))%. You can close this window; training goes on."
        }
        if state.phrase == nil { return "\(model.saved) saved. Train when you are ready." }
        return "Phrase \(state.at + 1) of \(state.total). Hold Space, mouth it silently, let go."
    }

    private func waiting(at now: Date) -> String? {
        guard let since = model.readingSince else { return nil }
        let seconds = max(0, Int(now.timeIntervalSince(since)))
        return "Reading your lips… \(seconds)s" + (model.total == 0 ? ". The first time loads the reader, up to a minute." : "")
    }

    private var message: String {
        if !model.note.isEmpty { return model.note }
        if model.testing { return model.lastHeard.isEmpty ? "" : "Read \(model.lastHeard)" }
        if model.replaces && !model.trained {
            return "Training replaces the reader you have for “\(model.profile)”. A .bak copy is kept in the runs folder."
        }
        return ""
    }

    private var controls: some View {
        HStack(spacing: 8) {
            if model.trained && !model.testing {
                Spacer()
                InkButton(title: "Done", solid: false, action: close)
                InkButton(title: "Test accuracy", key: "↩", solid: true) { model.beginTest() }.keyboardShortcut(.defaultAction)
            } else if model.testing && model.testPhrase == nil && model.server != nil {
                Spacer()
                InkButton(title: "Test again", solid: false) { model.beginTest() }
                InkButton(title: "Done", key: "↩", solid: true, action: close).keyboardShortcut(.defaultAction)
            } else {
                Text(verbatim: model.recording ? "Release to stop" : "Hold to record")
                    .font(.system(size: 13, weight: .semibold))
                    .foregroundStyle(Paper.surface)
                    .padding(.horizontal, 16).frame(height: 30)
                    .background(RoundedRectangle(cornerRadius: 7, style: .continuous).fill(model.recording ? Paper.rose : Paper.ink))
                    .opacity(model.canRecord || model.recording ? 1 : 0.45)
                    .gesture(DragGesture(minimumDistance: 0)
                        .onChanged { _ in model.startTake() }
                        .onEnded { _ in model.endTake() })
                    .accessibilityAddTraits(.isButton)
                    .accessibilityAction { model.recording ? model.endTake() : model.startTake() }
                if model.testing {
                    InkButton(title: "Skip", solid: false, disabled: model.busy) { model.skipTest() }
                    Spacer()
                } else {
                    InkButton(title: "Redo", solid: false, disabled: model.busy || model.training || model.server?.redo != true) {
                        model.act("redo")
                    }
                    InkButton(title: "Skip", solid: false, disabled: model.busy || model.training || model.server?.phrase == nil) {
                        model.act("skip")
                    }
                    Spacer()
                    InkButton(
                        title: model.training ? "Training…" : "Train",
                        solid: model.saved >= OnboardingModel.enough,
                        disabled: model.busy || model.training || model.saved < OnboardingModel.enough
                    ) { model.act("tune") }
                }
            }
        }
    }
}

/// Owns the window: Space records while it is in front, and closing it turns the camera off.
final class OnboardingWindow: NSObject, NSWindowDelegate {
    let model: OnboardingModel
    let window: NSWindow
    private var keys: Any?
    /// Called once the recorder is no longer needed.
    var onFinished: () -> Void = {}

    init(model: OnboardingModel, prefs: Preferences) {
        self.model = model
        window = NSWindow(contentRect: .zero, styleMask: [.titled, .closable], backing: .buffered, defer: false)
        super.init()
        let view = NSHostingView(rootView: OnboardingView(model: model, prefs: prefs) { [weak self] in self?.window.close() })
        window.contentView = view
        window.setContentSize(view.fittingSize)
        window.title = "Silent Dive"
        window.titlebarAppearsTransparent = true
        window.backgroundColor = NSColor(Paper.surface)
        window.isReleasedWhenClosed = false
        window.delegate = self
        window.center()
    }

    func show() {
        if keys == nil {
            keys = NSEvent.addLocalMonitorForEvents(matching: [.keyDown, .keyUp]) { [weak self] event in
                guard let self, event.window === self.window, event.keyCode == 49 else { return event }  // Space
                if event.type == .keyUp { self.model.endTake() } else if !event.isARepeat { self.model.startTake() }
                return nil
            }
            model.start()
        }
        window.makeKeyAndOrderFront(nil)
    }

    func windowDidResignKey(_ notification: Notification) { model.endTake() }

    func windowWillClose(_ notification: Notification) {
        if let keys { NSEvent.removeMonitor(keys) }
        keys = nil
        if model.training {
            model.closeCamera()  // keep polling: training goes on, and reopening shows it
        } else {
            model.stop()
            onFinished()
        }
    }

    func stop() {
        if let keys { NSEvent.removeMonitor(keys) }
        keys = nil
        model.stop()
        window.delegate = nil
        window.close()
    }
}
