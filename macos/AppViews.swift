// Quiet Ink UI for the status bar popover, startup provider chooser, settings window, and confirmation sheets.
// Uses @StateObject + ObservableObject holders (never @State) so it builds cleanly with Apple's CLT and macOS 27 SDK.
import AppKit
import SwiftUI

enum SettingsTab: String, CaseIterable, Identifiable {
    case provider = "Provider"
    case behavior = "Actions & Speed"
    case safety = "Safety & Asking"
    case system = "Reader & Weights"

    var id: String { rawValue }

    var symbol: String {
        switch self {
        case .provider: "cpu"
        case .behavior: "gauge.with.needle"
        case .safety: "shield"
        case .system: "waveform.and.mic"
        }
    }
}

enum SetupStep: String, CaseIterable, Identifiable {
    case provider = "provider"
    case weights = "weights"
    var id: String { rawValue }
}

final class SetupNavState: ObservableObject {
    @Published var step: SetupStep = .provider
}

final class AppState: ObservableObject {
    @Published var running = false
    @Published var starting = false
    @Published var stopping = false
    @Published var acting = false
    @Published var statusText = "Inactive"
    @Published var lastError = ""
    @Published var devMode = RuntimePaths.isDevMode

    var doodle: Doodle {
        if !lastError.isEmpty && !running && !starting { return .unsure }
        if stopping { return .stopped }
        if starting { return .starting }
        if running { return .acting }
        return .ready
    }

    var accentColor: Color? {
        if !lastError.isEmpty && !running && !starting { return Paper.rose }
        if starting || stopping { return Paper.ochre }
        if running { return acting ? Paper.ochre : Paper.sage }
        return nil
    }
}

final class AppActions {
    var toggle: () -> Void = {}
    var restart: () -> Void = {}
    var openSettings: (SettingsTab) -> Void = { _ in }
    var openChooser: (SetupStep) -> Void = { _ in }
    var closeChooser: () -> Void = {}
    var saveAndActivate: () -> Void = {}
    var importWeights: () -> Void = {}
    var downloadBaseWeights: () -> Void = {}
    var cancelWeightDownload: () -> Void = {}
    var startRecorder: (String) -> Void = { _ in }
    var stopRecorder: () -> Void = {}
    var showOnboarding: () -> Void = {}
    var testAccuracy: (String) -> Void = { _ in }
    var quit: () -> Void = {}
    var revealDataFolder: () -> Void = {}
    var openPrivacyPane: (String) -> Void = { _ in }
}

// MARK: - Quiet Ink primitives

struct InkRule: View {
    var body: some View {
        Rectangle().fill(Paper.edge).frame(height: 0.75)
    }
}

struct InkPill: View {
    let text: String
    var tint: Color = Paper.secondary
    var fillOpacity: Double = 0.11

    var body: some View {
        Text(verbatim: text)
            .font(.system(size: 11, weight: .medium))
            .foregroundStyle(tint)
            .padding(.horizontal, 8)
            .padding(.vertical, 3)
            .background(Capsule().fill(tint.opacity(fillOpacity)))
            .fixedSize()
    }
}

struct InkCard<Content: View>: View {
    let content: Content
    init(@ViewBuilder content: () -> Content) { self.content = content() }

    var body: some View {
        let shape = RoundedRectangle(cornerRadius: 11, style: .continuous)
        VStack(alignment: .leading, spacing: 10) {
            content
        }
        .padding(14)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(shape.fill(Paper.elevated))
        .overlay(shape.strokeBorder(Paper.edge, lineWidth: 0.75))
    }
}

struct InkToggle: View {
    let isOn: Bool
    let action: () -> Void

    var body: some View {
        Button(action: action) {
            ZStack(alignment: isOn ? .trailing : .leading) {
                Capsule()
                    .fill(isOn ? Paper.ink : Paper.ink.opacity(0.18))
                    .frame(width: 34, height: 19)
                Circle()
                    .fill(Paper.surface)
                    .frame(width: 15, height: 15)
                    .padding(2)
                    .shadow(color: .black.opacity(0.16), radius: 1, y: 0.5)
            }
            .contentShape(Capsule())
        }
        .buttonStyle(.plain)
        .accessibilityAddTraits(.isButton)
        .accessibilityValue(isOn ? "On" : "Off")
    }
}

struct InkToggleRow: View {
    let title: String
    let subtitle: String
    let isOn: Bool
    let action: () -> Void

    var body: some View {
        HStack(alignment: .top, spacing: 12) {
            VStack(alignment: .leading, spacing: 2) {
                Text(verbatim: title)
                    .font(.system(size: 13, weight: .medium))
                    .foregroundStyle(Paper.ink)
                if !subtitle.isEmpty {
                    Text(verbatim: subtitle)
                        .font(.system(size: 11.5))
                        .foregroundStyle(Paper.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }
            Spacer(minLength: 8)
            InkToggle(isOn: isOn, action: action)
                .padding(.top, 2)
        }
    }
}

struct InkSegmentOption: Identifiable, Hashable {
    let id: String
    let label: String
}

struct InkSegmented: View {
    let options: [InkSegmentOption]
    let selection: String
    let onSelect: (String) -> Void

    var body: some View {
        let outer = RoundedRectangle(cornerRadius: 8, style: .continuous)
        HStack(spacing: 3) {
            ForEach(options) { opt in
                let active = opt.id == selection
                let inner = RoundedRectangle(cornerRadius: 6, style: .continuous)
                Button { onSelect(opt.id) } label: {
                    Text(verbatim: opt.label)
                        .font(.system(size: 12, weight: active ? .semibold : .medium))
                        .foregroundStyle(active ? Paper.surface : Paper.ink)
                        .frame(maxWidth: .infinity)
                        .frame(height: 27)
                        .background(inner.fill(active ? Paper.ink : Color.clear))
                        .contentShape(inner)
                }
                .buttonStyle(.plain)
            }
        }
        .padding(3)
        .background(outer.fill(Paper.well))
        .overlay(outer.strokeBorder(Paper.edge, lineWidth: 0.75))
    }
}

struct InkTextField: View {
    let placeholder: String
    @Binding var text: String
    var monospaced: Bool = false

    var body: some View {
        let shape = RoundedRectangle(cornerRadius: 7, style: .continuous)
        TextField(placeholder, text: $text)
            .textFieldStyle(.plain)
            .font(monospaced ? .system(size: 12.5, design: .monospaced) : .system(size: 13))
            .foregroundStyle(Paper.ink)
            .padding(.horizontal, 10)
            .frame(height: 30)
            .background(shape.fill(Paper.surface))
            .overlay(shape.strokeBorder(Paper.edge, lineWidth: 0.75))
    }
}

struct InkSecureInput: View {
    let placeholder: String
    @Binding var text: String
    @StateObject private var reveal = Flag()

    var body: some View {
        let shape = RoundedRectangle(cornerRadius: 7, style: .continuous)
        HStack(spacing: 6) {
            if reveal.on {
                TextField(placeholder, text: $text)
                    .textFieldStyle(.plain)
                    .font(.system(size: 12.5, design: .monospaced))
                    .foregroundStyle(Paper.ink)
            } else {
                SecureField(placeholder, text: $text)
                    .textFieldStyle(.plain)
                    .font(.system(size: 12.5, design: .monospaced))
                    .foregroundStyle(Paper.ink)
            }
            Button { reveal.on.toggle() } label: {
                Image(systemName: reveal.on ? "eye.slash" : "eye")
                    .font(.system(size: 11.5))
                    .foregroundStyle(Paper.hint)
            }
            .buttonStyle(.plain)
            .accessibilityLabel(reveal.on ? "Hide API key" : "Show API key")
        }
        .padding(.horizontal, 10)
        .frame(height: 30)
        .background(shape.fill(Paper.surface))
        .overlay(shape.strokeBorder(Paper.edge, lineWidth: 0.75))
    }
}

// MARK: - Universal OpenCode-style Provider Picker (shared by Startup Chooser & Settings)

final class ProviderPickerState: ObservableObject {
    @Published var query = ""
    @Published var category: ProviderCategory = .all
}

struct ProviderPickerPanel: View {
    @ObservedObject var prefs: Preferences
    @StateObject private var ui = ProviderPickerState()
    var compactListHeight: CGFloat = 178

    private var filteredProviders: [ProviderSpec] {
        let q = ui.query.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return allProviders.filter { spec in
            if ui.category != .all && spec.category != ui.category { return false }
            if q.isEmpty { return true }
            return spec.name.lowercased().contains(q)
                || spec.id.lowercased().contains(q)
                || spec.category.rawValue.lowercased().contains(q)
                || spec.hint.lowercased().contains(q)
        }
    }

    private var modelSuggestions: [String] {
        let fetched = prefs.discoveredModels[prefs.provider] ?? []
        let base = fetched.isEmpty ? prefs.currentSpec.suggestedModels : fetched
        return Array(base.prefix(8))
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            // Search + category filter bar
            HStack(spacing: 8) {
                let box = RoundedRectangle(cornerRadius: 7, style: .continuous)
                HStack(spacing: 6) {
                    Image(systemName: "magnifyingglass")
                        .font(.system(size: 11.5))
                        .foregroundStyle(Paper.hint)
                    TextField("Search any provider (Claude, Ollama, OpenAI, Groq, OpenCode…)", text: $ui.query)
                        .textFieldStyle(.plain)
                        .font(.system(size: 12.5))
                        .foregroundStyle(Paper.ink)
                    if !ui.query.isEmpty {
                        Button { ui.query = "" } label: {
                            Image(systemName: "xmark.circle.fill")
                                .font(.system(size: 11.5))
                                .foregroundStyle(Paper.hint)
                        }.buttonStyle(.plain)
                    }
                }
                .padding(.horizontal, 9)
                .frame(height: 29)
                .background(box.fill(Paper.elevated))
                .overlay(box.strokeBorder(Paper.edge, lineWidth: 0.75))
            }

            ScrollView(.horizontal, showsIndicators: false) {
                HStack(spacing: 6) {
                    ForEach(ProviderCategory.allCases) { cat in
                        let selected = ui.category == cat
                        let pill = Capsule()
                        Button { ui.category = cat } label: {
                            Text(verbatim: cat.rawValue)
                                .font(.system(size: 11.5, weight: selected ? .semibold : .medium))
                                .foregroundStyle(selected ? Paper.surface : Paper.secondary)
                                .padding(.horizontal, 10)
                                .padding(.vertical, 5)
                                .background(pill.fill(selected ? Paper.ink : Paper.well))
                                .overlay(pill.strokeBorder(selected ? Color.clear : Paper.edge, lineWidth: 0.75))
                        }
                        .buttonStyle(.plain)
                    }
                }
            }

            // Scrollable provider list
            let listShape = RoundedRectangle(cornerRadius: 10, style: .continuous)
            ScrollView {
                LazyVStack(spacing: 2) {
                    ForEach(filteredProviders) { spec in
                        ProviderRow(
                            spec: spec,
                            selected: prefs.provider == spec.id,
                            availability: prefs.availability[spec.id]
                        ) {
                            prefs.provider = spec.id
                            prefs.connectionCheck = nil
                            prefs.needsRestartToApply = true
                        }
                    }
                }
                .padding(5)
            }
            .frame(height: compactListHeight)
            .background(listShape.fill(Paper.elevated))
            .overlay(listShape.strokeBorder(Paper.edge, lineWidth: 0.75))

            // Selected provider configuration card
            selectedProviderCard
        }
        .onAppear { prefs.refreshAvailability() }
    }

    private var selectedProviderCard: some View {
        let spec = prefs.currentSpec
        return InkCard {
            HStack(alignment: .center, spacing: 8) {
                Text(verbatim: spec.name)
                    .font(.system(size: 14, weight: .semibold))
                    .foregroundStyle(Paper.ink)
                InkPill(text: spec.privacy, tint: spec.isLocal ? Paper.sage : Paper.ochre)
                Spacer()
                if spec.id != "off" {
                    Button {
                        prefs.testCurrentConnection()
                    } label: {
                        HStack(spacing: 5) {
                            Image(systemName: prefs.testingConnection ? "hourglass" : "bolt.horizontal")
                                .font(.system(size: 10.5))
                            Text(verbatim: prefs.testingConnection ? "Testing…" : "Test")
                                .font(.system(size: 11.5, weight: .medium))
                        }
                        .foregroundStyle(Paper.ink)
                        .padding(.horizontal, 9)
                        .padding(.vertical, 4)
                        .background(RoundedRectangle(cornerRadius: 6, style: .continuous).fill(Paper.well))
                        .overlay(RoundedRectangle(cornerRadius: 6, style: .continuous).strokeBorder(Paper.edge, lineWidth: 0.75))
                    }
                    .buttonStyle(.plain)
                    .disabled(prefs.testingConnection)
                }
            }

            Text(verbatim: spec.hint)
                .font(.system(size: 12))
                .foregroundStyle(Paper.secondary)
                .fixedSize(horizontal: false, vertical: true)

            if spec.id != "off" {
                // Model row
                VStack(alignment: .leading, spacing: 6) {
                    HStack {
                        Text(verbatim: "Model")
                            .font(.system(size: 11.5, weight: .semibold))
                            .foregroundStyle(Paper.secondary)
                        Spacer()
                        if spec.allowCustomURL || spec.category == .api || spec.id == "opencode" {
                            Button {
                                prefs.fetchModelsForCurrent()
                            } label: {
                                Text(verbatim: prefs.fetchingModels ? "Fetching…" : "Fetch models")
                                    .font(.system(size: 11, weight: .medium))
                                    .foregroundStyle(Paper.ink)
                            }
                            .buttonStyle(.plain)
                            .disabled(prefs.fetchingModels)
                        }
                    }
                    InkTextField(
                        placeholder: spec.defaultModel.isEmpty ? "Provider default (e.g. provider/model)" : "Default: \(spec.defaultModel)",
                        text: Binding(
                            get: { prefs.models[prefs.provider] ?? "" },
                            set: {
                                prefs.models[prefs.provider] = $0
                                prefs.connectionCheck = nil
                                prefs.needsRestartToApply = true
                            }
                        ),
                        monospaced: true
                    )
                    if !modelSuggestions.isEmpty {
                        ScrollView(.horizontal, showsIndicators: false) {
                            HStack(spacing: 5) {
                                ForEach(modelSuggestions, id: \.self) { m in
                                    let active = prefs.effectiveModel() == m
                                    Button {
                                        prefs.models[prefs.provider] = m
                                        prefs.connectionCheck = nil
                                        prefs.needsRestartToApply = true
                                    } label: {
                                        Text(verbatim: m)
                                            .font(.system(size: 11, design: .monospaced))
                                            .foregroundStyle(active ? Paper.surface : Paper.ink)
                                            .padding(.horizontal, 8)
                                            .padding(.vertical, 3.5)
                                            .background(Capsule().fill(active ? Paper.ink : Paper.well))
                                    }
                                    .buttonStyle(.plain)
                                }
                            }
                        }
                    }
                }

                // Base URL row (for local servers and custom/compatible endpoints)
                if spec.allowCustomURL {
                    VStack(alignment: .leading, spacing: 4) {
                        Text(verbatim: "Base URL")
                            .font(.system(size: 11.5, weight: .semibold))
                            .foregroundStyle(Paper.secondary)
                        InkTextField(
                            placeholder: spec.defaultBaseURL.isEmpty ? "https://your-endpoint.example/v1" : spec.defaultBaseURL,
                            text: Binding(
                                get: { prefs.baseURLs[prefs.provider] ?? spec.defaultBaseURL },
                                set: {
                                    prefs.baseURLs[prefs.provider] = $0
                                    prefs.connectionCheck = nil
                                    prefs.needsRestartToApply = true
                                }
                            ),
                            monospaced: true
                        )
                    }
                }

                // API key row (for API and custom providers)
                if spec.needsKey || spec.category == .custom || spec.id == "local-openai" {
                    VStack(alignment: .leading, spacing: 5) {
                        HStack {
                            Text(verbatim: spec.needsKey ? "API Key" : "API Key (optional)")
                                .font(.system(size: 11.5, weight: .semibold))
                                .foregroundStyle(Paper.secondary)
                            Spacer()
                            Button {
                                prefs.saveKeysInKeychain.toggle()
                                if prefs.saveKeysInKeychain {
                                    let current = prefs.apiKey(for: prefs.provider)
                                    if !current.isEmpty { KeychainStore.set(current, for: "api-key-\(prefs.provider)") }
                                }
                            } label: {
                                HStack(spacing: 4) {
                                    Image(systemName: prefs.saveKeysInKeychain ? "checkmark.square.fill" : "square")
                                        .font(.system(size: 11))
                                    Text(verbatim: "Save in Keychain")
                                        .font(.system(size: 11))
                                }
                                .foregroundStyle(Paper.secondary)
                            }
                            .buttonStyle(.plain)
                        }
                        InkSecureInput(
                            placeholder: spec.envKey.isEmpty ? "Paste API key" : "\(spec.envKey) or paste key",
                            text: Binding(
                                get: { prefs.apiKey(for: prefs.provider) },
                                set: {
                                    prefs.setAPIKey($0, for: prefs.provider)
                                    prefs.needsRestartToApply = true
                                }
                            )
                        )
                    }
                }

                if let check = prefs.connectionCheck {
                    HStack(spacing: 6) {
                        Image(systemName: check.ok ? "checkmark.circle.fill" : "exclamationmark.triangle.fill")
                            .font(.system(size: 12))
                            .foregroundStyle(check.ok ? Paper.sage : Paper.rose)
                        Text(verbatim: check.message)
                            .font(.system(size: 11.5))
                            .foregroundStyle(check.ok ? Paper.sage : Paper.rose)
                            .fixedSize(horizontal: false, vertical: true)
                    }
                }
            }
        }
    }
}

private struct ProviderRow: View {
    let spec: ProviderSpec
    let selected: Bool
    let availability: ProviderAvailability?
    let onSelect: () -> Void
    @StateObject private var hovering = Flag()

    var body: some View {
        let shape = RoundedRectangle(cornerRadius: 7, style: .continuous)
        Button(action: onSelect) {
            HStack(spacing: 10) {
                Circle()
                    .fill(selected ? Paper.ink : Paper.edge)
                    .frame(width: 7, height: 7)
                VStack(alignment: .leading, spacing: 1) {
                    Text(verbatim: spec.name)
                        .font(.system(size: 12.5, weight: selected ? .semibold : .medium))
                        .foregroundStyle(Paper.ink)
                    Text(verbatim: spec.privacy)
                        .font(.system(size: 11))
                        .foregroundStyle(Paper.hint)
                }
                Spacer(minLength: 6)
                if let av = availability {
                    InkPill(
                        text: av.badge,
                        tint: av.available ? Paper.sage : Paper.hint,
                        fillOpacity: av.available ? 0.13 : 0.08
                    )
                }
            }
            .padding(.horizontal, 10)
            .padding(.vertical, 7)
            .background(shape.fill(selected ? Paper.well : (hovering.on ? Paper.ink.opacity(0.04) : Color.clear)))
            .contentShape(shape)
        }
        .buttonStyle(.plain)
        .onHover { hovering.on = $0 }
    }
}

// MARK: - Status Menu Popover (Quiet Ink, lives in the Mac status bar)

final class PopoverUIState: ObservableObject {
    @Published var showingQuickSwitch = false
}

struct StatusPopoverView: View {
    @ObservedObject var prefs: Preferences
    @ObservedObject var appState: AppState
    let actions: AppActions
    var floatingCard: Bool = false
    var onLayoutChange: (() -> Void)? = nil
    @StateObject private var ui = PopoverUIState()

    private var quickProviders: [ProviderSpec] {
        var picks: [ProviderSpec] = []
        let current = prefs.currentSpec
        picks.append(current)
        for spec in allProviders where spec.id != current.id {
            if spec.featured || (prefs.availability[spec.id]?.available == true) {
                picks.append(spec)
            }
        }
        return Array(picks.prefix(8))
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            // Header matching QuietInk overlay card
            HStack(alignment: .top, spacing: 12) {
                DoodleIcon(doodle: appState.doodle, pens: Paper.pens)
                    .frame(width: 38, height: 38)
                VStack(alignment: .leading, spacing: 3) {
                    HStack(spacing: 6) {
                        Text(verbatim: "Silent Dive")
                            .font(.system(size: 14.5, weight: .semibold))
                            .foregroundStyle(Paper.ink)
                        if appState.devMode {
                            InkPill(text: "Terminal", tint: Paper.ochre)
                        }
                    }
                    Text(verbatim: appState.statusText)
                        .font(.system(size: 12.5))
                        .foregroundStyle(Paper.secondary)
                        .lineLimit(2)
                }
                Spacer(minLength: 0)
            }
            .overlay(alignment: .leading) {
                if let accent = appState.accentColor {
                    Capsule().fill(accent).frame(width: 2.5).padding(.vertical, 2).offset(x: -10)
                }
            }

            // Primary activate / deactivate action
            HStack(spacing: 8) {
                InkButton(
                    title: appState.stopping ? "Stopping…" : (appState.running || appState.starting ? "Deactivate" : "Activate"),
                    solid: true,
                    disabled: appState.stopping
                ) {
                    actions.toggle()
                }
                InkPill(
                    text: prefs.act ? "Real actions" : "Dry run",
                    tint: prefs.act ? Paper.ochre : Paper.secondary
                )
                Spacer()
            }

            if !appState.lastError.isEmpty && !appState.running && !appState.starting {
                Text(verbatim: appState.lastError)
                    .font(.system(size: 11.5))
                    .foregroundStyle(Paper.rose)
                    .lineLimit(3)
            }

            if (appState.running || appState.starting) && prefs.needsRestartToApply {
                HStack(spacing: 8) {
                    Text(verbatim: "Settings changed.")
                        .font(.system(size: 11.5, weight: .medium))
                        .foregroundStyle(Paper.ochre)
                    Spacer()
                    InkButton(title: "Restart Now", solid: false) { actions.restart() }
                }
                .padding(.horizontal, 10)
                .padding(.vertical, 7)
                .background(RoundedRectangle(cornerRadius: 8, style: .continuous).fill(Paper.ochre.opacity(0.10)))
            }

            if !prefs.weightStatus.hasBaseWeights {
                HStack(spacing: 8) {
                    VStack(alignment: .leading, spacing: 1) {
                        Text(verbatim: "Weights not set up yet")
                            .font(.system(size: 11.5, weight: .semibold))
                            .foregroundStyle(Paper.ochre)
                        Text(verbatim: "Upload, tune, or download weights.")
                            .font(.system(size: 11))
                            .foregroundStyle(Paper.secondary)
                            .fixedSize(horizontal: false, vertical: true)
                    }
                    Spacer()
                    InkButton(title: "Set Up", solid: false) { actions.openChooser(.weights) }
                }
                .padding(.horizontal, 10)
                .padding(.vertical, 8)
                .background(RoundedRectangle(cornerRadius: 8, style: .continuous).fill(Paper.ochre.opacity(0.10)))
            }

            InkRule()

            // Provider quick-switcher
            VStack(alignment: .leading, spacing: 8) {
                HStack {
                    Text(verbatim: "MODEL PROVIDER")
                        .font(.system(size: 10.5, weight: .semibold))
                        .tracking(0.6)
                        .foregroundStyle(Paper.hint)
                    Spacer()
                    Button {
                        ui.showingQuickSwitch.toggle()
                        if ui.showingQuickSwitch { prefs.refreshAvailability() }
                        DispatchQueue.main.async { onLayoutChange?() }
                    } label: {
                        HStack(spacing: 3) {
                            Text(verbatim: ui.showingQuickSwitch ? "Done" : "Change")
                                .font(.system(size: 11.5, weight: .medium))
                            Image(systemName: ui.showingQuickSwitch ? "chevron.up" : "chevron.down")
                                .font(.system(size: 9.5, weight: .semibold))
                        }
                        .foregroundStyle(Paper.ink)
                    }
                    .buttonStyle(.plain)
                }

                HStack(spacing: 8) {
                    VStack(alignment: .leading, spacing: 2) {
                        Text(verbatim: prefs.currentSpec.name)
                            .font(.system(size: 13, weight: .medium))
                            .foregroundStyle(Paper.ink)
                        let model = prefs.effectiveModel()
                        Text(verbatim: model.isEmpty ? prefs.currentSpec.privacy : model)
                            .font(.system(size: 11.5, design: model.isEmpty ? .default : .monospaced))
                            .foregroundStyle(Paper.secondary)
                            .lineLimit(1)
                    }
                    Spacer()
                    InkPill(
                        text: prefs.currentSpec.isLocal ? "Local" : "Cloud",
                        tint: prefs.currentSpec.isLocal ? Paper.sage : Paper.ochre
                    )
                }
                .padding(10)
                .background(RoundedRectangle(cornerRadius: 8, style: .continuous).fill(Paper.elevated))
                .overlay(RoundedRectangle(cornerRadius: 8, style: .continuous).strokeBorder(Paper.edge, lineWidth: 0.75))

                if ui.showingQuickSwitch {
                    VStack(spacing: 2) {
                        ForEach(quickProviders) { spec in
                            let selected = spec.id == prefs.provider
                            Button {
                                prefs.provider = spec.id
                                prefs.needsRestartToApply = true
                                ui.showingQuickSwitch = false
                                DispatchQueue.main.async { onLayoutChange?() }
                                if spec.needsKey && prefs.apiKey(for: spec.id).isEmpty {
                                    actions.openSettings(.provider)
                                }
                            } label: {
                                HStack {
                                    Text(verbatim: spec.name)
                                        .font(.system(size: 12, weight: selected ? .semibold : .regular))
                                        .foregroundStyle(Paper.ink)
                                    Spacer()
                                    if selected {
                                        Image(systemName: "checkmark")
                                            .font(.system(size: 10.5, weight: .semibold))
                                            .foregroundStyle(Paper.ink)
                                    } else if let av = prefs.availability[spec.id], av.available {
                                        Text(verbatim: av.badge)
                                            .font(.system(size: 10.5))
                                            .foregroundStyle(Paper.sage)
                                    }
                                }
                                .padding(.horizontal, 9)
                                .padding(.vertical, 6)
                                .background(RoundedRectangle(cornerRadius: 6, style: .continuous).fill(selected ? Paper.well : Color.clear))
                                .contentShape(Rectangle())
                            }
                            .buttonStyle(.plain)
                        }
                        Button {
                            ui.showingQuickSwitch = false
                            actions.openChooser(.provider)
                        } label: {
                            HStack {
                                Text(verbatim: "Browse all \(allProviders.count) providers…")
                                    .font(.system(size: 11.5, weight: .medium))
                                    .foregroundStyle(Paper.secondary)
                                Spacer()
                                Image(systemName: "arrow.up.right")
                                    .font(.system(size: 10))
                                    .foregroundStyle(Paper.hint)
                            }
                            .padding(.horizontal, 9)
                            .padding(.vertical, 6)
                            .contentShape(Rectangle())
                        }
                        .buttonStyle(.plain)
                    }
                    .padding(4)
                    .background(RoundedRectangle(cornerRadius: 8, style: .continuous).fill(Paper.elevated))
                    .overlay(RoundedRectangle(cornerRadius: 8, style: .continuous).strokeBorder(Paper.edge, lineWidth: 0.75))
                }
            }

            // Active settings summary strip
            HStack(spacing: 6) {
                InkPill(text: "Speed: \(prefs.speed.capitalized)")
                InkPill(text: "Ask: \(prefs.askLevel.capitalized)")
                if !prefs.blockedApps.isEmpty {
                    InkPill(text: "\(prefs.blockedApps.count) blocked", tint: Paper.ochre)
                }
                Spacer()
            }

            InkRule()

            // Footer navigation buttons
            HStack(spacing: 8) {
                InkButton(title: "Settings…", key: "⌘,", solid: false) { actions.openSettings(.provider) }
                Spacer()
                Button { actions.quit() } label: {
                    HStack(spacing: 4) {
                        Text(verbatim: "Quit").font(.system(size: 12.5, weight: .medium))
                        Text(verbatim: "⌘Q").font(.system(size: 11)).opacity(0.65)
                    }
                    .foregroundStyle(Paper.secondary)
                    .padding(.horizontal, 8)
                    .frame(height: 28)
                    .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
            }
        }
        .padding(16)
        .frame(width: 348)
        .fixedSize(horizontal: false, vertical: true)
        .modifier(FloatingPaperModifier(floating: floatingCard))
    }
}

private struct FloatingPaperModifier: ViewModifier {
    let floating: Bool
    func body(content: Content) -> some View {
        if floating {
            content
                .paper(RoundedRectangle(cornerRadius: 14, style: .continuous))
                .padding(.horizontal, 18)
                .padding(.top, 8)
                .padding(.bottom, 22)
        } else {
            content.background(Paper.surface)
        }
    }
}

// MARK: - Lip-Reader Weights Choice Panel (Upload, Tune Your Own, or Download Untuned Base)

final class WeightPanelState: ObservableObject {
    @Published var tuneProfile = "me"
}

struct WeightsSetupPanel: View {
    @ObservedObject var prefs: Preferences
    let actions: AppActions
    @StateObject private var ui = WeightPanelState()

    var body: some View {
        let summary = prefs.weightStatus.summary(for: prefs.participant)
        VStack(alignment: .leading, spacing: 12) {
            // Current status banner
            InkCard {
                HStack(spacing: 8) {
                    Text(verbatim: "Lip-Reader Weights")
                        .font(.system(size: 13.5, weight: .semibold))
                        .foregroundStyle(Paper.ink)
                    InkPill(
                        text: summary.label,
                        tint: summary.isTuned ? Paper.sage : (summary.ready ? Paper.ochre : Paper.rose)
                    )
                    Spacer()
                    if prefs.weightStatus.hasBaseWeights {
                        InkButton(title: "Test accuracy", solid: false, disabled: prefs.downloadingWeights) {
                            actions.testAccuracy(prefs.participant)
                        }
                    }
                }
                if !prefs.weightStatus.tunedProfiles.isEmpty {
                    Text(verbatim: "Tuned profiles on this Mac: \(prefs.weightStatus.tunedProfiles.joined(separator: ", "))")
                        .font(.system(size: 11.5))
                        .foregroundStyle(Paper.secondary)
                } else if !prefs.weightStatus.hasBaseWeights {
                    Text(verbatim: "Silent Dive never downloads weights automatically. Choose one of the three options below.")
                        .font(.system(size: 12))
                        .foregroundStyle(Paper.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                }
                if !prefs.weightActionMessage.isEmpty {
                    HStack(spacing: 6) {
                        Image(systemName: prefs.weightActionOK ? "checkmark.circle.fill" : "exclamationmark.triangle.fill")
                            .font(.system(size: 12))
                            .foregroundStyle(prefs.weightActionOK ? Paper.sage : Paper.rose)
                        Text(verbatim: prefs.weightActionMessage)
                            .font(.system(size: 11.5))
                            .foregroundStyle(prefs.weightActionOK ? Paper.sage : Paper.rose)
                            .fixedSize(horizontal: false, vertical: true)
                    }
                }
            }

            // Option 1: Upload / import existing weights
            InkCard {
                HStack(alignment: .top, spacing: 10) {
                    VStack(alignment: .leading, spacing: 3) {
                        HStack(spacing: 6) {
                            Text(verbatim: "1. Upload your own weights")
                                .font(.system(size: 13, weight: .semibold))
                                .foregroundStyle(Paper.ink)
                            InkPill(text: "Instant · Offline", tint: Paper.sage)
                        }
                        Text(verbatim: "Import your own tuned weights (tuned-*.pth + tuned-*.json) or base chaplin/lm weight files — pick individual files or a folder.")
                            .font(.system(size: 11.5))
                            .foregroundStyle(Paper.secondary)
                            .fixedSize(horizontal: false, vertical: true)
                    }
                    Spacer(minLength: 8)
                    InkButton(title: "Choose Files…", solid: false) {
                        actions.importWeights()
                    }
                }
            }

            // Option 2: Record & tune your own weights
            InkCard {
                HStack(alignment: .top, spacing: 10) {
                    VStack(alignment: .leading, spacing: 3) {
                        HStack(spacing: 6) {
                            Text(verbatim: "2. Tune your own weights")
                                .font(.system(size: 13, weight: .semibold))
                                .foregroundStyle(Paper.ink)
                            InkPill(text: "Best accuracy", tint: Paper.sage)
                        }
                        Text(verbatim: "Mouth 20 short phrases, about two minutes, then train on this Mac. Recordings never leave your Mac.")
                            .font(.system(size: 11.5))
                            .foregroundStyle(Paper.secondary)
                            .fixedSize(horizontal: false, vertical: true)
                    }
                    Spacer(minLength: 8)
                }

                if !prefs.recordingProfile.isEmpty {
                    HStack(spacing: 8) {
                        Text(verbatim: prefs.recorderStatus.isEmpty ? "Onboarding open for “\(prefs.recordingProfile)”" : prefs.recorderStatus)
                            .font(.system(size: 11.5))
                            .foregroundStyle(Paper.ink)
                            .fixedSize(horizontal: false, vertical: true)
                        Spacer()
                        InkButton(title: "Show", solid: true) { actions.showOnboarding() }
                        InkButton(title: "Stop", solid: false) { actions.stopRecorder() }
                    }
                } else {
                    HStack(spacing: 8) {
                        Text(verbatim: "Profile name:")
                            .font(.system(size: 11.5, weight: .medium))
                            .foregroundStyle(Paper.secondary)
                        InkTextField(placeholder: "me", text: $ui.tuneProfile, monospaced: true)
                            .frame(width: 120)
                        Spacer()
                        InkButton(
                            title: "Record & Tune",
                            solid: !prefs.weightStatus.isProfileTuned(prefs.participant),
                            disabled: prefs.downloadingWeights || ui.tuneProfile.trimmingCharacters(in: .whitespaces).isEmpty
                        ) {
                            actions.startRecorder(ui.tuneProfile.trimmingCharacters(in: .whitespaces))
                        }
                    }
                }
            }

            // Option 3: Download untuned ("bad") base weights
            InkCard {
                HStack(alignment: .top, spacing: 10) {
                    VStack(alignment: .leading, spacing: 3) {
                        HStack(spacing: 6) {
                            Text(verbatim: "3. Download untuned base weights")
                                .font(.system(size: 13, weight: .semibold))
                                .foregroundStyle(Paper.ink)
                            InkPill(
                                text: prefs.weightStatus.hasBaseWeights ? "Installed" : "Lower accuracy",
                                tint: prefs.weightStatus.hasBaseWeights ? Paper.sage : Paper.ochre
                            )
                        }
                        Text(verbatim: "Downloads the public untuned Chaplin base weights (~1.5 GB) so you can try Silent Dive immediately without recording. Untuned weights misread much more often.")
                            .font(.system(size: 11.5))
                            .foregroundStyle(Paper.secondary)
                            .fixedSize(horizontal: false, vertical: true)
                    }
                    Spacer(minLength: 8)
                    if prefs.downloadingWeights {
                        InkButton(title: "Cancel", solid: false) { actions.cancelWeightDownload() }
                    } else {
                        InkButton(
                            title: prefs.weightStatus.hasBaseWeights ? "Re-verify" : "Download Base",
                            solid: false,
                            disabled: !prefs.recordingProfile.isEmpty
                        ) {
                            actions.downloadBaseWeights()
                        }
                    }
                }
                if prefs.downloadingWeights && !prefs.downloadStatus.isEmpty {
                    Text(verbatim: prefs.downloadStatus)
                        .font(.system(size: 11.5, design: .monospaced))
                        .foregroundStyle(Paper.ochre)
                }
            }
        }
        .onAppear {
            prefs.refreshWeights()
            if prefs.participant != "default" { ui.tuneProfile = prefs.participant }
        }
    }
}

// MARK: - Startup Setup Window: Step 1 (AI Provider) + Step 2 (Lip-Reader Weights)

struct StartupChooserView: View {
    @ObservedObject var prefs: Preferences
    @ObservedObject var setupNav: SetupNavState
    let actions: AppActions

    var body: some View {
        let readyToActivate = prefs.weightStatus.hasBaseWeights
        VStack(alignment: .leading, spacing: 0) {
            // Editorial Quiet Ink header
            HStack(alignment: .top, spacing: 14) {
                DoodleIcon(doodle: setupNav.step == .provider ? .ready : .listening, pens: Paper.pens)
                    .frame(width: 44, height: 44)
                VStack(alignment: .leading, spacing: 6) {
                    Text(verbatim: setupNav.step == .provider ? "Choose who does the thinking" : "Choose your lip-reader weights")
                        .font(.system(size: 18, weight: .semibold))
                        .foregroundStyle(Paper.ink)
                    Text(verbatim: setupNav.step == .provider
                         ? "Pick any local AI, CLI subscription, cloud API, or run offline with known commands only. You can change this anytime from the menu bar."
                         : "Nothing is downloaded until you choose: upload existing weights, tune your own for best accuracy, or download the untuned base weights.")
                        .font(.system(size: 12.5))
                        .foregroundStyle(Paper.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }
            .padding(.horizontal, 22)
            .padding(.top, 18)
            .padding(.bottom, 12)

            // Two-step Quiet Ink switcher
            InkSegmented(
                options: [
                    InkSegmentOption(id: SetupStep.provider.rawValue, label: "1. Model Provider"),
                    InkSegmentOption(id: SetupStep.weights.rawValue, label: readyToActivate ? "2. Lip-Reader Weights ✓" : "2. Lip-Reader Weights"),
                ],
                selection: setupNav.step.rawValue
            ) { raw in
                setupNav.step = SetupStep(rawValue: raw) ?? .provider
            }
            .padding(.horizontal, 22)
            .padding(.bottom, 14)

            InkRule()

            ScrollView {
                if setupNav.step == .provider {
                    ProviderPickerPanel(prefs: prefs, compactListHeight: 182)
                        .padding(20)
                } else {
                    WeightsSetupPanel(prefs: prefs, actions: actions)
                        .padding(20)
                }
            }

            InkRule()

            HStack(spacing: 10) {
                Button {
                    prefs.showChooserOnStartup.toggle()
                } label: {
                    HStack(spacing: 6) {
                        Image(systemName: prefs.showChooserOnStartup ? "checkmark.square.fill" : "square")
                            .font(.system(size: 12.5))
                            .foregroundStyle(Paper.ink)
                        Text(verbatim: "Show on startup")
                            .font(.system(size: 12))
                            .foregroundStyle(Paper.secondary)
                    }
                }
                .buttonStyle(.plain)

                Spacer()

                InkButton(title: "Stay in Menu Bar", solid: false) {
                    prefs.hasCompletedSetup = true
                    actions.closeChooser()
                }
                if setupNav.step == .provider && !readyToActivate {
                    InkButton(title: "Next: Weights →", key: "↩", solid: true) {
                        setupNav.step = .weights
                    }
                } else {
                    InkButton(title: "Save & Activate", key: "↩", solid: true, disabled: !readyToActivate) {
                        prefs.hasCompletedSetup = true
                        actions.saveAndActivate()
                    }
                }
            }
            .padding(.horizontal, 20)
            .padding(.vertical, 14)
            .background(Paper.well.opacity(0.6))
        }
        .frame(minWidth: 580, idealWidth: 600, minHeight: 600, idealHeight: 660)
        .background(Paper.surface)
        .onAppear { prefs.refreshWeights() }
    }
}

// MARK: - Settings Window (Quiet Ink sidebar + detail pane)

final class SettingsNavState: ObservableObject {
    @Published var tab: SettingsTab = .provider
    @Published var newBlockedApp = ""
}

struct SettingsWindowView: View {
    @ObservedObject var prefs: Preferences
    @ObservedObject var appState: AppState
    @ObservedObject var nav: SettingsNavState
    let actions: AppActions

    private let suggestedBlocked = ["1Password", "Keychain Access", "Terminal", "Messages", "Mail", "System Settings"]

    var body: some View {
        HStack(spacing: 0) {
            // Left Quiet Ink sidebar rail
            VStack(alignment: .leading, spacing: 6) {
                HStack(spacing: 10) {
                    DoodleIcon(doodle: appState.doodle, pens: Paper.pens)
                        .frame(width: 30, height: 30)
                    VStack(alignment: .leading, spacing: 1) {
                        Text(verbatim: "Silent Dive")
                            .font(.system(size: 13.5, weight: .semibold))
                            .foregroundStyle(Paper.ink)
                        Text(verbatim: appState.devMode ? "Terminal Mode" : "Menu Bar App")
                            .font(.system(size: 10.5))
                            .foregroundStyle(Paper.hint)
                    }
                }
                .padding(.horizontal, 10)
                .padding(.top, 14)
                .padding(.bottom, 12)

                ForEach(SettingsTab.allCases) { item in
                    let active = nav.tab == item
                    let shape = RoundedRectangle(cornerRadius: 7, style: .continuous)
                    Button { nav.tab = item } label: {
                        HStack(spacing: 8) {
                            Image(systemName: item.symbol)
                                .font(.system(size: 12.5))
                                .frame(width: 16)
                            Text(verbatim: item.rawValue)
                                .font(.system(size: 12.5, weight: active ? .semibold : .medium))
                                .lineLimit(1)
                            Spacer()
                        }
                        .foregroundStyle(active ? Paper.surface : Paper.ink)
                        .padding(.horizontal, 10)
                        .frame(height: 32)
                        .background(shape.fill(active ? Paper.ink : Color.clear))
                        .contentShape(shape)
                    }
                    .buttonStyle(.plain)
                }

                Spacer()

                InkRule().padding(.vertical, 6)

                VStack(alignment: .leading, spacing: 6) {
                    Text(verbatim: appState.statusText)
                        .font(.system(size: 11))
                        .foregroundStyle(Paper.secondary)
                        .lineLimit(2)
                    InkButton(
                        title: appState.running || appState.starting ? "Deactivate" : "Activate",
                        solid: !(appState.running || appState.starting),
                        disabled: appState.stopping
                    ) {
                        actions.toggle()
                    }
                }
                .padding(.horizontal, 6)
                .padding(.bottom, 12)
            }
            .padding(.horizontal, 10)
            .frame(width: 194)
            .frame(maxHeight: .infinity)
            .background(Paper.well)

            Rectangle().fill(Paper.edge).frame(width: 0.75)

            // Main detail pane
            VStack(spacing: 0) {
                ScrollView {
                    VStack(alignment: .leading, spacing: 14) {
                        switch nav.tab {
                        case .provider: providerTab
                        case .behavior: behaviorTab
                        case .safety: safetyTab
                        case .system: systemTab
                        }
                    }
                    .padding(20)
                }

                InkRule()

                // Footer bar
                HStack(spacing: 10) {
                    if (appState.running || appState.starting) && prefs.needsRestartToApply {
                        Image(systemName: "arrow.triangle.2.circlepath")
                            .font(.system(size: 11.5))
                            .foregroundStyle(Paper.ochre)
                        Text(verbatim: "Restart Silent Dive for these changes to take effect.")
                            .font(.system(size: 12))
                            .foregroundStyle(Paper.ochre)
                        Spacer()
                        InkButton(title: "Restart Now", solid: true) { actions.restart() }
                    } else {
                        Text(verbatim: "Hold right ⌥ to mouth a command · tap right ⌥ to type.")
                            .font(.system(size: 11.5))
                            .foregroundStyle(Paper.hint)
                        Spacer()
                        Text(verbatim: "Saved automatically")
                            .font(.system(size: 11.5))
                            .foregroundStyle(Paper.hint)
                    }
                }
                .padding(.horizontal, 18)
                .padding(.vertical, 11)
                .background(Paper.well.opacity(0.45))
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
            .background(Paper.surface)
        }
        .frame(minWidth: 660, idealWidth: 720, minHeight: 540, idealHeight: 600)
        .background(Paper.surface)
        .onAppear {
            prefs.refreshProfiles()
            prefs.refreshPermissions()
        }
    }

    // MARK: Tab 1 — Provider

    private var providerTab: some View {
        VStack(alignment: .leading, spacing: 12) {
            sectionHeader(
                "Model Provider",
                "Connect any local server, CLI subscription, or API provider. Settings sync between the Mac app and Terminal."
            )
            ProviderPickerPanel(prefs: prefs, compactListHeight: 192)
        }
    }

    // MARK: Tab 2 — Actions & Speed

    private var behaviorTab: some View {
        VStack(alignment: .leading, spacing: 14) {
            sectionHeader(
                "Actions & Speed",
                "Control whether Silent Dive only previews actions or carries them out, and how fast it clicks and types."
            )

            InkCard {
                InkToggleRow(
                    title: "Allow real actions",
                    subtitle: prefs.act
                        ? "Active: clicks, shortcuts, and typing happen for real. Misread commands can act immediately."
                        : "Dry run: shows what Silent Dive would do without clicking or typing.",
                    isOn: prefs.act
                ) {
                    prefs.act.toggle()
                    prefs.needsRestartToApply = true
                }
                InkRule()
                InkToggleRow(
                    title: "Reset to dry run when quitting",
                    subtitle: "Safer default: real actions start turned off the next time you open Silent Dive.",
                    isOn: prefs.resetActOnQuit
                ) {
                    prefs.resetActOnQuit.toggle()
                }
            }

            InkCard {
                Text(verbatim: "Action speed")
                    .font(.system(size: 13, weight: .semibold))
                    .foregroundStyle(Paper.ink)
                InkSegmented(
                    options: [
                        InkSegmentOption(id: "deliberate", label: "Deliberate"),
                        InkSegmentOption(id: "balanced", label: "Balanced"),
                        InkSegmentOption(id: "fast", label: "Fast"),
                    ],
                    selection: prefs.speed
                ) {
                    prefs.speed = $0
                    prefs.needsRestartToApply = true
                }
                Text(verbatim: speedDescription(prefs.speed))
                    .font(.system(size: 12))
                    .foregroundStyle(Paper.secondary)
            }

            InkCard {
                InkToggleRow(
                    title: "Extra commands",
                    subtitle: "Add 155 opt-in commands (media controls, desktops, System Settings, more websites). Slightly more misreads.",
                    isOn: prefs.extra
                ) {
                    prefs.extra.toggle()
                    prefs.needsRestartToApply = true
                }
                InkRule()
                InkToggleRow(
                    title: "Confirm free text without AI",
                    subtitle: "When using Known commands only, read unrecognized lips freely for “type …” and “search …” after Return.",
                    isOn: prefs.free
                ) {
                    prefs.free.toggle()
                    prefs.needsRestartToApply = true
                }
                InkRule()
                InkToggleRow(
                    title: "Show provider chooser on startup",
                    subtitle: "Open the provider picker window whenever Silent Dive launches.",
                    isOn: prefs.showChooserOnStartup
                ) {
                    prefs.showChooserOnStartup.toggle()
                }
            }
        }
    }

    // MARK: Tab 3 — Safety, Asking & Restrictions

    private var safetyTab: some View {
        VStack(alignment: .leading, spacing: 14) {
            sectionHeader(
                "Safety, Asking & Restrictions",
                "Tune how often Silent Dive asks before acting, block sensitive apps completely, and add standing rules."
            )

            InkCard {
                Text(verbatim: "How much it asks")
                    .font(.system(size: 13, weight: .semibold))
                    .foregroundStyle(Paper.ink)
                InkSegmented(
                    options: [
                        InkSegmentOption(id: "strict", label: "Strict"),
                        InkSegmentOption(id: "balanced", label: "Balanced"),
                        InkSegmentOption(id: "relaxed", label: "Relaxed"),
                    ],
                    selection: prefs.askLevel
                ) {
                    prefs.askLevel = $0
                    prefs.needsRestartToApply = true
                }
                Text(verbatim: askDescription(prefs.askLevel))
                    .font(.system(size: 12))
                    .foregroundStyle(Paper.secondary)
                    .fixedSize(horizontal: false, vertical: true)
                InkRule()
                InkToggleRow(
                    title: "Treat local text apps as untrusted",
                    subtitle: "Guards against prompt injection hidden in Notes, Reminders, TextEdit, Finder, or code editors.",
                    isOn: prefs.untrustedLocal
                ) {
                    prefs.untrustedLocal.toggle()
                    prefs.needsRestartToApply = true
                }
            }

            InkCard {
                Text(verbatim: "Blocked apps")
                    .font(.system(size: 13, weight: .semibold))
                    .foregroundStyle(Paper.ink)
                Text(verbatim: "Silent Dive will refuse to read, click, type in, or open these apps.")
                    .font(.system(size: 12))
                    .foregroundStyle(Paper.secondary)

                HStack(spacing: 8) {
                    InkTextField(placeholder: "App name (e.g. 1Password, Terminal)", text: $nav.newBlockedApp)
                    InkButton(title: "Block", solid: false, disabled: nav.newBlockedApp.trimmingCharacters(in: .whitespaces).isEmpty) {
                        prefs.addBlockedApp(nav.newBlockedApp)
                        nav.newBlockedApp = ""
                        prefs.needsRestartToApply = true
                    }
                }

                if !prefs.blockedApps.isEmpty {
                    ScrollView(.horizontal, showsIndicators: false) {
                        HStack(spacing: 6) {
                            ForEach(prefs.blockedApps, id: \.self) { appName in
                                HStack(spacing: 5) {
                                    Text(verbatim: appName)
                                        .font(.system(size: 11.5, weight: .medium))
                                        .foregroundStyle(Paper.rose)
                                    Button {
                                        prefs.removeBlockedApp(appName)
                                        prefs.needsRestartToApply = true
                                    } label: {
                                        Image(systemName: "xmark")
                                            .font(.system(size: 9, weight: .bold))
                                            .foregroundStyle(Paper.rose)
                                    }
                                    .buttonStyle(.plain)
                                }
                                .padding(.horizontal, 9)
                                .padding(.vertical, 4)
                                .background(Capsule().fill(Paper.rose.opacity(0.12)))
                            }
                        }
                    }
                }

                ScrollView(.horizontal, showsIndicators: false) {
                    HStack(spacing: 5) {
                        Text(verbatim: "Quick add:")
                            .font(.system(size: 11))
                            .foregroundStyle(Paper.hint)
                        ForEach(suggestedBlocked.filter { name in
                            !prefs.blockedApps.contains(where: { $0.caseInsensitiveCompare(name) == .orderedSame })
                        }, id: \.self) { name in
                            Button {
                                prefs.addBlockedApp(name)
                                prefs.needsRestartToApply = true
                            } label: {
                                Text(verbatim: "+ \(name)")
                                    .font(.system(size: 11, weight: .medium))
                                    .foregroundStyle(Paper.secondary)
                                    .padding(.horizontal, 8)
                                    .padding(.vertical, 3)
                                    .background(Capsule().fill(Paper.well))
                            }
                            .buttonStyle(.plain)
                        }
                    }
                }
            }

            InkCard {
                HStack {
                    Text(verbatim: "Standing instructions & restrictions")
                        .font(.system(size: 13, weight: .semibold))
                        .foregroundStyle(Paper.ink)
                    Spacer()
                    Text(verbatim: "\(prefs.instructions.count)/1500")
                        .font(.system(size: 11, design: .monospaced))
                        .foregroundStyle(prefs.instructions.count > 1500 ? Paper.ochre : Paper.hint)
                }
                Text(verbatim: "Saved to runs/instructions.txt and sent with every plan (e.g. “Use Apple Mail for email. Never open Slack.”). Never weakens safety prompts.")
                    .font(.system(size: 11.5))
                    .foregroundStyle(Paper.secondary)
                    .fixedSize(horizontal: false, vertical: true)
                let box = RoundedRectangle(cornerRadius: 7, style: .continuous)
                TextEditor(text: $prefs.instructions)
                    .font(.system(size: 12.5))
                    .foregroundStyle(Paper.ink)
                    .scrollContentBackground(.hidden)
                    .padding(6)
                    .frame(height: 84)
                    .background(box.fill(Paper.surface))
                    .overlay(box.strokeBorder(Paper.edge, lineWidth: 0.75))
            }
        }
    }

    // MARK: Tab 4 — Reader, Weights & System

    private var systemTab: some View {
        VStack(alignment: .leading, spacing: 14) {
            sectionHeader(
                "Lip Reader, Weights & System",
                "Upload your own weights, tune to your lips, or download untuned base weights, and verify macOS permissions."
            )

            WeightsSetupPanel(prefs: prefs, actions: actions)

            InkCard {
                Text(verbatim: "Active reader profile")
                    .font(.system(size: 13, weight: .semibold))
                    .foregroundStyle(Paper.ink)
                InkTextField(placeholder: "default", text: Binding(
                    get: { prefs.participant },
                    set: { prefs.participant = $0; prefs.needsRestartToApply = true }
                ), monospaced: true)
                if !prefs.profiles.isEmpty {
                    ScrollView(.horizontal, showsIndicators: false) {
                        HStack(spacing: 6) {
                            ForEach(prefs.profiles, id: \.self) { p in
                                let selected = prefs.participant == p
                                let tuned = prefs.weightStatus.isProfileTuned(p)
                                Button {
                                    prefs.participant = p
                                    prefs.needsRestartToApply = true
                                } label: {
                                    Text(verbatim: tuned ? "\(p) · tuned" : p)
                                        .font(.system(size: 11.5, design: .monospaced))
                                        .foregroundStyle(selected ? Paper.surface : Paper.ink)
                                        .padding(.horizontal, 9)
                                        .padding(.vertical, 4)
                                        .background(Capsule().fill(selected ? Paper.ink : Paper.well))
                                }
                                .buttonStyle(.plain)
                            }
                        }
                    }
                }
                InkRule()
                InkToggleRow(
                    title: "Save live takes locally",
                    subtitle: "Keep clips of each request on this Mac under recordings/unreviewed/ for review and tuning.",
                    isOn: prefs.saveTakes
                ) {
                    prefs.saveTakes.toggle()
                    prefs.needsRestartToApply = true
                }
            }

            InkCard {
                HStack {
                    Text(verbatim: "macOS Permissions")
                        .font(.system(size: 13, weight: .semibold))
                        .foregroundStyle(Paper.ink)
                    Spacer()
                    Button("Refresh") { prefs.refreshPermissions() }
                        .buttonStyle(.plain)
                        .font(.system(size: 11.5, weight: .medium))
                        .foregroundStyle(Paper.ink)
                }
                permissionRow(
                    "Accessibility",
                    "Required for right Option and clicking controls.",
                    granted: prefs.permissions.accessibility,
                    pane: "Privacy_Accessibility"
                )
                InkRule()
                permissionRow(
                    "Camera",
                    "Reads your lips while right Option is held. Light stays on while active.",
                    granted: prefs.permissions.camera,
                    pane: "Privacy_Camera"
                )
                InkRule()
                permissionRow(
                    "Screen Recording",
                    "Lets the planner see window screenshots for apps that don’t expose controls.",
                    granted: prefs.permissions.screenRecording,
                    pane: "Privacy_ScreenCapture"
                )
            }

            InkCard {
                HStack {
                    VStack(alignment: .leading, spacing: 2) {
                        Text(verbatim: "Data folder")
                            .font(.system(size: 13, weight: .semibold))
                            .foregroundStyle(Paper.ink)
                        Text(verbatim: prefs.home.path)
                            .font(.system(size: 11, design: .monospaced))
                            .foregroundStyle(Paper.secondary)
                            .lineLimit(2)
                    }
                    Spacer()
                    InkButton(title: "Reveal", solid: false) { actions.revealDataFolder() }
                }
                InkRule()
                HStack {
                    Link("Setup and permissions guide", destination: URL(string: "https://github.com/johntomlinsonn/slient-dive#mac-app")!)
                        .font(.system(size: 12, weight: .medium))
                        .foregroundStyle(Paper.ink)
                    Spacer()
                    Button("Open Setup Wizard…") { actions.openChooser(.provider) }
                        .buttonStyle(.plain)
                        .font(.system(size: 12, weight: .medium))
                        .foregroundStyle(Paper.secondary)
                }
            }
        }
    }

    private func permissionRow(_ title: String, _ detail: String, granted: Bool, pane: String) -> some View {
        HStack(alignment: .center, spacing: 10) {
            VStack(alignment: .leading, spacing: 2) {
                Text(verbatim: title)
                    .font(.system(size: 12.5, weight: .medium))
                    .foregroundStyle(Paper.ink)
                Text(verbatim: detail)
                    .font(.system(size: 11))
                    .foregroundStyle(Paper.secondary)
            }
            Spacer()
            InkPill(text: granted ? "Allowed" : "Needed", tint: granted ? Paper.sage : Paper.ochre)
            Button("Open") { actions.openPrivacyPane(pane) }
                .buttonStyle(.plain)
                .font(.system(size: 11.5, weight: .medium))
                .foregroundStyle(Paper.ink)
                .padding(.horizontal, 8)
                .padding(.vertical, 4)
                .background(RoundedRectangle(cornerRadius: 6, style: .continuous).fill(Paper.well))
        }
    }

    private func sectionHeader(_ title: String, _ subtitle: String) -> some View {
        VStack(alignment: .leading, spacing: 3) {
            Text(verbatim: title)
                .font(.system(size: 16, weight: .semibold))
                .foregroundStyle(Paper.ink)
            Text(verbatim: subtitle)
                .font(.system(size: 12))
                .foregroundStyle(Paper.secondary)
                .fixedSize(horizontal: false, vertical: true)
        }
    }

    private func speedDescription(_ s: String) -> String {
        switch s {
        case "deliberate": return "Deliberate (0.6 s pause): draws a Quiet Ink ring around each target before clicking so you can follow along."
        case "fast": return "Fast (0.15 s pause): shortest delays between steps. A slow app may occasionally miss a keystroke."
        default: return "Balanced (0.35 s pause): smooth everyday pace with reliable app settling."
        }
    }

    private func askDescription(_ level: String) -> String {
        switch level {
        case "strict":
            return "Strict: asks confirmation before every clicking, typing, or command batch — maximum control while testing or in sensitive apps."
        case "relaxed":
            return "Relaxed (--no-trust-checks): still asks before sending, deleting, paying, logging out, or quitting, but skips prompts for unknown websites, cross-app text, and terminal Returns."
        default:
            return "Balanced (recommended): asks before irreversible actions (send, delete, pay, quit) and guards against prompt injection from unknown sites, clipboards, and terminals."
        }
    }
}

// MARK: - Quiet Ink Confirmation & Notice Dialog (matches agent's ask card)

struct QuietDialogView: View {
    let doodle: Doodle
    let title: String
    let detail: String
    let accent: Color
    let primaryTitle: String
    let secondaryTitle: String?
    var floatingCard: Bool = false
    let onPrimary: () -> Void
    let onSecondary: (() -> Void)?

    var body: some View {
        HStack(alignment: .top, spacing: 14) {
            DoodleIcon(doodle: doodle, pens: Paper.pens)
                .frame(width: 38, height: 38)
            VStack(alignment: .leading, spacing: 10) {
                Text(verbatim: title)
                    .font(.system(size: 15, weight: .semibold))
                    .foregroundStyle(Paper.ink)
                    .fixedSize(horizontal: false, vertical: true)
                Text(verbatim: detail)
                    .font(.system(size: 12.5))
                    .foregroundStyle(Paper.secondary)
                    .lineSpacing(2)
                    .fixedSize(horizontal: false, vertical: true)
                    .frame(maxWidth: .infinity, alignment: .leading)
                InkRule()
                HStack(spacing: 8) {
                    Spacer()
                    if let secondaryTitle, let onSecondary {
                        InkButton(title: secondaryTitle, key: "esc", solid: false, action: onSecondary)
                            .keyboardShortcut(.cancelAction)
                    }
                    InkButton(title: primaryTitle, key: "↩", solid: true, action: onPrimary)
                        .keyboardShortcut(.defaultAction)
                }
            }
        }
        .padding(.leading, 18)
        .padding(.trailing, 18)
        .padding(.vertical, 16)
        .overlay(alignment: .leading) {
            Capsule().fill(accent).frame(width: 2.5).padding(.vertical, 14).padding(.leading, 6)
        }
        .frame(width: 440)
        .fixedSize(horizontal: false, vertical: true)
        .modifier(FloatingPaperModifier(floating: floatingCard))
    }
}
