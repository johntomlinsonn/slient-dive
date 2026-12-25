// Core state, universal provider catalog, Keychain/config persistence, and local discovery for the Silent Dive Mac app.
import AppKit
import AVFoundation
import ApplicationServices
import Foundation
import Security

enum ProviderCategory: String, CaseIterable, Identifiable {
    case all = "All"
    case local = "Local AI"
    case subscription = "Subscriptions"
    case api = "API"
    case custom = "Custom"
    case none = "No AI"

    var id: String { rawValue }
}

struct ProviderSpec: Identifiable, Hashable {
    let id: String
    let name: String
    let category: ProviderCategory
    let defaultModel: String
    let suggestedModels: [String]
    let defaultBaseURL: String
    let envKey: String
    let altEnvKeys: [String]
    let cli: String
    let needsKey: Bool
    let allowCustomURL: Bool
    let isLocal: Bool
    let privacy: String
    let hint: String
    let featured: Bool

    init(
        id: String,
        name: String,
        category: ProviderCategory,
        defaultModel: String = "",
        suggestedModels: [String] = [],
        defaultBaseURL: String = "",
        envKey: String = "",
        altEnvKeys: [String] = [],
        cli: String = "",
        needsKey: Bool = false,
        allowCustomURL: Bool = false,
        isLocal: Bool = false,
        privacy: String,
        hint: String,
        featured: Bool = false
    ) {
        self.id = id
        self.name = name
        self.category = category
        self.defaultModel = defaultModel
        self.suggestedModels = suggestedModels
        self.defaultBaseURL = defaultBaseURL
        self.envKey = envKey
        self.altEnvKeys = altEnvKeys
        self.cli = cli
        self.needsKey = needsKey
        self.allowCustomURL = allowCustomURL
        self.isLocal = isLocal
        self.privacy = privacy
        self.hint = hint
        self.featured = featured
    }
}

let allProviders: [ProviderSpec] = [
    ProviderSpec(
        id: "off", name: "Known commands only", category: .none,
        isLocal: true, privacy: "Local · no AI",
        hint: "Runs locally with the lip reader only. Unrecognized requests are declined.",
        featured: true
    ),
    ProviderSpec(
        id: "claude", name: "Claude Code", category: .subscription,
        defaultModel: "haiku", suggestedModels: ["haiku", "sonnet", "opus"],
        cli: "claude", privacy: "Cloud · Anthropic",
        hint: "Uses your signed-in Claude CLI (claude). Requests, recent history and window content go to Anthropic.",
        featured: true
    ),
    ProviderSpec(
        id: "codex", name: "Codex (ChatGPT)", category: .subscription,
        defaultModel: "", suggestedModels: ["gpt-6-luna", "gpt-6.1-terra"],
        cli: "codex", privacy: "Cloud · OpenAI",
        hint: "Uses your signed-in Codex CLI (codex login). Requests, recent history and window content go to OpenAI.",
        featured: true
    ),
    ProviderSpec(
        id: "opencode", name: "OpenCode CLI", category: .subscription,
        defaultModel: "", suggestedModels: [],
        cli: "opencode", privacy: "OpenCode provider",
        hint: "Uses your configured OpenCode CLI (opencode run). Works with any provider or subscription set up in OpenCode.",
        featured: true
    ),
    ProviderSpec(
        id: "gemini-cli", name: "Gemini CLI", category: .subscription,
        defaultModel: "gemini-2.5-flash", suggestedModels: ["gemini-2.5-flash", "gemini-2.5-pro"],
        cli: "gemini", privacy: "Cloud · Google",
        hint: "Uses your signed-in Gemini CLI (gemini). Requests and visible window content go to Google."
    ),
    ProviderSpec(
        id: "local", name: "oMLX (Local)", category: .local,
        defaultModel: "qwen3.5-qwen3.8-27b-4bit",
        suggestedModels: ["qwen3.5-qwen3.8-27b-mtp", "qwen3.5-qwen3.8-27b-4bit"],
        cli: "omlx", isLocal: true, privacy: "Local · this Mac",
        hint: "Runs a local Qwen model through oMLX (~16 GB memory). Everything stays on this Mac.",
        featured: true
    ),
    ProviderSpec(
        id: "ollama", name: "Ollama (Local)", category: .local,
        defaultModel: "qwen2.5vl:7b",
        suggestedModels: ["qwen2.5vl:7b", "qwen3:14b", "llama3.2-vision", "gemma3:12b"],
        defaultBaseURL: "http://127.0.0.1:11434/v1", cli: "ollama",
        allowCustomURL: true, isLocal: true, privacy: "Local · this Mac",
        hint: "Connects to your local Ollama server. Everything stays on this Mac.",
        featured: true
    ),
    ProviderSpec(
        id: "lmstudio", name: "LM Studio (Local)", category: .local,
        defaultModel: "", suggestedModels: [],
        defaultBaseURL: "http://127.0.0.1:1234/v1",
        allowCustomURL: true, isLocal: true, privacy: "Local · this Mac",
        hint: "Connects to LM Studio’s local server (Developer tab → Start Server). Everything stays on this Mac.",
        featured: true
    ),
    ProviderSpec(
        id: "local-openai", name: "Local Server (OpenAI API)", category: .local,
        defaultModel: "", suggestedModels: [],
        defaultBaseURL: "http://127.0.0.1:8080/v1",
        allowCustomURL: true, isLocal: true, privacy: "Local · this Mac",
        hint: "Any local OpenAI-compatible server: llama.cpp, vLLM, MLX-LM, Jan, or KoboldCpp."
    ),
    ProviderSpec(
        id: "openrouter", name: "OpenRouter", category: .api,
        defaultModel: "anthropic/claude-haiku-5.5",
        suggestedModels: [
            "anthropic/claude-haiku-5.5", "anthropic/claude-sonnet-4",
            "openai/gpt-4.1-mini", "google/gemini-2.5-flash",
            "deepseek/deepseek-v4.1-flash-1214", "nvidia/nemotron-3.5-super-vl:free",
        ],
        defaultBaseURL: "https://openrouter.ai/api/v1",
        envKey: "OPENROUTER_API_KEY", needsKey: true,
        privacy: "Cloud · OpenRouter",
        hint: "One API key for hundreds of models. Hosts that train on your data are excluded.",
        featured: true
    ),
    ProviderSpec(
        id: "openai", name: "OpenAI API", category: .api,
        defaultModel: "gpt-4.1-mini",
        suggestedModels: ["gpt-4.1-mini", "gpt-4.1", "gpt-4o-mini", "gpt-4o", "o4-mini"],
        defaultBaseURL: "https://api.openai.com/v1",
        envKey: "OPENAI_API_KEY", needsKey: true, allowCustomURL: true,
        privacy: "Cloud · OpenAI",
        hint: "Direct OpenAI API access with your API key. Usage is billed by OpenAI.",
        featured: true
    ),
    ProviderSpec(
        id: "anthropic", name: "Anthropic API", category: .api,
        defaultModel: "claude-3-5-haiku-latest",
        suggestedModels: ["claude-3-5-haiku-latest", "claude-sonnet-4-20250514", "claude-3-7-sonnet-latest"],
        defaultBaseURL: "https://api.anthropic.com",
        envKey: "ANTHROPIC_API_KEY", needsKey: true, allowCustomURL: true,
        privacy: "Cloud · Anthropic",
        hint: "Direct Anthropic Messages API with your API key. Usage is billed by Anthropic.",
        featured: true
    ),
    ProviderSpec(
        id: "gemini", name: "Google Gemini API", category: .api,
        defaultModel: "gemini-2.5-flash",
        suggestedModels: ["gemini-2.5-flash", "gemini-2.5-pro", "gemini-2.0-flash"],
        defaultBaseURL: "https://generativelanguage.googleapis.com",
        envKey: "GEMINI_API_KEY", altEnvKeys: ["GOOGLE_API_KEY"],
        needsKey: true, allowCustomURL: true,
        privacy: "Cloud · Google",
        hint: "Direct Google Gemini API with GEMINI_API_KEY or GOOGLE_API_KEY.",
        featured: true
    ),
    ProviderSpec(
        id: "groq", name: "Groq", category: .api,
        defaultModel: "meta-llama/llama-4-scout-17b-16e-instruct",
        suggestedModels: ["meta-llama/llama-4-scout-17b-16e-instruct", "llama-3.3-70b-versatile"],
        defaultBaseURL: "https://api.groq.com/openai/v1",
        envKey: "GROQ_API_KEY", needsKey: true,
        privacy: "Cloud · Groq",
        hint: "Fast inference via Groq with your GROQ_API_KEY."
    ),
    ProviderSpec(
        id: "xai", name: "xAI (Grok)", category: .api,
        defaultModel: "grok-3-mini",
        suggestedModels: ["grok-3-mini", "grok-3", "grok-2-vision-1212"],
        defaultBaseURL: "https://api.x.ai/v1",
        envKey: "XAI_API_KEY", needsKey: true,
        privacy: "Cloud · xAI",
        hint: "Direct xAI API with your XAI_API_KEY."
    ),
    ProviderSpec(
        id: "deepseek", name: "DeepSeek", category: .api,
        defaultModel: "deepseek-chat",
        suggestedModels: ["deepseek-chat", "deepseek-reasoner"],
        defaultBaseURL: "https://api.deepseek.com/v1",
        envKey: "DEEPSEEK_API_KEY", needsKey: true,
        privacy: "Cloud · DeepSeek",
        hint: "Direct DeepSeek API with your DEEPSEEK_API_KEY."
    ),
    ProviderSpec(
        id: "mistral", name: "Mistral", category: .api,
        defaultModel: "mistral-small-latest",
        suggestedModels: ["mistral-small-latest", "pixtral-large-latest", "mistral-large-latest"],
        defaultBaseURL: "https://api.mistral.ai/v1",
        envKey: "MISTRAL_API_KEY", needsKey: true,
        privacy: "Cloud · Mistral",
        hint: "Direct Mistral API with your MISTRAL_API_KEY."
    ),
    ProviderSpec(
        id: "together", name: "Together AI", category: .api,
        defaultModel: "meta-llama/Llama-4-Scout-17B-16E-Instruct",
        suggestedModels: ["meta-llama/Llama-4-Scout-17B-16E-Instruct", "Qwen/Qwen2.5-VL-72B-Instruct"],
        defaultBaseURL: "https://api.together.xyz/v1",
        envKey: "TOGETHER_API_KEY", needsKey: true,
        privacy: "Cloud · Together AI",
        hint: "Together AI serverless models with your TOGETHER_API_KEY."
    ),
    ProviderSpec(
        id: "fireworks", name: "Fireworks AI", category: .api,
        defaultModel: "accounts/fireworks/models/llama4-scout-instruct-basic",
        suggestedModels: ["accounts/fireworks/models/llama4-scout-instruct-basic"],
        defaultBaseURL: "https://api.fireworks.ai/inference/v1",
        envKey: "FIREWORKS_API_KEY", needsKey: true,
        privacy: "Cloud · Fireworks AI",
        hint: "Fireworks AI API with your FIREWORKS_API_KEY."
    ),
    ProviderSpec(
        id: "deepinfra", name: "DeepInfra", category: .api,
        defaultModel: "Qwen/Qwen2.5-VL-32B-Instruct",
        suggestedModels: ["Qwen/Qwen2.5-VL-32B-Instruct", "meta-llama/Llama-4-Scout-17B-16E-Instruct"],
        defaultBaseURL: "https://api.deepinfra.com/v1/openai",
        envKey: "DEEPINFRA_API_KEY", needsKey: true,
        privacy: "Cloud · DeepInfra",
        hint: "DeepInfra OpenAI-compatible API with your DEEPINFRA_API_KEY."
    ),
    ProviderSpec(
        id: "perplexity", name: "Perplexity", category: .api,
        defaultModel: "sonar", suggestedModels: ["sonar", "sonar-pro"],
        defaultBaseURL: "https://api.perplexity.ai",
        envKey: "PERPLEXITY_API_KEY", needsKey: true,
        privacy: "Cloud · Perplexity",
        hint: "Perplexity Sonar API with your PERPLEXITY_API_KEY."
    ),
    ProviderSpec(
        id: "vercel", name: "Vercel AI Gateway", category: .api,
        defaultModel: "anthropic/claude-3.5-haiku",
        suggestedModels: ["anthropic/claude-3.5-haiku", "openai/gpt-4.1-mini"],
        defaultBaseURL: "https://ai-gateway.vercel.sh/v1",
        envKey: "AI_GATEWAY_API_KEY", needsKey: true,
        privacy: "Cloud · Vercel",
        hint: "Vercel AI Gateway with your AI_GATEWAY_API_KEY."
    ),
    ProviderSpec(
        id: "openai-compatible", name: "Custom OpenAI-Compatible", category: .custom,
        defaultModel: "", suggestedModels: [],
        defaultBaseURL: "",
        envKey: "SILENT_DIVE_API_KEY", needsKey: false, allowCustomURL: true,
        privacy: "Custom endpoint",
        hint: "Any OpenAI-compatible gateway or server (LiteLLM, Azure, Bedrock proxy, Cloudflare AI Gateway, self-hosted).",
        featured: true
    ),
    ProviderSpec(
        id: "anthropic-compatible", name: "Custom Anthropic-Compatible", category: .custom,
        defaultModel: "", suggestedModels: [],
        defaultBaseURL: "",
        envKey: "SILENT_DIVE_API_KEY", needsKey: true, allowCustomURL: true,
        privacy: "Custom endpoint",
        hint: "Any Anthropic Messages API-compatible proxy or self-hosted gateway."
    ),
]

func providerSpec(_ id: String) -> ProviderSpec {
    allProviders.first(where: { $0.id == id }) ?? allProviders[0]
}

// Legacy global names kept for compatibility with existing checks.
let providers = allProviders.map(\.id)

struct ProviderAvailability: Equatable {
    let available: Bool
    let badge: String
}

struct ConnectionCheck: Equatable {
    let ok: Bool
    let message: String
}

struct PermissionsSnapshot: Equatable {
    var accessibility = false
    var camera = false
    var screenRecording = false
}

struct WeightStatus: Equatable {
    static let baseFiles = ["chaplin.pth", "chaplin.json", "lm.pth", "lm.json"]
    static let optionalBaseFiles = ["auto_avsr.pth"]

    var presentBaseFiles: [String] = []
    var missingBaseFiles: [String] = WeightStatus.baseFiles
    var hasHelperBase = false
    var tunedProfiles: [String] = []

    var hasBaseWeights: Bool { missingBaseFiles.isEmpty }

    func isProfileTuned(_ participant: String) -> Bool {
        tunedProfiles.contains(participant)
    }

    func summary(for participant: String) -> (label: String, isTuned: Bool, ready: Bool) {
        if hasBaseWeights && isProfileTuned(participant) {
            return ("Tuned weights ready · \(participant)", true, true)
        }
        if hasBaseWeights {
            return ("Untuned base weights (lower accuracy)", false, true)
        }
        if !tunedProfiles.isEmpty {
            return ("Tuned profile imported · base files missing", false, false)
        }
        return ("No lip-reader weights installed yet", false, false)
    }
}

enum KeychainStore {
    static let service = "com.johntomlinsonn.SilentDive"
    static var useMemoryOnly = false
    private static var memory: [String: String] = [:]

    static func get(_ account: String) -> String {
        if useMemoryOnly { return memory[account] ?? "" }
        let query: [String: Any] = [
            kSecClass as String: kSecClassGenericPassword,
            kSecAttrService as String: service,
            kSecAttrAccount as String: account,
            kSecReturnData as String: true,
            kSecMatchLimit as String: kSecMatchLimitOne,
        ]
        var item: CFTypeRef?
        let status = SecItemCopyMatching(query as CFDictionary, &item)
        guard status == errSecSuccess, let data = item as? Data else { return "" }
        return String(decoding: data, as: UTF8.self)
    }

    static func set(_ value: String, for account: String) {
        if useMemoryOnly {
            if value.isEmpty { memory.removeValue(forKey: account) } else { memory[account] = value }
            return
        }
        delete(account)
        guard !value.isEmpty else { return }
        let attrs: [String: Any] = [
            kSecClass as String: kSecClassGenericPassword,
            kSecAttrService as String: service,
            kSecAttrAccount as String: account,
            kSecValueData as String: Data(value.utf8),
            kSecAttrAccessible as String: kSecAttrAccessibleAfterFirstUnlockThisDeviceOnly,
        ]
        SecItemAdd(attrs as CFDictionary, nil)
    }

    static func delete(_ account: String) {
        if useMemoryOnly { memory.removeValue(forKey: account); return }
        let query: [String: Any] = [
            kSecClass as String: kSecClassGenericPassword,
            kSecAttrService as String: service,
            kSecAttrAccount as String: account,
        ]
        SecItemDelete(query as CFDictionary)
    }
}

enum RuntimePaths {
    static var devRoot: URL? {
        guard let raw = ProcessInfo.processInfo.environment["SILENT_DIVE_DEV_ROOT"], !raw.isEmpty else { return nil }
        return URL(fileURLWithPath: raw)
    }

    static var isDevMode: Bool { devRoot != nil }

    static var home: URL {
        if let custom = ProcessInfo.processInfo.environment["SILENT_DIVE_HOME"], !custom.isEmpty {
            return URL(fileURLWithPath: custom)
        }
        if let dev = devRoot { return dev }
        return URL.applicationSupportDirectory.appending(path: "Silent Dive")
    }

    static var runsDir: URL { home.appending(path: "runs") }
    static var configFile: URL { runsDir.appending(path: "config.json") }
    static var instructionsFile: URL { runsDir.appending(path: "instructions.txt") }

    static var pythonExecutable: URL? {
        if let env = ProcessInfo.processInfo.environment["SILENT_DIVE_PYTHON"], !env.isEmpty {
            return URL(fileURLWithPath: env)
        }
        let venv = home.appending(path: ".venv/bin/python")
        if FileManager.default.isExecutableFile(atPath: venv.path) { return venv }
        return nil
    }

    static var searchPath: String {
        let home = NSHomeDirectory()
        return "/usr/bin:/bin:/usr/sbin:/sbin:/opt/homebrew/bin:/usr/local/bin:\(home)/.local/bin:\(home)/.cargo/bin:\(home)/.omlx/bin:/Applications/Codex.app/Contents/Resources"
    }

    static func findCLI(_ name: String) -> String? {
        guard !name.isEmpty else { return nil }
        for dir in searchPath.split(separator: ":") {
            let path = "\(dir)/\(name)"
            if FileManager.default.isExecutableFile(atPath: path) { return path }
        }
        return nil
    }
}

final class Preferences: ObservableObject {
    @Published var provider: String = "off" { didSet { persist() } }
    @Published var speed: String = "balanced" { didSet { persist() } }
    @Published var askLevel: String = "balanced" { didSet { persist() } }
    @Published var untrustedLocal: Bool = true { didSet { persist() } }
    @Published var blockedApps: [String] = [] { didSet { persist() } }
    @Published var instructions: String = "" { didSet { saveInstructions() } }
    @Published var extra: Bool = false { didSet { persist() } }
    @Published var free: Bool = false { didSet { persist() } }
    @Published var saveTakes: Bool = false { didSet { persist() } }
    @Published var participant: String = "default" { didSet { persist() } }
    @Published var act: Bool = false { didSet { persist() } }
    @Published var resetActOnQuit: Bool = true { didSet { persist() } }
    @Published var saveKeysInKeychain: Bool = true { didSet { persist() } }
    @Published var hasCompletedSetup: Bool = false { didSet { persist() } }
    @Published var showChooserOnStartup: Bool = false { didSet { persist() } }
    @Published var models: [String: String] = [:] { didSet { persist() } }
    @Published var baseURLs: [String: String] = [:] { didSet { persist() } }
    @Published var sessionKeys: [String: String] = [:]

    // Runtime discovery & verification state (not persisted)
    @Published var availability: [String: ProviderAvailability] = [:]
    @Published var discoveredModels: [String: [String]] = [:]
    @Published var profiles: [String] = ["default"]
    @Published var fetchingModels = false
    @Published var testingConnection = false
    @Published var connectionCheck: ConnectionCheck?
    @Published var permissions = PermissionsSnapshot()
    @Published var needsRestartToApply = false
    @Published var weightStatus = WeightStatus()
    @Published var weightActionMessage = ""
    @Published var weightActionOK = true
    @Published var downloadingWeights = false
    @Published var downloadStatus = ""
    @Published var recordingProfile = ""
    @Published var recorderStatus = ""

    private var loading = false
    private var keychainCache: [String: String] = [:]
    private let keychainLock = NSLock()
    let home: URL
    let defaults: UserDefaults

    init(home: URL = RuntimePaths.home, defaults: UserDefaults = .standard) {
        self.home = home
        self.defaults = defaults
        load()
    }

    var currentSpec: ProviderSpec { providerSpec(provider) }

    var currentModel: String {
        get { models[provider] ?? "" }
        set {
            models[provider] = newValue
            connectionCheck = nil
        }
    }

    var currentBaseURL: String {
        get {
            let stored = baseURLs[provider] ?? ""
            return stored.isEmpty ? currentSpec.defaultBaseURL : stored
        }
        set {
            baseURLs[provider] = newValue
            connectionCheck = nil
        }
    }

    var key: String {
        get { apiKey(for: provider) }
        set { setAPIKey(newValue, for: provider) }
    }

    func apiKey(for id: String) -> String {
        if let mem = sessionKeys[id], !mem.isEmpty { return mem }
        if saveKeysInKeychain {
            keychainLock.lock()
            let cached = keychainCache[id]
            keychainLock.unlock()
            if let cached {
                if !cached.isEmpty { return cached }
            } else if defaults.bool(forKey: "hasKey-\(id)") {
                let kc = KeychainStore.get("api-key-\(id)")
                keychainLock.lock()
                keychainCache[id] = kc
                keychainLock.unlock()
                if !kc.isEmpty { return kc }
            }
        }
        let spec = providerSpec(id)
        let env = ProcessInfo.processInfo.environment
        for envName in ([spec.envKey] + spec.altEnvKeys).filter({ !$0.isEmpty }) {
            if let v = env[envName], !v.isEmpty { return v }
        }
        return ""
    }

    func setAPIKey(_ value: String, for id: String) {
        let trimmed = value.trimmingCharacters(in: .whitespacesAndNewlines)
        sessionKeys[id] = trimmed
        keychainLock.lock()
        keychainCache[id] = trimmed
        keychainLock.unlock()
        if saveKeysInKeychain {
            KeychainStore.set(trimmed, for: "api-key-\(id)")
            defaults.set(!trimmed.isEmpty, forKey: "hasKey-\(id)")
        } else {
            defaults.set(false, forKey: "hasKey-\(id)")
        }
        connectionCheck = nil
        objectWillChange.send()
    }

    private func hasFastKeyHint(for spec: ProviderSpec, env: [String: String]) -> Bool {
        if let mem = sessionKeys[spec.id], !mem.isEmpty { return true }
        if saveKeysInKeychain && defaults.bool(forKey: "hasKey-\(spec.id)") { return true }
        for envName in ([spec.envKey] + spec.altEnvKeys).filter({ !$0.isEmpty }) {
            if let v = env[envName], !v.isEmpty { return true }
        }
        return false
    }

    func effectiveModel(for id: String? = nil) -> String {
        let target = id ?? provider
        let chosen = (models[target] ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
        return chosen.isEmpty ? providerSpec(target).defaultModel : chosen
    }

    func effectiveBaseURL(for id: String? = nil) -> String {
        let target = id ?? provider
        let chosen = (baseURLs[target] ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
        return chosen.isEmpty ? providerSpec(target).defaultBaseURL : chosen
    }

    func providerSummary(for id: String? = nil) -> String {
        let target = id ?? provider
        let spec = providerSpec(target)
        let model = effectiveModel(for: target)
        return model.isEmpty ? spec.name : "\(spec.name) · \(model)"
    }

    private func load() {
        loading = true
        defer { loading = false }

        // 1. UserDefaults baseline
        if let p = defaults.string(forKey: "provider"), allProviders.contains(where: { $0.id == p }) { provider = p }
        if let s = defaults.string(forKey: "speed"), ["deliberate", "balanced", "fast"].contains(s) { speed = s }
        if let a = defaults.string(forKey: "askLevel"), ["strict", "balanced", "relaxed"].contains(a) { askLevel = a }
        if defaults.object(forKey: "untrustedLocal") != nil { untrustedLocal = defaults.bool(forKey: "untrustedLocal") }
        if let b = defaults.stringArray(forKey: "blockedApps") { blockedApps = b }
        extra = defaults.bool(forKey: "extra")
        free = defaults.bool(forKey: "free")
        saveTakes = defaults.bool(forKey: "saveTakes")
        if let who = defaults.string(forKey: "participant"), !who.isEmpty { participant = who }
        if defaults.object(forKey: "resetActOnQuit") != nil { resetActOnQuit = defaults.bool(forKey: "resetActOnQuit") }
        if !resetActOnQuit { act = defaults.bool(forKey: "act") }
        if defaults.object(forKey: "saveKeysInKeychain") != nil { saveKeysInKeychain = defaults.bool(forKey: "saveKeysInKeychain") }
        hasCompletedSetup = defaults.bool(forKey: "hasCompletedSetup")
        showChooserOnStartup = defaults.bool(forKey: "showChooserOnStartup")
        for spec in allProviders {
            if let m = defaults.string(forKey: "model-\(spec.id)"), !m.isEmpty { models[spec.id] = m }
            if let u = defaults.string(forKey: "url-\(spec.id)"), !u.isEmpty { baseURLs[spec.id] = u }
        }

        // 2. Shared runs/config.json (keeps terminal + Mac app synchronized)
        let cfgURL = home.appending(path: "runs/config.json")
        if let data = try? Data(contentsOf: cfgURL),
           let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any] {
            if let p = obj["provider"] as? String, allProviders.contains(where: { $0.id == p }) { provider = p }
            if let s = obj["speed"] as? String, ["deliberate", "balanced", "fast"].contains(s) { speed = s }
            if let a = obj["ask_level"] as? String, ["strict", "balanced", "relaxed"].contains(a) { askLevel = a }
            if let u = obj["untrusted_local"] as? Bool { untrustedLocal = u }
            if let b = obj["blocked_apps"] as? [String] { blockedApps = b }
            if let e = obj["extra"] as? Bool { extra = e }
            if let f = obj["free"] as? Bool { free = f }
            if let st = obj["save_takes"] as? Bool { saveTakes = st }
            if let who = obj["participant"] as? String, !who.isEmpty { participant = who }
            if let r = obj["reset_act_on_quit"] as? Bool { resetActOnQuit = r }
            if !resetActOnQuit, let a = obj["act"] as? Bool { act = a }
            if let kc = obj["save_keys_in_keychain"] as? Bool { saveKeysInKeychain = kc }
            if let done = obj["has_completed_setup"] as? Bool { hasCompletedSetup = done }
            if let show = obj["show_chooser_on_startup"] as? Bool { showChooserOnStartup = show }
            if let ms = obj["models"] as? [String: String] {
                for (k, v) in ms where !v.isEmpty { models[k] = v }
            }
            if let us = obj["base_urls"] as? [String: String] {
                for (k, v) in us where !v.isEmpty { baseURLs[k] = v }
            }
        }

        // 3. Standing instructions
        let instURL = home.appending(path: "runs/instructions.txt")
        if let text = try? String(contentsOf: instURL, encoding: .utf8) {
            instructions = text
        }

        // 4. Dev-mode .env fallback if setup has not yet been completed
        if !hasCompletedSetup {
            loadDotEnvDefaults()
        }

        refreshProfiles()
        refreshWeights()
    }

    private func loadDotEnvDefaults() {
        let dotEnv = home.appending(path: ".env")
        guard let raw = try? String(contentsOf: dotEnv, encoding: .utf8) else { return }
        var parsed: [String: String] = [:]
        for line in raw.split(separator: "\n") {
            let trimmed = line.trimmingCharacters(in: .whitespaces)
            if trimmed.isEmpty || trimmed.hasPrefix("#") { continue }
            let clean = trimmed.hasPrefix("export ") ? String(trimmed.dropFirst(7)) : trimmed
            guard let eq = clean.firstIndex(of: "=") else { continue }
            let k = clean[..<eq].trimmingCharacters(in: .whitespaces)
            var v = clean[clean.index(after: eq)...].trimmingCharacters(in: .whitespaces)
            if v.count >= 2, (v.hasPrefix("\"") && v.hasSuffix("\"")) || (v.hasPrefix("'") && v.hasSuffix("'")) {
                v = String(v.dropFirst().dropLast())
            } else if let hash = v.range(of: " #") {
                v = String(v[..<hash.lowerBound]).trimmingCharacters(in: .whitespaces)
            }
            if !v.isEmpty { parsed[k] = v }
        }
        if let brain = parsed["SILENT_DIVE_BRAIN"]?.lowercased(), allProviders.contains(where: { $0.id == brain }) {
            provider = brain
            if let m = parsed["SILENT_DIVE_MODEL"], !m.isEmpty { models[brain] = m }
            if let u = parsed["SILENT_DIVE_BASE_URL"], !u.isEmpty { baseURLs[brain] = u }
        }
        if let s = parsed["SILENT_DIVE_SPEED"]?.lowercased(), ["deliberate", "balanced", "fast"].contains(s) {
            speed = s
        }
        if let a = parsed["SILENT_DIVE_ASK"]?.lowercased(), ["strict", "balanced", "relaxed"].contains(a) {
            askLevel = a
        }
    }

    func applyLaunchArguments(_ argv: [String]) -> (forceSetup: Bool, autoActivate: Bool) {
        loading = true
        defer { loading = false; persist() }
        var forceSetup = false
        var autoActivate = false
        var i = 1
        while i < argv.count {
            let arg = argv[i]
            switch arg {
            case "--participant" where i + 1 < argv.count:
                participant = argv[i + 1]; i += 1
            case "--act":
                act = true
            case "--no-planner":
                provider = "off"
            case "--more-commands":
                extra = true
            case "--free-text":
                free = true
            case "--save-takes":
                saveTakes = true
            case "--no-trust-checks":
                askLevel = "relaxed"
            case "--ask" where i + 1 < argv.count:
                let level = argv[i + 1].lowercased()
                if ["strict", "balanced", "relaxed"].contains(level) { askLevel = level }
                i += 1
            case "--block-app" where i + 1 < argv.count:
                let name = argv[i + 1].trimmingCharacters(in: .whitespacesAndNewlines)
                if !name.isEmpty && !blockedApps.contains(where: { $0.caseInsensitiveCompare(name) == .orderedSame }) {
                    blockedApps.append(name)
                }
                i += 1
            case "--setup":
                forceSetup = true
            case "--activate":
                autoActivate = true
            default:
                break
            }
            i += 1
        }
        return (forceSetup, autoActivate)
    }

    func persist() {
        guard !loading else { return }
        defaults.set(provider, forKey: "provider")
        defaults.set(speed, forKey: "speed")
        defaults.set(askLevel, forKey: "askLevel")
        defaults.set(untrustedLocal, forKey: "untrustedLocal")
        defaults.set(blockedApps, forKey: "blockedApps")
        defaults.set(extra, forKey: "extra")
        defaults.set(free, forKey: "free")
        defaults.set(saveTakes, forKey: "saveTakes")
        defaults.set(participant, forKey: "participant")
        defaults.set(resetActOnQuit, forKey: "resetActOnQuit")
        if !resetActOnQuit { defaults.set(act, forKey: "act") }
        defaults.set(saveKeysInKeychain, forKey: "saveKeysInKeychain")
        defaults.set(hasCompletedSetup, forKey: "hasCompletedSetup")
        defaults.set(showChooserOnStartup, forKey: "showChooserOnStartup")
        for (k, v) in models { defaults.set(v, forKey: "model-\(k)") }
        for (k, v) in baseURLs { defaults.set(v, forKey: "url-\(k)") }

        let payload: [String: Any] = [
            "provider": provider,
            "models": models.filter { !$0.value.trimmingCharacters(in: .whitespaces).isEmpty },
            "base_urls": baseURLs.filter { !$0.value.trimmingCharacters(in: .whitespaces).isEmpty },
            "speed": speed,
            "ask_level": askLevel,
            "untrusted_local": untrustedLocal,
            "blocked_apps": blockedApps,
            "extra": extra,
            "free": free,
            "save_takes": saveTakes,
            "participant": participant,
            "act": resetActOnQuit ? false : act,
            "reset_act_on_quit": resetActOnQuit,
            "save_keys_in_keychain": saveKeysInKeychain,
            "has_completed_setup": hasCompletedSetup,
            "show_chooser_on_startup": showChooserOnStartup,
        ]
        let runs = home.appending(path: "runs")
        let target = runs.appending(path: "config.json")
        do {
            try FileManager.default.createDirectory(at: runs, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700])
            let data = try JSONSerialization.data(withJSONObject: payload, options: [.prettyPrinted, .sortedKeys])
            try data.write(to: target, options: .atomic)
            try? FileManager.default.setAttributes([.posixPermissions: 0o600], ofItemAtPath: target.path)
        } catch {}
    }

    private func saveInstructions() {
        guard !loading else { return }
        let runs = home.appending(path: "runs")
        let target = runs.appending(path: "instructions.txt")
        let trimmed = instructions.trimmingCharacters(in: .whitespacesAndNewlines)
        do {
            try FileManager.default.createDirectory(at: runs, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700])
            if trimmed.isEmpty {
                try? FileManager.default.removeItem(at: target)
            } else {
                try instructions.write(to: target, atomically: true, encoding: .utf8)
                try? FileManager.default.setAttributes([.posixPermissions: 0o600], ofItemAtPath: target.path)
            }
        } catch {}
    }

    func addBlockedApp(_ raw: String) {
        let name = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !name.isEmpty else { return }
        guard !blockedApps.contains(where: { $0.caseInsensitiveCompare(name) == .orderedSame }) else { return }
        blockedApps.append(name)
    }

    func removeBlockedApp(_ name: String) {
        blockedApps.removeAll { $0.caseInsensitiveCompare(name) == .orderedSame }
    }

    var arguments: [String] {
        var args = ["--participant", participant, "--ask", askLevel]
        if provider == "off" {
            args.append("--no-planner")
            if free { args.append("--free-text") }
        }
        if extra { args.append("--more-commands") }
        if saveTakes { args.append("--save-takes") }
        if askLevel == "relaxed" { args.append("--no-trust-checks") }
        for app in blockedApps where !app.trimmingCharacters(in: .whitespaces).isEmpty {
            args.append("--block-app")
            args.append(app)
        }
        if act { args.append("--act") }
        return args
    }

    func environment() -> [String: String] {
        var env = ProcessInfo.processInfo.environment
        env["PATH"] = RuntimePaths.searchPath
        env["SILENT_DIVE_APP"] = "1"
        env["SILENT_DIVE_HOME"] = home.path
        env["SILENT_DIVE_BRAIN"] = provider
        let chosenModel = (models[provider] ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
        env["SILENT_DIVE_MODEL"] = chosenModel.isEmpty ? nil : chosenModel
        let chosenURL = (baseURLs[provider] ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
        env["SILENT_DIVE_BASE_URL"] = chosenURL.isEmpty ? nil : chosenURL
        env["SILENT_DIVE_SPEED"] = speed
        env["SILENT_DIVE_ASK"] = askLevel
        env["SILENT_DIVE_BLOCKED_APPS"] = blockedApps.isEmpty ? nil : blockedApps.joined(separator: ", ")
        env["SILENT_DIVE_UNTRUSTED_LOCAL"] = untrustedLocal ? "1" : "0"

        // Clear all provider key vars first so stale keys don't leak across provider switches.
        env["SILENT_DIVE_API_KEY"] = nil
        for spec in allProviders {
            if !spec.envKey.isEmpty { env[spec.envKey] = nil }
            for alt in spec.altEnvKeys { env[alt] = nil }
        }
        let spec = currentSpec
        let activeKey = apiKey(for: provider)
        if !activeKey.isEmpty && provider != "off" {
            env["SILENT_DIVE_API_KEY"] = activeKey
            if !spec.envKey.isEmpty {
                env[spec.envKey] = activeKey
            }
        }
        return env
    }

    func validationError() -> String? {
        guard participant.range(of: "^[A-Za-z0-9_][A-Za-z0-9_-]*$", options: .regularExpression) != nil else {
            return "Enter a reader profile using letters, numbers, hyphens, or underscores."
        }
        let spec = currentSpec
        if spec.needsKey && apiKey(for: provider).isEmpty {
            return "\(spec.name) needs an API key (\(spec.envKey.isEmpty ? "API key" : spec.envKey))."
        }
        if spec.category == .custom && effectiveBaseURL().isEmpty {
            return "Enter a base URL for \(spec.name)."
        }
        if !effectiveBaseURL().isEmpty {
            let url = effectiveBaseURL()
            if let comps = URLComponents(string: url), let scheme = comps.scheme?.lowercased(), let host = comps.host?.lowercased() {
                let loopback = ["127.0.0.1", "localhost", "::1"].contains(host)
                if scheme != "https" && !(scheme == "http" && loopback) {
                    return "Remote endpoints must use https:// (http:// is only allowed for localhost)."
                }
            } else {
                return "Enter a valid http:// or https:// base URL."
            }
        }
        return nil
    }

    func refreshProfiles() {
        var found = Set<String>()
        let runs = home.appending(path: "runs")
        if let items = try? FileManager.default.contentsOfDirectory(atPath: runs.path) {
            for item in items where item.hasPrefix("tuned-") && item.hasSuffix(".json") {
                var name = String(item.dropFirst("tuned-".count).dropLast(".json".count))
                if name.hasSuffix("-req") { name = String(name.dropLast("-req".count)) }
                if !name.isEmpty { found.insert(name) }
            }
        }
        let sorted = ["default"] + found.subtracting(["default"]).sorted()
        if Thread.isMainThread {
            self.profiles = sorted
        } else {
            DispatchQueue.main.async { self.profiles = sorted }
        }
    }

    func refreshWeights() {
        let fm = FileManager.default
        let weightsDir = home.appending(path: "weights")
        let runsDir = home.appending(path: "runs")
        let present = WeightStatus.baseFiles.filter { fm.fileExists(atPath: weightsDir.appending(path: $0).path) }
        let missing = WeightStatus.baseFiles.filter { !present.contains($0) }
        let hasHelper = fm.fileExists(atPath: weightsDir.appending(path: "auto_avsr.pth").path)

        var tuned = Set<String>()
        if let items = try? fm.contentsOfDirectory(atPath: runsDir.path) {
            for item in items where item.hasPrefix("tuned-") && item.hasSuffix(".json") {
                let stem = String(item.dropFirst("tuned-".count).dropLast(".json".count))
                let pth = runsDir.appending(path: "tuned-\(stem).pth")
                if fm.fileExists(atPath: pth.path) {
                    let baseName = stem.hasSuffix("-req") ? String(stem.dropLast("-req".count)) : stem
                    if !baseName.isEmpty { tuned.insert(baseName) }
                }
            }
        }
        let next = WeightStatus(
            presentBaseFiles: present,
            missingBaseFiles: missing,
            hasHelperBase: hasHelper,
            tunedProfiles: tuned.sorted()
        )
        if Thread.isMainThread {
            self.weightStatus = next
        } else {
            DispatchQueue.main.async { self.weightStatus = next }
        }
    }

    @discardableResult
    func importWeights(from urls: [URL]) -> (ok: Bool, message: String) {
        let fm = FileManager.default
        let weightsDir = home.appending(path: "weights")
        let runsDir = home.appending(path: "runs")
        try? fm.createDirectory(at: weightsDir, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700])
        try? fm.createDirectory(at: runsDir, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700])

        var candidates: [URL] = []
        func collect(_ url: URL, depth: Int) {
            var isDir: ObjCBool = false
            guard fm.fileExists(atPath: url.path, isDirectory: &isDir) else { return }
            if isDir.boolValue {
                guard depth < 2, let children = try? fm.contentsOfDirectory(at: url, includingPropertiesForKeys: nil) else { return }
                for child in children { collect(child, depth: depth + 1) }
            } else {
                candidates.append(url)
            }
        }
        for url in urls { collect(url, depth: 0) }

        let knownBase = Set(WeightStatus.baseFiles + WeightStatus.optionalBaseFiles)
        var copiedBase = 0
        var copiedTuned = 0
        var importedProfiles: [String] = []

        for src in candidates {
            let name = src.lastPathComponent
            let dest: URL
            if knownBase.contains(name) {
                dest = weightsDir.appending(path: name)
                copiedBase += 1
            } else if name.hasPrefix("tuned-") && (name.hasSuffix(".pth") || name.hasSuffix(".json")) {
                dest = runsDir.appending(path: name)
                copiedTuned += 1
                var profile = String(name.dropFirst("tuned-".count))
                for suffix in ["-req-helper.pth", "-helper.pth", "-req.pth", "-req.json", ".pth", ".json"] {
                    if profile.hasSuffix(suffix) {
                        profile = String(profile.dropLast(suffix.count))
                        break
                    }
                }
                if !profile.isEmpty && !importedProfiles.contains(profile) {
                    importedProfiles.append(profile)
                }
            } else {
                continue
            }
            if src.standardizedFileURL != dest.standardizedFileURL {
                try? fm.removeItem(at: dest)
                do {
                    try fm.copyItem(at: src, to: dest)
                } catch {
                    weightActionOK = false
                    weightActionMessage = "Could not copy \(name): \(error.localizedDescription)"
                    return (false, weightActionMessage)
                }
            }
        }

        refreshProfiles()
        refreshWeights()

        guard copiedBase > 0 || copiedTuned > 0 else {
            weightActionOK = false
            weightActionMessage = "No matching weight files found. Pick chaplin/lm weights or tuned-*.pth and tuned-*.json files."
            return (false, weightActionMessage)
        }
        if let firstProfile = importedProfiles.first, weightStatus.isProfileTuned(firstProfile) {
            participant = firstProfile
        }
        var parts: [String] = []
        if copiedBase > 0 { parts.append("\(copiedBase) base file\(copiedBase == 1 ? "" : "s")") }
        if copiedTuned > 0 {
            let names = importedProfiles.isEmpty ? "" : " (\(importedProfiles.joined(separator: ", ")))"
            parts.append("\(copiedTuned) tuned file\(copiedTuned == 1 ? "" : "s")\(names)")
        }
        var msg = "Imported \(parts.joined(separator: " and "))."
        if !weightStatus.hasBaseWeights {
            msg += " Base files still missing: \(weightStatus.missingBaseFiles.joined(separator: ", "))."
        }
        weightActionOK = weightStatus.hasBaseWeights
        weightActionMessage = msg
        return (weightStatus.hasBaseWeights, msg)
    }

    func refreshPermissions() {
        let ax = AXIsProcessTrusted()
        let cam = AVCaptureDevice.authorizationStatus(for: .video) == .authorized
        let screen = CGPreflightScreenCaptureAccess()
        DispatchQueue.main.async {
            self.permissions = PermissionsSnapshot(accessibility: ax, camera: cam, screenRecording: screen)
        }
    }

    func refreshAvailability() {
        let env = ProcessInfo.processInfo.environment
        let keyHints = Dictionary(uniqueKeysWithValues: allProviders.map { ($0.id, hasFastKeyHint(for: $0, env: env)) })
        DispatchQueue.global(qos: .userInitiated).async {
            let ollamaRunning = Self.probeHTTP("http://127.0.0.1:11434/api/tags")
            let lmStudioRunning = Self.probeHTTP("http://127.0.0.1:1234/v1/models")
            var map: [String: ProviderAvailability] = [:]
            for spec in allProviders {
                if spec.id == "off" {
                    map[spec.id] = ProviderAvailability(available: true, badge: "Ready")
                } else if spec.id == "ollama" {
                    if ollamaRunning {
                        map[spec.id] = ProviderAvailability(available: true, badge: "Running locally")
                    } else if RuntimePaths.findCLI("ollama") != nil {
                        map[spec.id] = ProviderAvailability(available: true, badge: "Installed")
                    } else {
                        map[spec.id] = ProviderAvailability(available: false, badge: "Not installed")
                    }
                } else if spec.id == "lmstudio" {
                    map[spec.id] = lmStudioRunning
                        ? ProviderAvailability(available: true, badge: "Running locally")
                        : ProviderAvailability(available: false, badge: "Server off")
                } else if !spec.cli.isEmpty {
                    let installed = RuntimePaths.findCLI(spec.cli) != nil
                    map[spec.id] = ProviderAvailability(available: installed, badge: installed ? "Installed" : "Not installed")
                } else if spec.isLocal {
                    map[spec.id] = ProviderAvailability(available: true, badge: "Local URL")
                } else if keyHints[spec.id] == true {
                    map[spec.id] = ProviderAvailability(available: true, badge: "Key saved")
                } else {
                    map[spec.id] = ProviderAvailability(available: false, badge: spec.needsKey ? "API key" : "Custom")
                }
            }
            DispatchQueue.main.async { self.availability = map }
        }
    }

    func fetchModelsForCurrent() {
        let target = provider
        let spec = providerSpec(target)
        let urlStr = effectiveBaseURL(for: target)
        let key = apiKey(for: target)
        fetchingModels = true
        DispatchQueue.global(qos: .userInitiated).async {
            var found: [String] = []
            if target == "ollama" {
                found = Self.fetchOllamaModels(baseURL: urlStr)
            } else if target == "opencode", let exe = RuntimePaths.findCLI("opencode") {
                found = Self.fetchOpenCodeModels(exe: exe)
            } else if !urlStr.isEmpty {
                found = Self.fetchHTTPModels(spec: spec, baseURL: urlStr, apiKey: key)
            }
            if found.isEmpty { found = spec.suggestedModels }
            DispatchQueue.main.async {
                self.discoveredModels[target] = found
                self.fetchingModels = false
            }
        }
    }

    func testCurrentConnection() {
        let target = provider
        let spec = providerSpec(target)
        let model = effectiveModel(for: target)
        let urlStr = effectiveBaseURL(for: target)
        let key = apiKey(for: target)
        if let err = validationError() {
            connectionCheck = ConnectionCheck(ok: false, message: err)
            return
        }
        testingConnection = true
        connectionCheck = nil
        DispatchQueue.global(qos: .userInitiated).async {
            let result = Self.performConnectionTest(spec: spec, model: model, baseURL: urlStr, apiKey: key)
            DispatchQueue.main.async {
                self.testingConnection = false
                self.connectionCheck = result
            }
        }
    }

    private static func probeHTTP(_ rawURL: String) -> Bool {
        guard let url = URL(string: rawURL) else { return false }
        var req = URLRequest(url: url, timeoutInterval: 0.7)
        req.httpMethod = "GET"
        let sem = DispatchSemaphore(value: 0)
        var ok = false
        let config = URLSessionConfiguration.ephemeral
        config.connectionProxyDictionary = [:]
        let session = URLSession(configuration: config)
        session.dataTask(with: req) { _, resp, _ in
            if let http = resp as? HTTPURLResponse, (200..<500).contains(http.statusCode) { ok = true }
            sem.signal()
        }.resume()
        _ = sem.wait(timeout: .now() + 0.9)
        session.invalidateAndCancel()
        return ok
    }

    private static func fetchOllamaModels(baseURL: String) -> [String] {
        guard let comps = URLComponents(string: baseURL), let scheme = comps.scheme, let host = comps.host else { return [] }
        let port = comps.port.map { ":\($0)" } ?? ""
        guard let url = URL(string: "\(scheme)://\(host)\(port)/api/tags") else { return [] }
        let sem = DispatchSemaphore(value: 0)
        var names: [String] = []
        let config = URLSessionConfiguration.ephemeral
        config.connectionProxyDictionary = [:]
        let session = URLSession(configuration: config)
        session.dataTask(with: URLRequest(url: url, timeoutInterval: 3)) { data, _, _ in
            if let data, let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
               let list = obj["models"] as? [[String: Any]] {
                names = list.compactMap { $0["name"] as? String }
            }
            sem.signal()
        }.resume()
        _ = sem.wait(timeout: .now() + 3.5)
        session.invalidateAndCancel()
        return names
    }

    private static func fetchOpenCodeModels(exe: String) -> [String] {
        let task = Process()
        task.executableURL = URL(fileURLWithPath: exe)
        task.arguments = ["models"]
        let pipe = Pipe()
        task.standardOutput = pipe
        task.standardError = FileHandle.nullDevice
        guard (try? task.run()) != nil else { return [] }
        let data = pipe.fileHandleForReading.readDataToEndOfFile()
        task.waitUntilExit()
        guard task.terminationStatus == 0 else { return [] }
        let text = String(decoding: data, as: UTF8.self)
        return text.split(separator: "\n")
            .map { $0.trimmingCharacters(in: .whitespaces) }
            .filter { $0.contains("/") && !$0.contains(" ") }
            .prefix(80)
            .map { String($0) }
    }

    private static func fetchHTTPModels(spec: ProviderSpec, baseURL: String, apiKey: String) -> [String] {
        let trimmed = baseURL.hasSuffix("/") ? String(baseURL.dropLast()) : baseURL
        let endpoint: String
        if spec.id == "gemini" {
            endpoint = "\(trimmed)/v1beta/models"
        } else if spec.id == "anthropic" || spec.id == "anthropic-compatible" {
            endpoint = trimmed.hasSuffix("/v1") ? "\(trimmed)/models" : "\(trimmed)/v1/models"
        } else {
            endpoint = "\(trimmed)/models"
        }
        guard let url = URL(string: endpoint) else { return [] }
        var req = URLRequest(url: url, timeoutInterval: 5)
        req.httpMethod = "GET"
        if !apiKey.isEmpty {
            if spec.id == "anthropic" || spec.id == "anthropic-compatible" {
                req.setValue(apiKey, forHTTPHeaderField: "x-api-key")
                req.setValue("2023-06-01", forHTTPHeaderField: "anthropic-version")
            } else if spec.id == "gemini" {
                req.setValue(apiKey, forHTTPHeaderField: "x-goog-api-key")
            } else {
                req.setValue("Bearer \(apiKey)", forHTTPHeaderField: "Authorization")
            }
        }
        let sem = DispatchSemaphore(value: 0)
        var out: [String] = []
        let session = URLSession(configuration: .ephemeral)
        session.dataTask(with: req) { data, resp, _ in
            if let http = resp as? HTTPURLResponse, (200..<300).contains(http.statusCode),
               let data, let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any] {
                if let list = obj["data"] as? [[String: Any]] {
                    out = list.compactMap { $0["id"] as? String }
                } else if let list = obj["models"] as? [[String: Any]] {
                    out = list.compactMap { ($0["name"] as? String)?.replacingOccurrences(of: "models/", with: "") }
                }
            }
            sem.signal()
        }.resume()
        _ = sem.wait(timeout: .now() + 5.5)
        session.invalidateAndCancel()
        return Array(out.prefix(100))
    }

    private static func performConnectionTest(spec: ProviderSpec, model: String, baseURL: String, apiKey: String) -> ConnectionCheck {
        if spec.id == "off" {
            return ConnectionCheck(ok: true, message: "Offline lip reader only — ready with no AI provider.")
        }
        if !spec.cli.isEmpty && spec.id != "ollama" {
            if let found = RuntimePaths.findCLI(spec.cli) {
                return ConnectionCheck(ok: true, message: "Found `\(spec.cli)` at \(found).")
            }
            return ConnectionCheck(ok: false, message: "`\(spec.cli)` was not found in PATH.")
        }
        let trimmed = baseURL.hasSuffix("/") ? String(baseURL.dropLast()) : baseURL
        let endpoint: String
        if spec.id == "openrouter" {
            endpoint = "\(trimmed)/key"
        } else if spec.id == "gemini" {
            endpoint = "\(trimmed)/v1beta/models"
        } else if spec.id == "anthropic" || spec.id == "anthropic-compatible" {
            endpoint = trimmed.hasSuffix("/v1") ? "\(trimmed)/models" : "\(trimmed)/v1/models"
        } else {
            endpoint = "\(trimmed)/models"
        }
        guard let url = URL(string: endpoint) else {
            return ConnectionCheck(ok: false, message: "Invalid URL: \(baseURL)")
        }
        var req = URLRequest(url: url, timeoutInterval: 6)
        req.httpMethod = "GET"
        if !apiKey.isEmpty {
            if spec.id == "anthropic" || spec.id == "anthropic-compatible" {
                req.setValue(apiKey, forHTTPHeaderField: "x-api-key")
                req.setValue("2023-06-01", forHTTPHeaderField: "anthropic-version")
            } else if spec.id == "gemini" {
                req.setValue(apiKey, forHTTPHeaderField: "x-goog-api-key")
            } else {
                req.setValue("Bearer \(apiKey)", forHTTPHeaderField: "Authorization")
            }
        }
        let sem = DispatchSemaphore(value: 0)
        var result = ConnectionCheck(ok: false, message: "Request timed out.")
        let config = URLSessionConfiguration.ephemeral
        if spec.isLocal { config.connectionProxyDictionary = [:] }
        let session = URLSession(configuration: config)
        session.dataTask(with: req) { data, resp, err in
            if let err {
                result = ConnectionCheck(ok: false, message: "Cannot reach \(spec.name): \(err.localizedDescription)")
            } else if let http = resp as? HTTPURLResponse {
                if (200..<300).contains(http.statusCode) {
                    var extra = ""
                    if let data, let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any] {
                        if let list = obj["data"] as? [[String: Any]] { extra = " (\(list.count) models)" }
                        else if let list = obj["models"] as? [[String: Any]] { extra = " (\(list.count) models)" }
                    }
                    let m = model.isEmpty ? "" : " · \(model)"
                    result = ConnectionCheck(ok: true, message: "Connected to \(spec.name)\(m)\(extra).")
                } else if http.statusCode == 401 {
                    result = ConnectionCheck(ok: false, message: "\(spec.name) refused the API key (HTTP 401).")
                } else if http.statusCode == 402 {
                    result = ConnectionCheck(ok: false, message: "\(spec.name) reports insufficient credit (HTTP 402).")
                } else {
                    result = ConnectionCheck(ok: false, message: "\(spec.name) returned HTTP \(http.statusCode).")
                }
            }
            sem.signal()
        }.resume()
        _ = sem.wait(timeout: .now() + 6.5)
        session.invalidateAndCancel()
        return result
    }
}
