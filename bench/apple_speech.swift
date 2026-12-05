// On-device transcription with Apple's SpeechAnalyzer (macOS 26+).
//
//     swiftc -O bench/apple_speech.swift -o .cache/apple-speech
//     .cache/apple-speech ru-RU path/to/audio.mp3
//
// Prints the transcript to stdout. The language model is a system asset: the first run
// for a locale downloads it through AssetInventory, later runs work offline.
// SpeechTranscriber (the new model) has no Russian on macOS 26; for locales it lacks we fall
// back to DictationTranscriber, the older on-device dictation model that Siri keyboards use.
import AVFoundation
import Foundation
import Speech

@main
struct AppleSpeech {
    static func main() async throws {
        let args = CommandLine.arguments
        guard args.count == 3 else {
            FileHandle.standardError.write("usage: apple-speech <locale> <audio>\n".data(using: .utf8)!)
            exit(2)
        }
        let locale = Locale(identifier: args[1])
        let speech = await SpeechTranscriber.supportedLocales.contains { $0.identifier(.bcp47) == locale.identifier(.bcp47) }
        let module: any SpeechModule = speech
            ? SpeechTranscriber(locale: locale, preset: .transcription)
            : DictationTranscriber(locale: locale, preset: .longDictation)
        if let request = try await AssetInventory.assetInstallationRequest(supporting: [module]) {
            try await request.downloadAndInstall()
        }
        let analyzer = SpeechAnalyzer(modules: [module])
        let collected = Task {
            var text = ""
            if let transcriber = module as? SpeechTranscriber {
                for try await result in transcriber.results where result.isFinal {
                    text += String(result.text.characters)
                }
            } else if let transcriber = module as? DictationTranscriber {
                for try await result in transcriber.results where result.isFinal {
                    text += String(result.text.characters)
                }
            }
            return text
        }
        let file = try AVAudioFile(forReading: URL(fileURLWithPath: args[2]))
        if let last = try await analyzer.analyzeSequence(from: file) {
            try await analyzer.finalizeAndFinish(through: last)
        } else {
            await analyzer.cancelAndFinishNow()
        }
        print(try await collected.value.trimmingCharacters(in: .whitespacesAndNewlines))
    }
}
