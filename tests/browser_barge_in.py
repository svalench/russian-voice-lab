"""Real VAD + real LFM chain; synthetic quieter speech interrupts a playing reply."""
import argparse
import json
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument("--url", default="http://127.0.0.1:8765")
args = parser.parse_args()
output = ROOT / "test-results"
output.mkdir(exist_ok=True)
initial = (ROOT / ".cache/lfm-russian-explicit-ru/weather-input.wav").read_bytes()
quiet = (ROOT / ".cache/quiet-barge-in.wav").read_bytes()

with sync_playwright() as p:
    chrome = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
    browser = p.chromium.launch(executable_path=chrome, headless=True,
                                args=["--autoplay-policy=no-user-gesture-required"])
    context = browser.new_context(viewport={"width": 1440, "height": 1000})
    context.add_init_script("""(() => {
      navigator.mediaDevices.getUserMedia = async () => {
        const ctx = new AudioContext(); await ctx.resume();
        const destination = ctx.createMediaStreamDestination();
        const zero = ctx.createConstantSource(), gain = ctx.createGain(); gain.gain.value = 0;
        zero.connect(gain).connect(destination); zero.start();
        window.__feed = async (kind) => {
          const bytes = await (await fetch('/fixture-' + kind + '.wav')).arrayBuffer();
          const buffer = await ctx.decodeAudioData(bytes);
          const source = ctx.createBufferSource(); source.buffer = buffer; source.connect(destination);
          const began = performance.now();
          const ended = new Promise(resolve => { source.onended = () => resolve(performance.now()); });
          source.start(); window.__inputEnded = ended; return began;
        };
        return destination.stream;
      };
    })();""")
    page = context.new_page()
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.route("**/fixture-initial.wav", lambda route: route.fulfill(body=initial, content_type="audio/wav"))
    page.route("**/fixture-quiet.wav", lambda route: route.fulfill(body=quiet, content_type="audio/wav"))
    page.goto(args.url)
    page.wait_for_function("!document.querySelector('#start').disabled", timeout=60000)
    status = page.request.get(args.url + "/api/status").json()
    assert status["backend"] == "lfm-text" and status["recover_partial_history"] is False
    assert page.locator("#pause").input_value() == "0"
    page.evaluate("""() => {
      window.__vadEvents = [];
      const original = vad.MicVAD.new.bind(vad.MicVAD);
      vad.MicVAD.new = async (options) => {
        window.__vadSettings = {pause: options.redemptionMs, minSpeech: options.minSpeechMs, threshold: options.positiveSpeechThreshold};
        for (const key of ['onSpeechStart','onSpeechEnd','onVADMisfire']) {
          const callback = options[key];
          options[key] = (...args) => { window.__vadEvents.push({kind:key,at:performance.now()}); return callback(...args); };
        }
        return original(options);
      };
    }""")
    page.locator("#start").click()
    page.wait_for_function("document.querySelector('#state').textContent === 'Слушаю вас'", timeout=30000)
    page.evaluate("window.__feed('initial')")
    page.evaluate("window.__inputEnded")
    page.wait_for_function("document.querySelector('#state').textContent === 'Говорю'", timeout=60000)
    began = page.evaluate("window.__feed('quiet')")
    page.locator(".message.assistant.interrupted").first.wait_for(timeout=15000)
    interrupt_ms = round(page.evaluate("performance.now()") - began)
    page.evaluate("window.__inputEnded")
    page.wait_for_function("Array.from(document.querySelectorAll('.message.user .body')).some(el => el.textContent.toLowerCase().includes('яблоко'))", timeout=60000)
    page.wait_for_function("document.querySelector('#state').textContent === 'Слушаю вас'", timeout=60000)
    assert page.locator("#error").is_hidden(), page.locator("#error").inner_text()
    assert not errors, errors
    report = {
        "models": status["model_ids"], "input": "synthetic Silero; quieter speech with added white noise, no human microphone",
        "settings": page.evaluate("window.__vadSettings"), "speech_start_to_interrupted_ms": interrupt_ms,
        "user_turns": page.locator(".message.user .body").all_text_contents(),
        "vad_events": page.evaluate("window.__vadEvents"), "browser_errors": errors,
    }
    page.screenshot(path=str(output / "lfm-barge-in.png"), full_page=True)
    page.locator("#stop").click()
    (output / "lfm-barge-in.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report, ensure_ascii=False))
    browser.close()
