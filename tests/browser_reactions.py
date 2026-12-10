"""Headless UI check with fake WebSocket and microphone; real decoded Silero clips."""
import argparse
import json
from pathlib import Path
import soundfile as sf
from playwright.sync_api import sync_playwright

parser = argparse.ArgumentParser()
parser.add_argument("--url", default="http://127.0.0.1:8766")
args = parser.parse_args()
ROOT = Path(__file__).resolve().parents[1]

with sync_playwright() as p:
    browser = p.chromium.launch(executable_path="/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        headless=True, args=["--autoplay-policy=no-user-gesture-required"])
    context = browser.new_context()
    context.add_init_script("""(() => {
      window.__sounds = []; window.__micCalls = 0; window.__sent = [];
      const create = AudioContext.prototype.createBufferSource;
      AudioContext.prototype.createBufferSource = function() {
        const ctx = this, node = create.call(this), start = node.start.bind(node), stop = node.stop.bind(node);
        let event;
        node.start = (...args) => { event = {duration:node.buffer.duration, at:performance.now(), scheduled_ms:((args[0] ?? ctx.currentTime)-ctx.currentTime)*1000, stopped:false}; window.__sounds.push(event); return start(...args); };
        node.stop = (...args) => { if (event) event.stopped = true; return stop(...args); };
        return node;
      };
      Object.defineProperty(navigator.mediaDevices, 'getUserMedia', {value:async () => {
        window.__micCalls++; return new MediaStream();
      }});
      class FakeSocket {
        static OPEN = 1;
        constructor() { this.readyState = 1; this.turn = 0; window.__socket = this;
          setTimeout(() => this.emit({type:'connected',turn_id:0}), 30); }
        emit(data) { this.onmessage?.({data:JSON.stringify(data)}); }
        send(raw) {
          if (typeof raw !== 'string') return;
          const d = JSON.parse(raw);
          window.__sent.push(d);
          if (['speech_start','stop','reset','speech_misfire'].includes(d.type)) {
            this.turn++; setTimeout(() => this.emit({type:'cancelled',turn_id:this.turn}), 0);
          }
          if (d.type === 'speech_end') this.emit({type:'state',state:'thinking',turn_id:this.turn});
        }
        close() { this.readyState = 3; }
      }
      window.WebSocket = FakeSocket;
      window.__mainAudio = () => {
        window.__mainReady = performance.now();
        const s = window.__socket, id = s.turn;
        s.emit({type:'transcript',text:'Нужны ворота в Минске.',turn_id:id});
        s.emit({type:'text_delta',text:'Ответ готов.',turn_id:id});
        s.emit({type:'phrase',phrase_id:1,text:'Ответ готов.',turn_id:id});
        s.emit({type:'audio',chunk_id:1,phrase_id:1,sample_rate:16000,turn_id:id});
        s.onmessage({data:new Float32Array(8000).buffer});
        s.emit({type:'phrase_end',phrase_id:1,turn_id:id});
        s.emit({type:'done',turn_id:id});
      };
    })();""")
    errors = []

    def open_page():
        page = context.new_page()
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto(args.url)
        page.wait_for_function("!document.querySelector('#start').disabled")
        assert page.locator("#liveReactions").is_checked()
        page.evaluate("""() => { vad.MicVAD.new = async options => {
          window.__vadOptions = options;
          return {start:async()=>{},pause:async()=>{},destroy:async()=>{}};
        }; }""")
        page.locator("#start").click()
        page.wait_for_function("document.querySelector('#state').textContent === 'Слушаю вас'")
        page.wait_for_timeout(400)
        return page

    page = open_page()
    page.locator("#speechRate").select_option("slow")
    assert page.evaluate("__sent.at(-1).type === 'set_speech_rate' && __sent.at(-1).value === 'slow'")
    page.evaluate("__socket.emit({type:'speech_rate',value:'fast',source:'voice',turn_id:__socket.turn})")
    assert page.locator("#speechRate").input_value() == "fast"
    page.locator("#speechRate").select_option("normal")
    page.evaluate("__vadOptions.onSpeechStart()")
    page.wait_for_timeout(1500)
    page.evaluate("__vadOptions.onSpeechEnd(); __socket.emit({type:'knowledge',phase:'searching',turn_id:__socket.turn})")
    page.wait_for_function("__sounds.length === 1", timeout=4000)
    lookup_duration = sf.info(ROOT / "web/assets/reactions/0-lookup.wav").duration
    assert abs(page.evaluate("__sounds[0].duration") - lookup_duration) < .01
    assert page.locator("#metricFirst").inner_text() == "—"
    assert page.locator(".message.assistant").count() == 0
    page.evaluate("__mainAudio()")
    page.wait_for_function("__sounds.length === 2")
    assert page.evaluate("__sounds[0].stopped")
    slow_start_ms = page.evaluate("__sounds[1].at - __mainReady + __sounds[1].scheduled_ms")
    assert slow_start_ms < 80, slow_start_ms
    assert page.locator("#metricFirst").inner_text() != "—"
    assert page.locator(".message.assistant .body").all_text_contents() == ["Ответ готов."]
    page.wait_for_timeout(650)
    page.locator("#stop").click()
    page.close()

    page = open_page()
    page.evaluate("__vadOptions.onSpeechStart()")
    page.wait_for_timeout(100)
    page.evaluate("__vadOptions.onSpeechEnd(); __socket.emit({type:'knowledge',phase:'searching',turn_id:__socket.turn}); __socket.emit({type:'knowledge',phase:'complete',searched:true,turn_id:__socket.turn}); __mainAudio()")
    page.wait_for_timeout(1400)
    assert page.evaluate("__sounds.length") == 1, "Quick reply received a reaction"
    fast_start_ms = page.evaluate("__sounds[0].at - __mainReady + __sounds[0].scheduled_ms")
    assert fast_start_ms < 80, fast_start_ms
    page.locator("#stop").click()
    page.close()

    page = open_page()
    page.evaluate("__vadOptions.onSpeechStart()")
    page.wait_for_timeout(1500)
    page.evaluate("__vadOptions.onSpeechEnd(); __socket.emit({type:'knowledge',phase:'searching',turn_id:__socket.turn}); __socket.emit({type:'knowledge',phase:'complete',searched:true,turn_id:__socket.turn})")
    page.wait_for_function("__sounds.length === 1", timeout=4000)
    mm_duration = sf.info(ROOT / "web/assets/reactions/0-mm.wav").duration
    assert abs(page.evaluate("__sounds[0].duration") - mm_duration) < .01, "Completed search announced an ongoing lookup"
    page.locator("#stop").click()
    page.close()

    page = open_page()
    page.locator("#liveReactions").uncheck()
    page.evaluate("__vadOptions.onSpeechStart()")
    page.wait_for_timeout(1500)
    page.evaluate("__vadOptions.onSpeechEnd(); __socket.emit({type:'knowledge',phase:'searching',turn_id:__socket.turn})")
    page.wait_for_timeout(1300)
    assert page.evaluate("__sounds.length") == 0
    page.evaluate("__mainAudio()")
    disabled_start_ms = page.evaluate("__sounds[0].at - __mainReady + __sounds[0].scheduled_ms")
    assert disabled_start_ms < 80
    page.locator("#stop").click()
    page.close()

    page = open_page()
    page.evaluate("__vadOptions.onSpeechStart()")
    page.wait_for_timeout(1500)
    page.evaluate("__vadOptions.onSpeechEnd()")
    page.wait_for_timeout(300)
    page.evaluate("__vadOptions.onSpeechStart()")
    page.wait_for_timeout(1200)
    assert page.evaluate("__sounds.length") == 0, "Cancelled reaction arrived late"
    page.locator("#stop").click()
    page.close()
    assert not errors, errors

    page = open_page()
    page.evaluate("__mainAudio()")
    page.wait_for_timeout(650)
    page.evaluate("__vadOptions.onSpeechStart(); __socket.emit({type:'transcript',text:'Расскажи о воротах.',turn_id:__socket.turn}); __vadOptions.onSpeechEnd(); __socket.emit({type:'error',message:'PolyStrata слишком долго не отвечает. История сохранена.',turn_id:__socket.turn})")
    assert page.locator("#error").is_visible()
    assert "Расскажи о воротах." in page.locator(".message.user .body").all_text_contents()
    page.evaluate("__vadOptions.onSpeechStart(); __vadOptions.onSpeechEnd(); __mainAudio()")
    assert page.locator("#error").is_hidden()
    assert "Расскажи о воротах." in page.locator(".message.user .body").all_text_contents()
    assert page.locator(".message.assistant .body").count() == 2
    page.locator("#stop").click()
    page.close()
    assert not errors, errors
    report = {"input":"stub microphone, fake WebSocket; no real user session",
              "clips":"real Silero WAV decoded in Chrome", "checks":["delayed reaction", "main answer preemption",
              "useful-audio metric unchanged by reaction", "no reaction in history", "quick reply", "barge-in and late cancellation"],
              "lookup_checks":["search phrase only during ongoing search", "completed search uses neutral mm", "disabled toggle", "timeout and retry preserve visible history", "three tempo options and voice-command UI synchronization"],
              "main_ready_to_scheduled_playback_ms":{"slow_with_reaction":round(slow_start_ms,2), "fast":round(fast_start_ms,2), "disabled":round(disabled_start_ms,2)},
              "timing_scope":"AudioContext scheduled playback, excludes physical audio device; main PCM readiness supplied by test",
              "browser_errors":errors}
    output = ROOT / "test-results/reactions.json"
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report, ensure_ascii=False))
    browser.close()
