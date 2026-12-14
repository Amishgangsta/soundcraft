use super::*;
use craft_asr::transcribe::{FixedTranscriber, Transcript, Word, seconds_tick};
use craft_audio::AudioBuffer;
use soundcraft_model::{ChannelFormat, Clip, Session, SourceAudio, SourceId, TrackKind};

const RATE: u32 = 48_000;

/// A session with one 2 s audio clip starting at `start` samples, and a stand-in recogniser that
/// hears "hello" at 0.5 s and "world" at 1.5 s into whatever it is given.
fn engine_with_clip(start: i64) -> (Engine, ClipId) {
    let mut s = Session::default();
    let n = 2 * RATE as usize;
    let tone: Vec<f32> = (0..n).map(|i| (i as f32 * 0.05).sin() * 0.2).collect();
    s.pool.insert(SourceId(7), Arc::new(SourceAudio::new(AudioBuffer { sample_rate: RATE, channels: vec![tone] })));
    let t = s.add_track(TrackKind::Audio, ChannelFormat::Mono, Some("Dialogue"));
    let id = s.new_clip_id();
    crate::edit::place_clip(&mut s, t, Clip::audio(id, "line", SourceId(7), 0, start, n as i64));
    let mut e = Engine::new(s);
    let word = |text: &str, at: f64| Word { text: text.into(), start: seconds_tick(at), end: seconds_tick(at + 0.3), speaker: None, confidence: 0.9 };
    let transcript =
        Transcript { language: "en".into(), source: String::new(), speakers: Vec::new(), words: vec![word("hello", 0.5), word("world", 1.5)] };
    e.transcriber = Some(Arc::new(FixedTranscriber { transcript, id: "stand-in".into() }));
    (e, id)
}

fn words(v: &Value) -> Vec<(String, i64, i64)> {
    v["clips"][0]["words"]
        .as_array()
        .map(|ws| {
            ws.iter()
                .map(|w| (w["text"].as_str().unwrap_or_default().to_string(), w["start"].as_i64().unwrap_or(-1), w["end"].as_i64().unwrap_or(-1)))
                .collect()
        })
        .unwrap_or_default()
}

#[test]
fn words_sit_inside_their_clip_on_the_timeline_and_follow_it() {
    let (mut early, id) = engine_with_clip(0);
    let (mut late, late_id) = engine_with_clip(3 * RATE as i64);
    let a = words(&early.execute("transcript.clips", &json!({"clip": id.0})).unwrap());
    let b = words(&late.execute("transcript.clips", &json!({"clip": late_id.0})).unwrap());
    assert_eq!(a.iter().map(|w| w.0.as_str()).collect::<Vec<_>>(), ["hello", "world"]);
    let clip = late.session().find_clip(late_id).map(|(_, c)| c.range()).unwrap();
    for (_, start, end) in &b {
        assert!(clip.start <= *start && start < end && *end <= clip.end, "word {start}..{end} outside clip {}..{}", clip.start, clip.end);
    }
    // the same audio three seconds later: every word moves by the clip's move, in order
    for (x, y) in a.iter().zip(&b) {
        assert_eq!(y.1 - x.1, 3 * RATE as i64);
    }
    assert!(a[0].2 <= a[1].1, "words overlap or are out of order");
}

#[test]
fn says_why_it_cannot_transcribe() {
    let (mut e, id) = engine_with_clip(0);
    // nothing selected and no clip named
    assert!(e.execute("transcript.clips", &json!({})).is_err());
    // no stand-in and no model downloaded: the error names the download command
    e.transcriber = None;
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    e.speech_models = Some(dir.clone());
    let err = e.execute("transcript.clips", &json!({"clip": id.0})).unwrap_err().to_string();
    assert!(err.contains("download") || err.contains("cannot transcribe"), "{err}");
    let listed = e.execute("transcript.models", &json!({})).unwrap();
    assert!(listed["models"].as_array().is_some_and(|m| !m.is_empty() && m.iter().all(|m| m["installed"] == false)));
}

#[test]
fn removing_a_model_leaves_other_files_alone() {
    let (mut e, _) = engine_with_clip(0);
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    let m = models::find(models::DEFAULT_MODEL).unwrap();
    let folder = models::model_dir(&dir, m);
    std::fs::create_dir_all(&folder).unwrap();
    std::fs::write(folder.join(m.files[0].name), b"weights").unwrap();
    std::fs::write(folder.join("notes.txt"), b"mine").unwrap();
    e.speech_models = Some(dir.clone());
    let r = e.execute("transcript.remove_model", &json!({})).unwrap();
    assert!(r["freed"].as_u64().is_some_and(|n| n > 0));
    assert!(!folder.join(m.files[0].name).exists());
    assert!(folder.join("notes.txt").exists(), "a file the catalogue does not list was deleted");
}

#[test]
fn a_clip_longer_than_the_recogniser_takes_is_refused_not_cut_short() {
    let (mut e, _) = engine_with_clip(0);
    let s = e.session_mut();
    let t = s.add_track(TrackKind::Audio, ChannelFormat::Mono, Some("Interview"));
    let id = s.new_clip_id();
    // past the recogniser's hour: the clip's length is what counts, so no hour of audio is needed
    let long = craft_asr::audio::MAX_SAMPLES as i64 / asr::SAMPLE_RATE as i64 * RATE as i64 + RATE as i64;
    crate::edit::place_clip(s, t, Clip::audio(id, "interview", SourceId(7), 0, 0, long));
    let err = e.execute("transcript.clips", &json!({"clip": id.0})).unwrap_err().to_string();
    assert!(err.contains("interview"), "the refusal should name the clip: {err}");
}

#[test]
fn a_download_outside_the_automation_write_roots_is_refused_before_it_starts() {
    let (mut e, _) = engine_with_clip(0);
    let tmp = tempfile::tempdir().unwrap();
    let base = tmp.path();
    let (allowed, models_dir) = (base.join("allowed"), base.join("settings").join("speech-models"));
    std::fs::create_dir_all(&allowed).unwrap();
    std::fs::create_dir_all(&models_dir).unwrap();
    e.speech_models = Some(models_dir.clone());
    let roots = crate::file_access::AutomationRoots::new(&[allowed.as_path()], &[allowed.as_path()]).unwrap();
    let err = crate::file_access::confine(roots.as_ref(), || e.execute("transcript.download_model", &json!({}))).unwrap_err().to_string();
    let folder = models::model_dir(&models_dir, models::find(models::DEFAULT_MODEL).unwrap());
    // refused for the model's folder, before anything is fetched or created there
    assert!(err.contains(&folder.display().to_string()), "{err}");
    assert!(!folder.exists(), "the model folder was created outside the write roots");
}

#[test]
fn a_clip_longer_than_one_render_holds_is_refused_not_cut_short() {
    let (mut e, _) = engine_with_clip(0);
    let s = e.session_mut();
    let t = s.add_track(TrackKind::Audio, ChannelFormat::Surround51, Some("Surround interview"));
    let id = s.new_clip_id();
    // under the recogniser's hour, but past what one 5.1 render holds
    let limit = crate::io::render_limit(s.track(t).map_or(1, |t| t.channels())) as i64;
    let len = limit + RATE as i64;
    assert!(len < craft_asr::audio::MAX_SAMPLES as i64 / asr::SAMPLE_RATE as i64 * RATE as i64, "the case must sit under the hour");
    crate::edit::place_clip(s, t, Clip::audio(id, "surround interview", SourceId(7), 0, 0, len));
    let err = e.execute("transcript.clips", &json!({"clip": id.0})).unwrap_err().to_string();
    assert!(err.contains("surround interview"), "the refusal should name the clip: {err}");
}

#[test]
fn a_model_outside_the_automation_read_roots_is_not_read() {
    let (mut e, id) = engine_with_clip(0);
    let tmp = tempfile::tempdir().unwrap();
    let (allowed, models_dir) = (tmp.path().join("allowed"), tmp.path().join("settings").join("speech-models"));
    std::fs::create_dir_all(&allowed).unwrap();
    e.speech_models = Some(models_dir.clone());
    e.transcriber = None;
    let roots = crate::file_access::AutomationRoots::new(&[allowed.as_path()], &[allowed.as_path()]).unwrap();
    let err = crate::file_access::confine(roots.as_ref(), || e.execute("transcript.clips", &json!({"clip": id.0}))).unwrap_err().to_string();
    let folder = models::model_dir(&models_dir, models::find(models::DEFAULT_MODEL).unwrap());
    assert!(err.contains(&folder.display().to_string()), "refused for the model's files: {err}");
}

/// The session's kept words for `clip`, as `transcript.list` reports them.
fn kept(e: &mut Engine, clip: ClipId) -> Value {
    e.execute("transcript.list", &json!({"clip": clip.0})).unwrap()
}

#[test]
fn transcribed_words_are_kept_and_follow_their_clip() {
    let (mut e, id) = engine_with_clip(0);
    assert!(words(&kept(&mut e, id)).is_empty(), "nothing kept before transcribing");
    let heard = words(&e.execute("transcript.clips", &json!({"clip": id.0})).unwrap());
    assert_eq!(words(&kept(&mut e, id)), heard, "kept as heard");
    // moving the clip moves its words with it
    e.execute("edit.move_clips", &json!({"clips": [id.0], "by": RATE})).unwrap();
    let moved = words(&kept(&mut e, id));
    assert_eq!(moved.len(), heard.len());
    for (a, b) in heard.iter().zip(&moved) {
        assert_eq!((b.0.as_str(), b.1 - a.1), (a.0.as_str(), i64::from(RATE)));
    }
    // undo takes the words away again
    e.execute("edit.undo", &json!({})).unwrap();
    e.execute("edit.undo", &json!({})).unwrap();
    assert!(words(&kept(&mut e, id)).is_empty(), "undone");
}

#[test]
fn transcribing_again_replaces_the_words_and_clearing_removes_them() {
    let (mut e, id) = engine_with_clip(0);
    e.execute("transcript.clips", &json!({"clip": id.0})).unwrap();
    let once = words(&kept(&mut e, id));
    e.execute("transcript.clips", &json!({"clip": id.0})).unwrap();
    assert_eq!(words(&kept(&mut e, id)), once, "not doubled");
    let listed = kept(&mut e, id);
    let clip = e.session().find_clip(id).map(|(_, c)| c.range()).unwrap();
    let parts = listed["clips"][0]["transcribed"].as_array().cloned().unwrap_or_default();
    assert!(!parts.is_empty() && parts.iter().all(|p| clip.start <= p["start"].as_i64().unwrap() && p["end"].as_i64().unwrap() <= clip.end));
    let cleared = e.execute("transcript.clear", &json!({"clip": id.0})).unwrap();
    assert_eq!(cleared["removed_words"].as_u64(), Some(once.len() as u64));
    let after = kept(&mut e, id);
    assert!(words(&after).is_empty() && after["clips"][0]["transcribed"].as_array().is_some_and(Vec::is_empty));
}

#[test]
fn a_trimmed_clip_shows_only_the_words_inside_it_and_other_clips_keep_theirs() {
    let (mut e, id) = engine_with_clip(0);
    e.execute("transcript.clips", &json!({"clip": id.0})).unwrap();
    let all = words(&kept(&mut e, id));
    // a copy of the same audio further on, then the original cut down to its first second
    let s = e.session_mut();
    let track = s.find_clip(id).map(|(t, _)| t).unwrap();
    let copy = s.new_clip_id();
    crate::edit::place_clip(s, track, Clip::audio(copy, "again", SourceId(7), 0, 4 * i64::from(RATE), 2 * i64::from(RATE)));
    e.execute("edit.trim_clip", &json!({"clip": id.0, "end": RATE})).unwrap();
    let short = words(&kept(&mut e, id));
    assert!(short.len() < all.len() && short.iter().all(|w| w.2 <= i64::from(RATE)), "{short:?}");
    assert_eq!(words(&kept(&mut e, copy)).len(), all.len(), "the copy plays all of it");
    // clearing the short clip leaves the copy the words outside it
    e.execute("transcript.clear", &json!({"clip": id.0})).unwrap();
    assert_eq!(words(&kept(&mut e, copy)).len(), all.len() - short.len());
}

#[test]
fn kept_words_survive_save_and_open() {
    let (mut e, id) = engine_with_clip(0);
    let frames = 2 * u64::from(RATE);
    e.session_mut().sources.push(soundcraft_model::Source {
        id: SourceId(7),
        name: "line".into(),
        path: "line.wav".into(),
        channels: 1,
        frames,
        sample_rate: RATE,
        format: soundcraft_model::FileFormat::Wav,
        media_identity: None,
        original_media_identity: None,
        reference: Default::default(),
        time_reference: 0,
        unsaved: false,
    });
    e.execute("transcript.clips", &json!({"clip": id.0})).unwrap();
    let text = e.session().to_json().unwrap();
    let back = Session::from_json(&text).unwrap();
    assert_eq!(back.transcripts, e.session().transcripts);
    assert!(!back.transcripts.is_empty());
}
