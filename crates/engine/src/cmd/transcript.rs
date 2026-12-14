//! Speech to text (gaps G-18): transcribe clips with craft-asr's local recognisers, and list,
//! download and remove the speech models they run on.
//!
//! Recognition runs on this machine; the audio never leaves it. A model is downloaded only by
//! `transcript.download_model`, which hosts run after showing the size, source and licence that
//! `transcript.models` reports: running the command is the consent. Without the `whisper` feature
//! the commands still list the catalogue and say that this build cannot transcribe.
//!
//! `transcript.clips` keeps the words in the session (`Session::transcripts`), timed in each
//! clip's audio source, so they are saved with it and stay on the audio when a clip moves.
//! `transcript.list` reads them back on the timeline; `transcript.clear` removes them.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use craft_asr::transcribe::{self as asr, Options, Transcriber, models};
use serde_json::{Value, json};
use soundcraft_model::{Clip, ClipContent, ClipId, Session, SourceId, Transcript, TranscriptSpan, TranscriptWord};
use soundcraft_time::Samples;

use super::{CommandSpec, always, bad, clip_ids_param, str_param};
use crate::{Engine, Result, cmd};

pub fn specs() -> Vec<CommandSpec> {
    vec![
        cmd!(
            query "transcript.models",
            "Speech Models",
            [],
            None,
            "{} — the speech models this build knows: id, name, languages, size in bytes, licence, author, source and whether each is installed; `transcribe` and `download` say whether this build can run and fetch them",
            always,
            list_models
        ),
        cmd!(
            noundo "transcript.download_model",
            "Download Speech Model",
            [],
            None,
            "{model?: 'whisper-base'} — downloads the model into the speech-model folder, checking each file's size and SHA-256; show its size, source and licence (transcript.models) before running this",
            always,
            download_model
        ),
        cmd!(
            noundo "transcript.remove_model",
            "Remove Speech Model",
            [],
            None,
            "{model?: 'whisper-base'} — deletes a downloaded model's files (only the catalogue's own files)",
            always,
            remove_model
        ),
        cmd!(
            "transcript.clips",
            "Transcribe Clips",
            [],
            None,
            "{clips?: [ids], clip?: id, model?: 'whisper-base', language?: 'en'} (default: the selected clips) — the words spoken in each audio clip as heard (gain and fades applied), with start and end in session samples; keeps them with the session in place of earlier words for the same audio (undoable)",
            always,
            transcribe_clips
        ),
        cmd!(
            query "transcript.list",
            "Clip Transcripts",
            [],
            None,
            "{clips?: [ids], clip?: id} (default: the selected clips) — the kept words of each audio clip, start and end in session samples, and `transcribed`: the parts of the clip that were transcribed (a part with no words had no speech)",
            always,
            list_transcripts
        ),
        cmd!(
            "transcript.clear",
            "Clear Clip Transcripts",
            [],
            None,
            "{clips?: [ids], clip?: id} (default: the selected clips) — removes the kept words of each clip's audio (undoable); other clips of the same source keep words outside it",
            always,
            clear_transcripts
        ),
    ]
}

/// The speech-model folder: the engine's [`Engine::speech_models`], set by the app from its
/// settings folder.
fn models_dir(e: &Engine, cmd: &str) -> Result<PathBuf> {
    e.speech_models.clone().ok_or_else(|| bad(cmd, "no folder for speech models (the app has no settings folder)"))
}

/// May the catalogue files of `m` in `dir` be read? Each file is checked, not only the folder, so a
/// link inside it cannot lead outside the automation read roots.
fn check_model_read(dir: &Path, m: &models::ModelInfo) -> std::result::Result<(), String> {
    let folder = models::model_dir(dir, m);
    m.files.iter().try_for_each(|f| crate::file_access::check_read(folder.join(f.name)))
}

fn model_param(cmd: &str, p: &Value) -> Result<&'static models::ModelInfo> {
    let id = str_param(p, "model").unwrap_or(models::DEFAULT_MODEL);
    models::find(id).ok_or_else(|| bad(cmd, format!("unknown speech model `{id}` (transcript.models lists them)")))
}

fn list_models(e: &mut Engine, _: &Value) -> Result<Value> {
    let dir = e.speech_models.clone();
    let list: Vec<Value> = models::catalogue()
        .iter()
        .map(|m| {
            json!({
                "id": m.id,
                "name": m.name,
                "multilingual": m.multilingual,
                "description": m.description,
                "size": m.size(),
                "license": m.license,
                "license_url": m.license_url,
                "author": m.author,
                "source": m.source,
                "installed": dir.as_deref().is_some_and(|d| check_model_read(d, m).is_ok() && models::installed(d, m)),
            })
        })
        .collect();
    Ok(json!({
        "models": list,
        "default": models::DEFAULT_MODEL,
        "transcribe": asr::available(),
        "download": cfg!(feature = "speech-download"),
        "dir": dir.map(|d| d.to_string_lossy().into_owned()),
    }))
}

fn download_model(e: &mut Engine, p: &Value) -> Result<Value> {
    let cmd = "transcript.download_model";
    let m = model_param(cmd, p)?;
    let dir = models_dir(e, cmd)?;
    // `size` is the model's size on disk, not what this call transferred: files already there and
    // verified are kept, not fetched again
    // the download reads and writes there itself, so the automation roots are checked first
    crate::file_access::check_write(models::model_dir(&dir, m)).map_err(|err| bad(cmd, err))?;
    check_model_read(&dir, m).map_err(|err| bad(cmd, err))?;
    if models::installed(&dir, m) {
        return Ok(json!({"model": m.id, "installed": true, "size": m.size()}));
    }
    fetch(&dir, m).map_err(|err| bad(cmd, format!("{}: {err}", m.name)))?;
    Ok(json!({"model": m.id, "installed": models::installed(&dir, m), "size": m.size()}))
}

/// Download the missing files of `m` into `dir`.
#[cfg(feature = "speech-download")]
fn fetch(dir: &Path, m: &models::ModelInfo) -> std::result::Result<(), String> {
    let manifest = m.manifest();
    let mut consent = craft_asr::Consent::new();
    // running the command is the consent: the host showed the size, source and licence first
    consent.accept(&manifest).map_err(|err| err.to_string())?;
    craft_asr::download_with(&consent, &manifest, &models::model_dir(dir, m), &craft_asr::HttpTransport::new(), &mut |_, _| {})
        .map_err(|err| err.to_string())
}

#[cfg(not(feature = "speech-download"))]
fn fetch(_: &Path, _: &models::ModelInfo) -> std::result::Result<(), String> {
    Err("model downloads are not available in this build (built without the `speech-download` feature)".into())
}

fn remove_model(e: &mut Engine, p: &Value) -> Result<Value> {
    let cmd = "transcript.remove_model";
    let m = model_param(cmd, p)?;
    let dir = models::model_dir(&models_dir(e, cmd)?, m);
    // only the catalogue's files and the download's provenance sidecar: nothing else in the folder
    let names: Vec<&str> = m.files.iter().map(|f| f.name).chain(["manifest.json"]).collect();
    let freed = crate::io::remove_named_files(&dir, &names).map_err(|err| bad(cmd, err.to_string()))?;
    Ok(json!({"model": m.id, "freed": freed}))
}

/// The recogniser for `p`: the engine's own [`Engine::transcriber`] when one is set (tests and
/// agents that bring their own transcript), otherwise the downloaded model.
fn transcriber(e: &Engine, cmd: &str, p: &Value) -> Result<Arc<dyn Transcriber>> {
    if let Some(t) = &e.transcriber {
        return Ok(Arc::clone(t));
    }
    let m = model_param(cmd, p)?;
    let dir = models_dir(e, cmd)?;
    check_model_read(&dir, m).map_err(|err| bad(cmd, err))?;
    if !asr::available() {
        return Err(bad(cmd, "this build cannot transcribe (built without the `whisper` feature)"));
    }
    if !models::installed(&dir, m) {
        return Err(bad(cmd, format!("{} is not downloaded yet (transcript.download_model)", m.name)));
    }
    asr::load(&dir, m.id).map_err(|err| bad(cmd, err.to_string()))
}

fn transcribe_clips(e: &mut Engine, p: &Value) -> Result<Value> {
    let cmd = "transcript.clips";
    let ids: Vec<ClipId> = clip_ids_param(e, p);
    if ids.is_empty() {
        return Err(bad(cmd, "no clips: pass `clips`, or select audio clips"));
    }
    let t = transcriber(e, cmd, p)?;
    let opts = Options { language: str_param(p, "language").map(str::to_string), ..Options::default() };
    let s = e.session();
    let rate = s.sample_rate.hz();
    let mut out = Vec::new();
    let mut heard = Vec::new();
    for id in ids {
        let Some((track, clip)) = s.find_clip(id) else {
            return Err(bad(cmd, format!("no clip {}", id.0)));
        };
        if !matches!(clip.content, ClipContent::Audio { .. }) {
            return Err(bad(cmd, format!("clip {} has no audio", id.0)));
        }
        // the recogniser takes at most `MAX_SAMPLES` (an hour) and the resampler drops the rest
        // without a word: refuse a longer clip rather than return part of it as the whole
        let range = clip.range();
        let seconds = (range.end - range.start) as f64 / f64::from(rate);
        if seconds > craft_asr::audio::MAX_SAMPLES as f64 / f64::from(asr::SAMPLE_RATE) {
            return Err(bad(cmd, format!("clip {} ({}) is {:.0} minutes long; transcription takes up to 60", id.0, clip.name, seconds / 60.0)));
        }
        // nor a clip longer than one offline render holds, which would come back cut short too
        let channels = s.track(track).map_or(1, |t| t.channels());
        crate::io::refuse_longer(s, cmd, &clip.name, "transcribe", range.end - range.start, crate::io::render_limit(channels))?;
        // the clip as heard on its track: gain, envelope and fades applied
        let audio = crate::io::render_track_checked(s, track, range, &clip.name, soundcraft_mix::render_clips)?;
        let mono = asr::downmix(&audio);
        let speech = craft_asr::audio::resample_linear(&mono, rate, asr::SAMPLE_RATE);
        let words = t.transcribe(&speech, &opts, &mut |_, _| true).map_err(|err| bad(cmd, format!("clip {}: {err}", id.0)))?;
        let at = |tick: craft_time::Tick| range.start + ticks_to_samples(tick, rate);
        let list: Vec<Value> = words
            .words
            .iter()
            .map(|w| json!({"text": w.text, "start": at(w.start), "end": at(w.end), "confidence": w.confidence, "speaker": w.speaker}))
            .collect();
        out.push(json!({"clip": id.0, "track": track.0, "language": words.language, "speakers": words.speakers.len(), "words": list}));
        if let Some((source, window)) = source_window(clip) {
            let kept = words
                .words
                .iter()
                .map(|w| TranscriptWord {
                    start: to_source(clip, at(w.start)),
                    end: to_source(clip, at(w.end)),
                    text: w.text.trim().to_string(),
                    confidence: w.confidence,
                    speaker: w.speaker.unwrap_or(0),
                })
                .collect();
            heard.push((source, window, words.language.clone(), kept));
        }
    }
    let model = t.id().to_string();
    let s = e.session_mut();
    for (source, window, language, words) in heard {
        keep(s, source, window, TranscriptSpan { start: window.0, end: window.1, model: model.clone(), language }, words);
    }
    Ok(json!({"model": model, "clips": out}))
}

/// The audio source of an audio clip and the stretch of it the clip plays: `start..end` in
/// source samples.
fn source_window(clip: &Clip) -> Option<(SourceId, (Samples, Samples))> {
    let ClipContent::Audio { source, offset } = clip.content else { return None };
    Some((source, (offset, to_source(clip, clip.end()).max(offset + 1))))
}

/// The clip's stretch, or 1 when it holds none that can be used (as the mixer reads it).
fn stretch(clip: &Clip) -> f64 {
    if clip.stretch.is_finite() && clip.stretch > 0.0 { clip.stretch } else { 1.0 }
}

/// A timeline position inside `clip` as a position in its source (the mixer plays
/// `offset + (at - start) / stretch`).
fn to_source(clip: &Clip, at: Samples) -> Samples {
    clip.source_offset().saturating_add(((at - clip.start) as f64 / stretch(clip)).round() as Samples)
}

/// A source position as a timeline position for `clip`.
fn to_timeline(clip: &Clip, at: Samples) -> Samples {
    clip.start.saturating_add(((at - clip.source_offset()) as f64 * stretch(clip)).round() as Samples)
}

/// Cut `window` (source samples) out of the source's transcript: words that touch it and the
/// spans' parts inside it go; spans around it keep their model and language.
fn cut(t: &mut Transcript, (start, end): (Samples, Samples)) {
    t.words.retain(|w| w.end <= start || end <= w.start);
    t.spans = std::mem::take(&mut t.spans)
        .into_iter()
        .flat_map(|sp| {
            let before = (sp.start < start).then(|| TranscriptSpan { end: sp.end.min(start), ..sp.clone() });
            let after = (end < sp.end).then(|| TranscriptSpan { start: sp.start.max(end), ..sp });
            before.into_iter().chain(after)
        })
        .collect();
}

/// The frames of `source`, as the session lists it (unlimited when it is not listed yet).
fn source_frames(s: &Session, source: SourceId) -> u64 {
    s.sources.iter().find(|x| x.id == source).map_or(u64::MAX, |x| x.frames)
}

/// Put `words` heard in `span` of `source` into the session in place of what was kept there.
fn keep(s: &mut Session, source: SourceId, window: (Samples, Samples), span: TranscriptSpan, words: Vec<TranscriptWord>) {
    let frames = source_frames(s, source);
    let mut t = match s.transcripts.iter().position(|t| t.source == source) {
        Some(i) => s.transcripts.remove(i),
        None => Transcript { source, spans: Vec::new(), words: Vec::new() },
    };
    cut(&mut t, window);
    t.spans.push(span);
    t.words.extend(words);
    if let Some(t) = t.sanitized(frames) {
        s.transcripts.push(t);
    }
}

/// The selected or named clips, each an audio clip of the session.
fn audio_clips<'a>(e: &'a Engine, cmd: &str, p: &Value) -> Result<Vec<(soundcraft_model::TrackId, &'a Clip)>> {
    let ids: Vec<ClipId> = clip_ids_param(e, p);
    if ids.is_empty() {
        return Err(bad(cmd, "no clips: pass `clips`, or select audio clips"));
    }
    ids.into_iter()
        .map(|id| match e.session().find_clip(id) {
            Some((track, clip)) if matches!(clip.content, ClipContent::Audio { .. }) => Ok((track, clip)),
            Some(_) => Err(bad(cmd, format!("clip {} has no audio", id.0))),
            None => Err(bad(cmd, format!("no clip {}", id.0))),
        })
        .collect()
}

/// A kept word placed on the timeline for one clip.
pub struct ClipWord<'a> {
    pub start: Samples,
    pub end: Samples,
    pub word: &'a TranscriptWord,
}

/// The kept words `clip` plays, wholly inside it, in order, on the timeline.
pub fn clip_words<'a>(s: &'a Session, clip: &Clip) -> Vec<ClipWord<'a>> {
    let Some((source, (start, end))) = source_window(clip) else { return Vec::new() };
    s.transcripts
        .iter()
        .filter(|t| t.source == source)
        .flat_map(|t| &t.words)
        .filter(|w| start <= w.start && w.end <= end)
        .map(|word| ClipWord { start: to_timeline(clip, word.start), end: to_timeline(clip, word.end), word })
        .collect()
}

/// The parts of `clip` that were transcribed, on the timeline, with the span each came from.
pub fn clip_spans<'a>(s: &'a Session, clip: &Clip) -> Vec<(Samples, Samples, &'a TranscriptSpan)> {
    let Some((source, (start, end))) = source_window(clip) else { return Vec::new() };
    s.transcripts
        .iter()
        .filter(|t| t.source == source)
        .flat_map(|t| &t.spans)
        .filter(|sp| sp.start < end && start < sp.end)
        .map(|sp| (to_timeline(clip, sp.start.max(start)), to_timeline(clip, sp.end.min(end)), sp))
        .collect()
}

fn list_transcripts(e: &mut Engine, p: &Value) -> Result<Value> {
    let s = e.session();
    let clips = audio_clips(e, "transcript.list", p)?;
    let out: Vec<Value> = clips
        .into_iter()
        .map(|(track, clip)| {
            let words: Vec<Value> = clip_words(s, clip)
                .iter()
                .map(|w| json!({"text": w.word.text, "start": w.start, "end": w.end, "confidence": w.word.confidence, "speaker": w.word.speaker}))
                .collect();
            let transcribed: Vec<Value> =
                clip_spans(s, clip).iter().map(|(a, b, sp)| json!({"start": a, "end": b, "model": sp.model, "language": sp.language})).collect();
            json!({"clip": clip.id.0, "track": track.0, "transcribed": transcribed, "words": words})
        })
        .collect();
    Ok(json!({"clips": out}))
}

fn clear_transcripts(e: &mut Engine, p: &Value) -> Result<Value> {
    let windows: Vec<(SourceId, (Samples, Samples))> =
        audio_clips(e, "transcript.clear", p)?.into_iter().filter_map(|(_, c)| source_window(c)).collect();
    let s = e.session_mut();
    let before: usize = s.transcripts.iter().map(|t| t.words.len()).sum();
    for (source, window) in windows {
        if let Some(t) = s.transcripts.iter_mut().find(|t| t.source == source) {
            cut(t, window);
        }
    }
    s.transcripts.retain(|t| !t.spans.is_empty());
    let after: usize = s.transcripts.iter().map(|t| t.words.len()).sum();
    Ok(json!({"removed_words": before - after}))
}

/// Media time in ticks as samples at `rate`, rounded to the nearest sample.
fn ticks_to_samples(t: craft_time::Tick, rate: u32) -> i64 {
    let per_second = craft_time::TICKS_PER_SECOND as i128;
    ((t.0 as i128 * rate as i128 + per_second / 2) / per_second) as i64
}

#[cfg(test)]
mod tests;
