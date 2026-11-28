//! wrapper/length_check.py: estimate where the model finished reading from the DiT plan's
//! pointer output (layer 0, heads 2/4), with the same float32 DP as the numpy version.

pub const LAST_WORD_TAIL_SECONDS: f64 = 0.3;
pub const TAIL_SECONDS: f64 = 0.5;
pub const FLOOR: f64 = 0.8;
pub const MARGIN: f64 = 1.1;
pub const RESYNTH_SHRINK: f64 = 0.10;
pub const MIN_SHRINK: f64 = 0.05;
const ABSORB_COST: f32 = 1.0;
const DIST_CAP: f32 = 3.0;
const SKIP_COST: f32 = 2.0;
const PUNCT_COST: f32 = 0.25;
pub const RETRIES: usize = 1;
pub const RETRY_GROWTH: f64 = 1.25;

pub struct DurationTokens {
    /// per valid token (BOS included), after the edge cap
    pub frames: Vec<f32>,
    /// sum without BOS and the sentence-final punctuation (a Python float sum)
    pub content_frames: f64,
}

fn argmin(v: &[f32]) -> usize {
    let mut best = 0;
    for (i, &x) in v.iter().enumerate() {
        if x < v[best] {
            best = i;
        }
    }
    best
}

fn minf(v: &[f32]) -> f32 {
    v.iter().cloned().fold(f32::INFINITY, f32::min)
}

/// length_check.reading_end: first step at which the monotone reading path reaches the
/// second-to-last token, or None if it never does.
pub fn reading_end(pointer: &[i32], text_len: usize, final_punct: bool) -> Option<usize> {
    let steps = pointer.len();
    if text_len < 3 || steps == 0 {
        return None;
    }
    let l = text_len;
    let last = l - 2;
    let p: Vec<f32> = pointer.iter().map(|&v| (v as f32).clamp(0.0, (l - 1) as f32)).collect();
    let pos: Vec<f32> = (0..l).map(|i| i as f32).collect();
    let flat: Vec<f32> = pos.iter().map(|&x| if x >= last as f32 { 0.0 } else { PUNCT_COST }).collect();
    let row = |v: f32| -> Vec<f32> {
        if final_punct && v == (l - 1) as f32 {
            flat.clone()
        } else {
            pos.iter().map(|&x| (v - x).abs().min(DIST_CAP)).collect()
        }
    };
    let mut cost = vec![vec![0f32; l]; steps];
    let mut done = vec![0f32; steps];
    let r0 = row(p[0]);
    for i in 0..l {
        cost[0][i] = r0[i] + SKIP_COST * pos[i];
    }
    done[0] = f32::INFINITY;
    let mut via = vec![0f32; l];
    via[0] = f32::INFINITY;
    for t in 1..steps {
        let prev = cost[t - 1].clone();
        // via[1:] = minimum.accumulate(prev - SKIP*pos)[:-1] + SKIP*(pos[1:] - 1)
        let mut acc = f32::INFINITY;
        for i in 1..l {
            acc = acc.min(prev[i - 1] - SKIP_COST * pos[i - 1]);
            via[i] = acc + SKIP_COST * (pos[i] - 1.0);
        }
        let r = row(p[t]);
        for i in 0..l {
            cost[t][i] = r[i] + prev[i].min(via[i]);
        }
        done[t] = ABSORB_COST + done[t - 1].min(minf(&prev[last..]));
    }
    let mut state: i64 = if done[steps - 1] <= minf(&cost[steps - 1]) { -1 } else { argmin(&cost[steps - 1]) as i64 };
    let mut end = None;
    let mut t = steps - 1;
    loop {
        if state != -1 && (state as usize) < last {
            break;
        }
        end = Some(t);
        if t == 0 {
            break;
        }
        if state == -1 {
            let tail = &cost[t - 1][last..];
            state = if done[t - 1] <= minf(tail) { -1 } else { (last + argmin(tail)) as i64 };
        } else {
            let s = state as usize;
            let mut back = cost[t - 1][..=s].to_vec();
            if s >= 1 {
                for (i, b) in back.iter_mut().enumerate().take(s) {
                    *b += SKIP_COST * ((s - 1) as f32 - pos[i]);
                }
            }
            state = argmin(&back) as i64;
        }
        t -= 1;
    }
    end
}

/// length_check.estimated_frames (frames_per_step = latent patch size).
pub fn estimated_frames(pointer: &[i32], text_len: usize, frames_per_step: usize, fps: f64, final_punct: bool,
                        tokens: Option<&DurationTokens>, lead: usize) -> Option<usize> {
    let end = reading_end(pointer, text_len, final_punct)?;
    let end_frames = ((end + 1) * frames_per_step) as f64;
    match tokens {
        Some(tk) if tk.frames.len() == text_len => {
            let tf = &tk.frames;
            let remain = if final_punct { tf[text_len - 2] as f64 } else { tf[text_len - 2] as f64 + tf[text_len - 1] as f64 };
            let frames = ((end_frames + remain + LAST_WORD_TAIL_SECONDS * fps) * MARGIN).ceil() as usize;
            Some(frames.max(lead + (FLOOR * tk.content_frames).ceil() as usize))
        }
        _ => Some(((end_frames + TAIL_SECONDS * fps) * MARGIN).ceil() as usize),
    }
}
