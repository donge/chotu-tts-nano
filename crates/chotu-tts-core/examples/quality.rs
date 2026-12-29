//! Compare PCM output across `.ctts` weight variants (fp32 / i8 / i4).
//!
//! cargo run --release -p chotu-tts-core --example quality -- \
//!     assets/voice_zf_wenjing.bin models/fp32.ctts models/i8.ctts models/i4g64.ctts

use std::env;
use std::fs;

use chotu_tts_core::ChotuStreamEngine;

const IDS: [u32; 17] = [50, 86, 54, 156, 57, 135, 56, 156, 72, 56, 57, 135, 65, 156, 87, 54, 46];

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: quality <voice.bin> <weights.ctts> [more.ctts ...]");
        std::process::exit(2);
    }
    let voice_bytes = fs::read(&args[1]).expect("voice");
    let voice: Vec<f32> = voice_bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    assert_eq!(voice.len(), 224);

    // run the phrase twice so the streaming state is exercised
    let ids: Vec<u32> = IDS.iter().chain(IDS.iter()).copied().collect();

    let mut outputs: Vec<Vec<f32>> = Vec::new();
    let mut names: Vec<&str> = Vec::new();
    for path in &args[2..] {
        let bytes = fs::read(path).expect("weights");
        let t = std::time::Instant::now();
        let mut eng = ChotuStreamEngine::from_bytes(&bytes).expect("parse");
        let load = t.elapsed();
        eng.reset();
        let mut pcm = Vec::new();
        let (chunk, look) = (8usize, 8usize);
        let mut pos = 0;
        while pos < ids.len() {
            let commit = chunk.min(ids.len() - pos);
            let end = (pos + commit + look).min(ids.len());
            let out = eng.step(&ids[pos..end], &voice, commit).expect("step");
            pcm.extend(out);
            pos += commit;
        }
        println!("{path}: {} samples ({:.3} s), load {:?}", pcm.len(),
                 pcm.len() as f32 / 24_000.0, load);
        let stem = std::path::Path::new(path).file_stem().and_then(|s| s.to_str()).unwrap_or("out");
        let dump = std::path::Path::new("results/pcm");
        std::fs::create_dir_all(dump).expect("mkdir");
        let mut raw = Vec::with_capacity(pcm.len() * 4);
        for v in &pcm {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        std::fs::write(dump.join(format!("{stem}.f32")), raw).expect("dump pcm");
        names.push(path);
        outputs.push(pcm);
    }

    let reference = &outputs[0];
    println!("\nreference: {}", names[0]);
    for (i, pcm) in outputs.iter().enumerate().skip(1) {
        let n = pcm.len().min(reference.len());
        if pcm.len() != reference.len() {
            println!("  warning: length {} != {}", pcm.len(), reference.len());
        }
        let (mut se, mut sr, mut dot, mut sa, mut sb, mut maxd) = (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f32);
        for k in 0..n {
            let a = reference[k] as f64;
            let b = pcm[k] as f64;
            se += (a - b) * (a - b);
            sr += a * a;
            dot += a * b;
            sa += a * a;
            sb += b * b;
            maxd = maxd.max((a - b).abs() as f32);
        }
        let snr = 10.0 * (sr / se.max(1e-30)).log10();
        let corr = dot / (sa.sqrt() * sb.sqrt()).max(1e-30);
        println!("{:>28}: corr {:.6}  SNR {:6.2} dB  max|d| {:.5}",
                 names[i], corr, snr, maxd);
    }
}
