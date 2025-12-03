use anyhow::Result;
use clap::Parser;
use log::info;
use std::path::PathBuf;

/// GPT-SoVITS Text-to-Speech System in Rust
#[derive(Parser, Debug)]
#[command(author, version, about, long_about = None)]
struct Args {
    /// Path to the GPT model file
    #[arg(long)]
    gpt_model: Option<PathBuf>,

    /// Path to the SoVITS model file
    #[arg(long)]
    sovits_model: Option<PathBuf>,

    /// Reference audio file path
    #[arg(long)]
    ref_audio: Option<PathBuf>,

    /// Reference text
    #[arg(long)]
    ref_text: Option<String>,

    /// Target text to synthesize
    #[arg(long)]
    text: Option<String>,

    /// Language of the reference audio
    #[arg(long, default_value = "zh")]
    ref_language: String,

    /// Language of the target text
    #[arg(long, default_value = "zh")]
    text_language: String,

    /// Output WAV file path
    #[arg(long)]
    output: Option<PathBuf>,
    
    /// Run in server mode
    #[arg(long)]
    server: bool,
}

mod models;
mod audio;
mod text_processing;
mod inference;
mod api;

#[tokio::main]
async fn main() -> Result<()> {
    env_logger::init();
    
    let args = Args::parse();
    
    if args.server {
        // Start web server
        api::start_server().await?;
    } else {
        // Run CLI inference
        run_cli(args).await?;
    }
    
    Ok(())
}

async fn run_cli(args: Args) -> Result<()> {
    info!("Starting GPT-SoVITS inference in CLI mode");
    
    // Validate required arguments
    if args.gpt_model.is_none() || args.sovits_model.is_none() {
        eprintln!("Error: Both --gpt-model and --sovits-model are required for CLI mode");
        std::process::exit(1);
    }
    
    if args.text.is_none() {
        eprintln!("Error: --text is required for CLI mode");
        std::process::exit(1);
    }
    
    let gpt_model_path = args.gpt_model.unwrap();
    let sovits_model_path = args.sovits_model.unwrap();
    let target_text = args.text.unwrap();
    
    // Perform text-to-speech synthesis
    let audio_data = inference::synthesize_speech(
        &gpt_model_path,
        &sovits_model_path,
        args.ref_audio.as_deref(),
        args.ref_text.as_deref(),
        &args.ref_language,
        &target_text,
        &args.text_language,
    )?;
    
    // Save output if path provided
    if let Some(output_path) = args.output {
        audio::save_wav(&audio_data, 22050, &output_path)?;
        info!("Audio saved to: {:?}", output_path);
    } else {
        eprintln!("Warning: No output path specified, audio not saved");
    }
    
    Ok(())
}