use crate::inference::synthesize_speech;
use crate::audio::save_wav;
use anyhow::Result;
use axum::{
    extract::State,
    http::StatusCode,
    response::IntoResponse,
    routing::{get, post},
    Json, Router,
};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;
use std::sync::Arc;
use tokio::sync::Mutex;
use tower_http::cors::{Any, CorsLayer};

#[derive(Clone)]
struct AppState {
    // In a real implementation, you would store loaded models here
    // For now, using a mutex to simulate shared state
    models_loaded: Arc<Mutex<bool>>,
}

#[derive(Deserialize)]
struct TtsRequest {
    text: String,
    reference_audio: Option<String>,
    reference_text: Option<String>,
    reference_language: Option<String>,
    target_language: Option<String>,
    gpt_model_path: String,
    sovits_model_path: String,
    top_p: Option<f32>,
    temperature: Option<f32>,
    output_path: Option<String>,
}

#[derive(Serialize)]
struct TtsResponse {
    success: bool,
    message: String,
    output_file: Option<String>,
}

pub async fn start_server() -> Result<()> {
    println!("Starting GPT-SoVITS web server...");
    
    let state = AppState {
        models_loaded: Arc::new(Mutex::new(false)),
    };
    
    let cors = CorsLayer::new()
        .allow_origin(Any)
        .allow_methods(Any)
        .allow_headers(Any);
    
    let app = Router::new()
        .route("/", get(root))
        .route("/tts", post(tts_handler))
        .route("/health", get(health_check))
        .layer(cors)
        .with_state(state);
    
    let listener = tokio::net::TcpListener::bind("0.0.0.0:8080").await?;
    println!("Server running on http://0.0.0.0:8080");
    
    axum::serve(listener, app).await?;
    
    Ok(())
}

async fn root() -> impl IntoResponse {
    "GPT-SoVITS Rust API Server"
}

async fn health_check() -> impl IntoResponse {
    Json(serde_json::json!({
        "status": "healthy",
        "service": "gpt_sovits_rust"
    }))
}

async fn tts_handler(
    State(state): State<AppState>,
    Json(payload): Json<TtsRequest>,
) -> impl IntoResponse {
    let mut models_loaded = state.models_loaded.lock().await;
    
    // Process the TTS request
    match process_tts_request(payload).await {
        Ok(response) => {
            *models_loaded = true; // Mark models as loaded after first successful request
            (StatusCode::OK, Json(response))
        }
        Err(e) => {
            eprintln!("TTS processing error: {}", e);
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(TtsResponse {
                    success: false,
                    message: format!("Processing failed: {}", e),
                    output_file: None,
                }),
            )
        }
    }
}

async fn process_tts_request(payload: TtsRequest) -> Result<TtsResponse> {
    println!("Processing TTS request: {}", payload.text);
    
    // Validate required fields
    if payload.text.is_empty() {
        return Err(anyhow::anyhow!("Text is required"));
    }
    
    if payload.gpt_model_path.is_empty() || payload.sovits_model_path.is_empty() {
        return Err(anyhow::anyhow!("Both GPT and SoVITS model paths are required"));
    }
    
    // Set default values
    let ref_language = payload.reference_language.unwrap_or_else(|| "zh".to_string());
    let target_language = payload.target_language.unwrap_or_else(|| "zh".to_string());
    
    // Convert paths
    let gpt_path = PathBuf::from(&payload.gpt_model_path);
    let sovits_path = PathBuf::from(&payload.sovits_model_path);
    let ref_audio_path = payload.reference_audio.map(PathBuf::from);
    
    // Perform synthesis
    let audio_data = synthesize_speech(
        &gpt_path,
        &sovits_path,
        ref_audio_path.as_deref(),
        payload.reference_text.as_deref(),
        &ref_language,
        &payload.text,
        &target_language,
    )?;
    
    // Save output if path provided
    let output_file = if let Some(output_path) = payload.output_path {
        let output_path = PathBuf::from(output_path);
        save_wav(&audio_data, audio_data.sample_rate, &output_path)?;
        Some(output_path.to_string_lossy().to_string())
    } else {
        // Create a default output path
        let default_path = format!("./output_{}.wav", chrono::Utc::now().timestamp());
        let output_path = PathBuf::from(&default_path);
        save_wav(&audio_data, audio_data.sample_rate, &output_path)?;
        Some(default_path)
    };
    
    Ok(TtsResponse {
        success: true,
        message: "TTS synthesis completed successfully".to_string(),
        output_file,
    })
}

// Add a helper to initialize models if needed
async fn ensure_models_loaded(state: &AppState) -> Result<()> {
    let mut models_loaded = state.models_loaded.lock().await;
    if !*models_loaded {
        // In a real implementation, this would load the models
        println!("Loading models for the first time...");
        *models_loaded = true;
    }
    Ok(())
}

// Add a simple config struct for the API
#[derive(Clone)]
pub struct ApiConfig {
    pub host: String,
    pub port: u16,
    pub cors_enabled: bool,
}

impl Default for ApiConfig {
    fn default() -> Self {
        Self {
            host: "0.0.0.0".to_string(),
            port: 8080,
            cors_enabled: true,
        }
    }
}