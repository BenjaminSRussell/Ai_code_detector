//! Template explanations (port of `model/explainer.py`; the Qwen/MLX backend falls back to templates).

fn top_features(features: &[(String, f64)], n: usize) -> Vec<(String, f64)> {
    let mut v = features.to_vec();
    v.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    v.truncate(n);
    v
}

fn explain_feature(name: &str, value: f64) -> Option<String> {
    Some(match name {
        "boilerplate_comments" => "It contains boilerplate documentation with generic phrases like 'This function' and 'Args:', which are common in AI-generated code.".to_string(),
        "generic_naming" => format!("It uses generic variable names like 'result', 'data', and 'temp' ({:.0}% of identifiers), which AI assistants frequently employ.", value * 100.0),
        "code_duplication" => "It shows high code duplication with similar patterns repeated across functions, a telltale sign of AI scaffolding.".to_string(),
        "over_explained_functions" => format!("It has simple functions with overly verbose documentation ({:.0}% of functions), typical of AI over-explanation.", value * 100.0),
        "generic_exceptions" => "It uses generic exception handling (catch-all 'except Exception' blocks) instead of specific exception types, which AI tends to generate.".to_string(),
        "unused_functions" => format!("It contains unused or dead code ({:.0}% of functions are never called), suggesting AI-generated scaffolding that wasn't fully integrated.", value * 100.0),
        "print_error_patterns" => "It uses print-based error handling (e.g., 'print(f\"An error occurred: {e}\")') rather than proper logging, a common AI pattern.".to_string(),
        _ => return None,
    })
}

pub fn explain(ai_probability: f64, features: &[(String, f64)], top_n: usize) -> String {
    let top = top_features(features, top_n);
    if top.is_empty() {
        return format!(
            "This code has an AI probability of {:.1}% based on overall patterns.",
            ai_probability * 100.0
        );
    }
    let ex: Vec<String> = top
        .iter()
        .filter_map(|(n, v)| explain_feature(n, *v))
        .collect();
    if ex.is_empty() {
        return format!(
            "This code shows AI-like patterns with {:.1}% probability.",
            ai_probability * 100.0
        );
    }
    let intro = format!(
        "This code has a {:.1}% AI probability. ",
        ai_probability * 100.0
    );
    match ex.len() {
        1 => intro + &ex[0],
        2 => format!("{intro}{} Additionally, {}", ex[0], ex[1].to_lowercase()),
        _ => {
            let others = ex[1..ex.len() - 1].join(", ");
            format!(
                "{intro}{} The code also shows {}, and {}",
                ex[0],
                others.to_lowercase(),
                ex[ex.len() - 1].to_lowercase()
            )
        }
    }
}
