"""
OpenAI-powered natural language diagnostic explanation generator.
Falls back to rule-based explanations if OpenAI key is not configured.
"""

import os
import json


def get_openai_client():
    """Get OpenAI client if API key is available."""
    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not api_key or api_key == "your_key_here":
        return None
    try:
        from openai import OpenAI
        return OpenAI(api_key=api_key)
    except Exception:
        return None


def generate_xray_explanation(
    top_predictions,
    confidence,
    gradcam_regions=None,
    patient_context=None,
    use_openai=True,
):
    """
    Generate natural language explanation for X-ray diagnosis.

    Args:
        top_predictions: list of (class_name, probability) tuples
        confidence: float confidence for top prediction
        gradcam_regions: optional description of Grad-CAM findings
        patient_context: optional dict with patient demographics
        use_openai: whether to try OpenAI first

    Returns:
        str: Natural language explanation
    """
    top_class, top_prob = top_predictions[0]
    second = top_predictions[1] if len(top_predictions) > 1 else None

    if use_openai:
        client = get_openai_client()
        if client:
            return _openai_xray_explanation(
                client, top_class, top_prob, top_predictions,
                gradcam_regions, patient_context
            )

    # Rule-based fallback
    return _rule_based_xray_explanation(top_class, top_prob, top_predictions)


def _openai_xray_explanation(client, top_class, top_prob, predictions,
                               gradcam_regions, patient_context):
    """Generate explanation via OpenAI GPT-4."""
    pred_str = "\n".join([f"  - {cls}: {prob:.1%}" for cls, prob in predictions])
    context_str = json.dumps(patient_context, indent=2) if patient_context else "Not provided"
    gradcam_str = gradcam_regions or "Attention focused on central and lower lung regions."

    prompt = f"""You are an expert radiologist assistant providing clinical decision support.

CHEST X-RAY ANALYSIS RESULTS:
Primary Diagnosis: {top_class} (Confidence: {top_prob:.1%})

All Predictions:
{pred_str}

Grad-CAM Attention: {gradcam_str}

Patient Context: {context_str}

Please provide a clear, concise clinical explanation (3-4 sentences) that:
1. Describes what the AI found and where it focused in the image
2. Interprets the clinical significance of the prediction
3. Notes the confidence level and any differential diagnoses to consider
4. Recommends appropriate follow-up or next steps

Use clear medical terminology suitable for a clinician audience. Be specific and actionable.
Do NOT give definitive diagnoses — frame this as AI-assisted decision support."""

    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {
                    "role": "system",
                    "content": "You are an expert AI radiologist assistant providing evidence-based clinical decision support. Always emphasize that AI outputs require clinical validation."
                },
                {"role": "user", "content": prompt}
            ],
            max_tokens=350,
            temperature=0.3,
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        print(f"[OpenAI] Error: {e}")
        return _rule_based_xray_explanation(top_class, top_prob, predictions)


def _rule_based_xray_explanation(top_class, top_prob, predictions):
    """Fallback rule-based explanation."""
    confidence_word = "high" if top_prob > 0.75 else "moderate" if top_prob > 0.5 else "low"

    findings = {
        "Normal": (
            f"The AI analysis indicates a {confidence_word}-confidence finding of a normal chest X-ray "
            f"({top_prob:.1%}). No significant pathological patterns were detected in the lung fields, "
            "cardiac silhouette, or mediastinum. The Grad-CAM attention map shows diffuse, low-intensity "
            "activation consistent with absence of focal abnormality. Routine follow-up is advised "
            "per clinical protocol."
        ),
        "Pneumonia": (
            f"AI analysis suggests possible Pneumonia with {confidence_word} confidence ({top_prob:.1%}). "
            "The model's attention is concentrated in areas typically associated with consolidation or "
            "ground-glass opacity. Clinical correlation with fever, WBC count, and sputum culture "
            "is strongly recommended. Consider antibiotic therapy and follow-up imaging in 4-6 weeks."
        ),
        "Pleural Effusion": (
            f"The model predicts Pleural Effusion with {confidence_word} confidence ({top_prob:.1%}). "
            "Attention is focused on lower lung zones where fluid accumulation typically appears as "
            "blunting of costophrenic angles. Lateral decubitus views or ultrasound may confirm the finding. "
            "Consider thoracentesis if clinically significant."
        ),
        "Cardiomegaly": (
            f"AI analysis indicates possible Cardiomegaly with {confidence_word} confidence ({top_prob:.1%}). "
            "The model attended to the cardiac silhouette, which may exceed the expected cardiothoracic ratio. "
            "Echocardiography is recommended for definitive assessment of chamber dimensions and function. "
            "Evaluate for underlying causes including heart failure, valvular disease, or cardiomyopathy."
        ),
        "Atelectasis": (
            f"Possible Atelectasis detected with {confidence_word} confidence ({top_prob:.1%}). "
            "The Grad-CAM highlights linear or plate-like opacities, consistent with segmental collapse. "
            "Incentive spirometry and positional changes are initial management steps. "
            "Clinical correlation with respiratory symptoms and oxygen saturation is advised."
        ),
        "Pneumothorax": (
            f"AI flags possible Pneumothorax with {confidence_word} confidence ({top_prob:.1%}). "
            "Attention is directed to the pleural space, potentially indicating air collection. "
            "This is a time-sensitive finding — immediate clinical assessment is required. "
            "Expiratory films may improve sensitivity. Tension pneumothorax must be excluded urgently."
        ),
    }

    base_explanation = findings.get(
        top_class,
        f"AI analysis predicts {top_class} with {confidence_word} confidence ({top_prob:.1%}). "
        f"Clinical correlation and specialist review are recommended."
    )

    # Add differential note
    if len(predictions) > 1:
        diff_class, diff_prob = predictions[1]
        if diff_prob > 0.15:
            base_explanation += (
                f"\n\n⚠️ Differential Consideration: {diff_class} ({diff_prob:.1%} probability) "
                f"cannot be excluded and should be considered in the clinical context."
            )

    base_explanation += (
        "\n\n📋 Note: This AI analysis is intended as clinical decision support only. "
        "All findings require validation by a qualified radiologist before clinical action."
    )

    return base_explanation


def generate_clinical_explanation(
    predicted_label,
    probabilities,
    shap_top_features,
    patient_data,
    use_openai=True,
):
    """
    Generate NL explanation for clinical tabular prediction.

    Args:
        predicted_label: "Low Risk" / "Moderate Risk" / "High Risk"
        probabilities: dict of {label: probability}
        shap_top_features: list of (feature_name, shap_value, feature_value) tuples
        patient_data: dict of raw patient feature values
        use_openai: bool

    Returns:
        str: Natural language explanation
    """
    if use_openai:
        client = get_openai_client()
        if client:
            return _openai_clinical_explanation(
                client, predicted_label, probabilities, shap_top_features, patient_data
            )

    return _rule_based_clinical_explanation(predicted_label, probabilities, shap_top_features)


def _openai_clinical_explanation(client, predicted_label, probabilities,
                                  shap_top_features, patient_data):
    """Generate clinical explanation via OpenAI."""
    top_features_str = "\n".join([
        f"  - {name}: {value:.1f} (SHAP impact: {sv:+.3f})"
        for name, sv, value in shap_top_features[:5]
    ])
    probs_str = "\n".join([f"  - {k}: {v:.1%}" for k, v in probabilities.items()])

    prompt = f"""You are a cardiology AI assistant providing clinical risk stratification support.

PATIENT RISK ASSESSMENT:
Overall Risk: {predicted_label}

Risk Probabilities:
{probs_str}

Top Contributing Factors (SHAP Analysis):
{top_features_str}

Provide a concise clinical summary (3-4 sentences) that:
1. States the overall cardiac/pulmonary risk classification and its significance
2. Identifies the 2-3 most influential risk factors from the SHAP analysis
3. Translates SHAP values into clinical meaning (positive = increases risk, negative = protective)
4. Provides specific, actionable recommendations based on the risk level

Use clear medical language appropriate for a clinician. Frame as AI-assisted risk stratification."""

    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {
                    "role": "system",
                    "content": "You are an expert cardiology AI assistant. Provide evidence-based clinical risk assessment explanations."
                },
                {"role": "user", "content": prompt}
            ],
            max_tokens=300,
            temperature=0.3,
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        print(f"[OpenAI] Clinical explanation error: {e}")
        return _rule_based_clinical_explanation(predicted_label, probabilities, shap_top_features)


def _rule_based_clinical_explanation(predicted_label, probabilities, shap_top_features):
    """Fallback rule-based clinical explanation."""
    risk_guidance = {
        "Low Risk": (
            "The AI cardiac risk model classifies this patient as Low Risk. "
            "No urgent intervention is indicated based on the current parameter profile. "
            "Routine preventive care including lifestyle modifications (diet, exercise, smoking cessation) "
            "is recommended. Annual cardiovascular screening should continue per clinical guidelines."
        ),
        "Moderate Risk": (
            "The AI model identifies this patient as Moderate Cardiovascular Risk. "
            "Closer monitoring and risk factor management are warranted. "
            "Consider initiating or optimizing pharmacotherapy (statins, antihypertensives) as appropriate. "
            "A stress test or cardiology referral may be beneficial within 1-3 months."
        ),
        "High Risk": (
            "⚠️ HIGH CARDIOVASCULAR RISK identified by the AI model. "
            "Immediate clinical evaluation is strongly recommended. "
            "Key risk factors require aggressive management — consider urgent cardiology referral. "
            "Rule out acute coronary syndrome if symptomatic. Initiate evidence-based high-risk protocols."
        ),
    }

    base = risk_guidance.get(predicted_label, f"Risk classification: {predicted_label}.")

    # Add top SHAP drivers
    if shap_top_features:
        drivers = []
        for name, sv, val in shap_top_features[:3]:
            direction = "increasing" if sv > 0 else "reducing"
            drivers.append(f"{name} ({val:.1f}) is {direction} risk")
        base += f"\n\nKey drivers: {'; '.join(drivers)}."

    base += (
        "\n\n📋 Note: This AI risk stratification is for clinical decision support only. "
        "Individual patient assessment by a qualified clinician is required before any intervention."
    )

    return base
