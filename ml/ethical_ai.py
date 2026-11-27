"""
=============================================================================
NUVI - Ethical Considerations, Responsible AI & Future Trends
=============================================================================
Academic Context (University ML Syllabus):
Provides clear, university-level educational explanations of AI Ethics,
Responsible/Explainable AI, Human Supervision, Generative AI, Autonomous AI
Agents, and Future Trends in Machine Learning, linked to NUVI-AI practices.
=============================================================================
"""

from typing import Dict, List


ETHICAL_AND_TREND_TOPICS: List[Dict[str, str]] = [
    {
        "topic": "AI Bias",
        "explanation": (
            "Systematic, unfair errors in model predictions caused by unrepresentative, "
            "imbalanced, or historically prejudiced training datasets. In NUVI, balanced "
            "intent sampling across commands.csv prevents one command class from dominating."
        ),
    },
    {
        "topic": "Data Privacy",
        "explanation": (
            "Protecting sensitive user data from unauthorized collection or exposure. "
            "NUVI runs TF-IDF + Logistic Regression, Clustering, PCA, and Q-Learning locally "
            "offline so desktop commands and personal CSVs do not leave the device unnecessarily."
        ),
    },
    {
        "topic": "Transparency",
        "explanation": (
            "Making clear how an AI system collects data, selects actions, and records decisions. "
            "NUVI logs predicted intents, confidence scores, and timestamps to data/command_history.csv "
            "and uses non-destructive CSV cleaning (creating cleaned_*.csv copies)."
        ),
    },
    {
        "topic": "Responsible AI",
        "explanation": (
            "Designing and deploying AI systems safely, fairly, reliably, and accountably. "
            "Responsible AI combines bias testing, privacy safeguards, safety thresholds, "
            "and clear documentation of model limitations."
        ),
    },
    {
        "topic": "Explainable AI (XAI)",
        "explanation": (
            "Techniques that help humans understand why an AI made a specific decision rather "
            "than acting as an opaque black box. Examples in NUVI include interpretable TF-IDF "
            "feature weights, Logistic Regression probabilities, Silhouette Scores, and "
            "Support/Confidence/Lift explanations in app recommendations."
        ),
    },
    {
        "topic": "Human Supervision (Human-in-the-Loop)",
        "explanation": (
            "Keeping humans in control of high-stakes or uncertain actions. NUVI's confidence "
            "thresholding asks the user for clarification when confidence is Medium (40%-69%) "
            "instead of blindly launching apps or modifying files."
        ),
    },
    {
        "topic": "Generative AI",
        "explanation": (
            "Models (such as Large Language Models and diffusion models) capable of creating "
            "new text, code, images, or audio from learned distributions. NUVI integrates "
            "OpenRouter LLM support optionally for open-ended Q&A, document summarization, and writing."
        ),
    },
    {
        "topic": "Autonomous AI Agents",
        "explanation": (
            "Goal-directed systems that perceive environments via sensors, reason or plan "
            "across multiple steps, and invoke tools/actuators autonomously (PEAS framework), "
            "requiring strong guardrails and human oversight."
        ),
    },
    {
        "topic": "Future Trends in Machine Learning",
        "explanation": (
            "Key emerging directions include Multimodal AI (unifying text, voice, vision), "
            "Edge/On-Device TinyML for low-latency privacy-preserving assistants, "
            "Neuro-Symbolic & Agentic AI, Federated Learning (training without centralizing data), "
            "and verifiable safety/alignment for autonomous agents."
        ),
    },
]


def get_ethical_ai_report(topic_filter: str = "") -> str:
    """Returns formatted educational notes on Ethical AI and Future ML Trends."""
    q = (topic_filter or "").strip().lower()
    selected = [
        item for item in ETHICAL_AND_TREND_TOPICS
        if not q or q in item["topic"].lower() or q in item["explanation"].lower()
    ]
    if not selected:
        selected = ETHICAL_AND_TREND_TOPICS

    lines = [
        "==========================================================================",
        "   NUVI-AI: ETHICAL CONSIDERATIONS & FUTURE TRENDS IN MACHINE LEARNING",
        "==========================================================================",
        "",
    ]
    for idx, item in enumerate(selected, start=1):
        lines.append(f"{idx}. {item['topic']}")
        lines.append(f"   {item['explanation']}")
        lines.append("")
    return "\n".join(lines).rstrip()


if __name__ == "__main__":
    print(get_ethical_ai_report())
