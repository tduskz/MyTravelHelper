import os
if os.path.exists("D:/"):
    os.environ["HF_HOME"] = "D:/hf_cache"
from typing import Dict, List, Any
from transformers import pipeline


class TravelNLPAnalyzer:
    """Bộ xử lý NLP cục bộ cho ứng dụng trợ lý du lịch MyTravelHelper."""

    ZERO_SHOT_MODEL = "MoritzLaurer/deberta-v3-xsmall-zeroshot-v1.1-all-33"
    NER_MODEL = "elastic/distilbert-base-cased-finetuned-conll03-english"

    DEFAULT_ASPECTS = ["price", "service", "rooms", "food"]

    TOPIC_LABELS = [
        "Accommodation & Rooms",
        "Food & Dining",
        "Price & Value",
        "Customer Service",
        "Location & Transportation",
        "Cleanliness & Facilities",
    ]

    INTENT_LABELS = [
        "book hotel or accommodation",
        "find restaurant or local food",
        "transportation and flight inquiry",
        "tourist attraction recommendation",
        "customer support or complaint",
    ]

    ENTITY_MAP = {
        "LOC": "Địa điểm (Location)",
        "ORG": "Tổ chức / Địa danh (Organization)",
        "PER": "Tên người (Person)",
        "MISC": "Khác (Miscellaneous)",
    }

    def __init__(self):
        # Chạy trên CPU (device=-1)
        self.zero_shot = pipeline(
            "zero-shot-classification",
            model=self.ZERO_SHOT_MODEL,
            device=-1,
        )
        self.ner = pipeline(
            "ner",
            model=self.NER_MODEL,
            aggregation_strategy="simple",
            device=-1,
        )

    def analyze_sentiment_and_absa(
        self, text: str, aspects: List[str] = None
    ) -> Dict[str, Any]:
        """Phân tích cảm xúc tổng quát và cảm xúc theo từng khía cạnh (ABSA)."""
        if aspects is None:
            aspects = self.DEFAULT_ASPECTS

        # 1. Cảm xúc tổng quát
        overall_res = self.zero_shot(
            text,
            candidate_labels=["positive", "negative", "neutral"],
            hypothesis_template="The overall sentiment of this travel review is {}.",
        )
        overall_sentiment = {
            "label": overall_res["labels"][0].capitalize(),
            "score": round(float(overall_res["scores"][0]), 4),
            "all_scores": {
                lbl.capitalize(): round(float(scr), 4)
                for lbl, scr in zip(overall_res["labels"], overall_res["scores"])
            },
        }

        # 2. Cảm xúc theo từng khía cạnh (Aspect-Based Sentiment Analysis)
        aspect_results = []
        for aspect in aspects:
            res = self.zero_shot(
                text,
                candidate_labels=["positive", "negative", "not mentioned"],
                hypothesis_template=f"Regarding {aspect}, the customer's opinion is {{}}.",
            )
            top_label = res["labels"][0]
            top_score = round(float(res["scores"][0]), 4)
            aspect_results.append(
                {
                    "Khía cạnh (Aspect)": aspect.capitalize(),
                    "Cảm xúc (Sentiment)": top_label.capitalize(),
                    "Độ tin cậy (Score)": top_score,
                }
            )

        return {
            "overall": overall_sentiment,
            "aspects": aspect_results,
        }

    def detect_topics(self, text: str, threshold: float = 0.45) -> List[Dict[str, Any]]:
        """Phát hiện đa chủ đề (Multi-label Topic Detection) trong review du lịch."""
        res = self.zero_shot(
            text,
            candidate_labels=self.TOPIC_LABELS,
            multi_label=True,
            hypothesis_template="This travel review is about {}.",
        )
        topics = []
        for label, score in zip(res["labels"], res["scores"]):
            score_val = round(float(score), 4)
            topics.append(
                {
                    "Chủ đề (Topic)": label,
                    "Độ liên quan (Score)": score_val,
                    "Được nhắc tới": score_val >= threshold,
                }
            )
        return topics

    def analyze_user_request(self, text: str) -> Dict[str, Any]:
        """Phân loại ý định (Intent) và trích xuất thực thể (NER) từ yêu cầu người dùng."""
        # 1. Phân loại ý định (Intent Classification)
        intent_res = self.zero_shot(
            text,
            candidate_labels=self.INTENT_LABELS,
            hypothesis_template="The user's travel request intent is to {}.",
        )
        intents = [
            {
                "Ý định (Intent)": lbl,
                "Độ tin cậy (Score)": round(float(scr), 4),
            }
            for lbl, scr in zip(intent_res["labels"], intent_res["scores"])
        ]

        # 2. Trích xuất thực thể (Named Entity Recognition)
        raw_entities = self.ner(text)
        entities = []
        for ent in raw_entities:
            group = ent["entity_group"]
            entities.append(
                {
                    "Thực thể (Entity)": ent["word"].strip(),
                    "Loại (Type)": self.ENTITY_MAP.get(group, group),
                    "Mã nhãn": group,
                    "Độ tin cậy (Score)": round(float(ent["score"]), 4),
                }
            )

        return {
            "top_intent": intents[0],
            "all_intents": intents,
            "entities": entities,
        }