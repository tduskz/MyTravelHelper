import streamlit as st
import pandas as pd
from nlp_engine import TravelNLPAnalyzer

st.set_page_config(
    page_title="MyTravelHelper - AI Travel Assistant",
    page_icon="✈️",
    layout="wide",
)


@st.cache_resource(show_spinner="Đang tải các mô hình Hugging Face (chỉ mất vài giây ở lần đầu)...")
def load_analyzer() -> TravelNLPAnalyzer:
    return TravelNLPAnalyzer()


def render_sentiment_badge(label: str) -> str:
    colors = {
        "Positive": "🟢 Positive (Tích cực)",
        "Negative": "🔴 Negative (Tiêu cực)",
        "Neutral": "🟡 Neutral (Trung tính)",
        "Not mentioned": "⚪ Not mentioned (Không đề cập)",
    }
    return colors.get(label, label)


# --- SIDEBAR ---
with st.sidebar:
    st.title("✈️ MyTravelHelper")
    st.caption("Trợ lý phân tích văn bản du lịch sử dụng mô hình Hugging Face cục bộ.")
    st.divider()

    st.subheader("Thông tin mô hình")
    st.markdown(
        """
        - **ABSA / Intent / Topic:** `DeBERTa-v3-small-mnli` (~284 MB)
        - **Entity Extraction (NER):** `DistilBERT-NER` (~260 MB)
        - **Thiết bị chạy:** CPU Local
        """
    )
    st.divider()
    st.info("Mẹo: Bạn có thể chọn nhanh câu mẫu ở từng tab để kiểm thử các tính năng.")

# --- MAIN HEADER ---
st.title("🌍 MyTravelHelper — Trợ Lý Phân Tích Du Lịch Thông Minh")
st.write(
    "Ứng dụng phân tích đánh giá khách sạn/tour (cảm xúc, khía cạnh, chủ đề) và trích xuất ý định, địa danh từ yêu cầu của du khách."
)

analyzer = load_analyzer()

tab1, tab2 = st.tabs(
    [
        "📝 Phân tích Đánh giá Du lịch (Sentiment, ABSA & Topic)",
        "🧭 Phân tích Yêu cầu Khách hàng (Intent & NER)",
    ]
)

# ================= TAB 1: TRAVEL REVIEW ANALYZER =================
with tab1:
    sample_reviews = {
        "Tự nhập văn bản...": "",
        "Mẫu 1 (Khen phòng & nhân viên, chê giá đồ ăn)": (
            "The hotel room was spotless and had a stunning ocean view. "
            "The staff were super friendly and helpful during check-in. "
            "However, the breakfast buffet was overpriced and the food options were quite limited."
        ),
        "Mẫu 2 (Chê dịch vụ & phòng ồn, khen vị trí)": (
            "Great location right next to the central train station, very convenient for sightseeing. "
            "Unfortunately, the room was tiny, noisy at night, and the front desk service was slow."
        ),
        "Mẫu 3 (Trải nghiệm tích cực toàn diện)": (
            "Amazing boutique resort in Hoi An! Very reasonable price, delicious local food, "
            "and the staff arranged a private airport transfer seamlessly."
        ),
    }

    selected_review = st.selectbox("Chọn đánh giá mẫu để thử nghiệm:", list(sample_reviews.keys()))
    review_text = st.text_area(
        "Nhập nội dung đánh giá du lịch (Tiếng Anh):",
        value=sample_reviews[selected_review],
        height=130,
        placeholder="Ví dụ: The room was clean and affordable, though the restaurant service was slow...",
    )

    custom_aspects_input = st.text_input(
        "Các khía cạnh cần phân tích (cách nhau bởi dấu phẩy):",
        value="price, service, rooms, food",
    )

    if st.button("🔍 Phân tích Đánh giá", type="primary", use_container_width=True):
        if not review_text.strip():
            st.warning("Vui lòng nhập nội dung đánh giá trước khi phân tích.")
        else:
            aspects = [a.strip() for a in custom_aspects_input.split(",") if a.strip()]
            with st.spinner("Đang phân tích cảm xúc, khía cạnh và chủ đề..."):
                sentiment_data = analyzer.analyze_sentiment_and_absa(review_text, aspects)
                topic_data = analyzer.detect_topics(review_text)

            st.divider()
            col1, col2 = st.columns([1, 1])

            with col1:
                st.subheader("1. Cảm xúc tổng quát & Khía cạnh (ABSA)")
                overall = sentiment_data["overall"]
                st.metric(
                    label="Cảm xúc tổng thể (Overall Sentiment)",
                    value=render_sentiment_badge(overall["label"]),
                    delta=f"Độ tin cậy: {overall['score']*100:.1f}%",
                )

                df_aspects = pd.DataFrame(sentiment_data["aspects"])
                df_aspects["Cảm xúc (Sentiment)"] = df_aspects["Cảm xúc (Sentiment)"].apply(
                    render_sentiment_badge
                )
                df_aspects["Độ tin cậy (Score)"] = df_aspects["Độ tin cậy (Score)"].apply(
                    lambda x: f"{x*100:.1f}%"
                )
                st.dataframe(df_aspects, use_container_width=True, hide_index=True)

            with col2:
                st.subheader("2. Chủ đề được đề cập (Topic Detection)")
                df_topics = pd.DataFrame(topic_data)
                mentioned = df_topics[df_topics["Được nhắc tới"] == True]

                if not mentioned.empty:
                    st.success(
                        "Chủ đề chính phát hiện: **"
                        + ", ".join(mentioned["Chủ đề (Topic)"].tolist())
                        + "**"
                    )
                else:
                    st.info("Không có chủ đề nào vượt ngưỡng 45%.")

                for _, row in df_topics.iterrows():
                    score = row["Độ liên quan (Score)"]
                    st.write(f"**{row['Chủ đề (Topic)']}** — {score*100:.1f}%")
                    st.progress(min(max(score, 0.0), 1.0))

# ================= TAB 2: USER REQUEST ANALYZER =================
with tab2:
    sample_requests = {
        "Tự nhập yêu cầu...": "",
        "Mẫu 1 (Đặt khách sạn tại Đà Nẵng)": (
            "Hi, I am David and I want to book a beachfront hotel in Da Nang for 3 nights next weekend."
        ),
        "Mẫu 2 (Tìm nhà hàng tại Paris)": (
            "Can you recommend an authentic French restaurant near the Eiffel Tower in Paris for tonight?"
        ),
        "Mẫu 3 (Hỏi phương tiện di chuyển)": (
            "How can I get a train ticket from Tokyo to Kyoto with Japan Rail Pass?"
        ),
        "Mẫu 4 (Khiếu nại dịch vụ)": (
            "My flight with Vietnam Airlines from Hanoi was delayed for 4 hours and nobody assisted me."
        ),
    }

    selected_req = st.selectbox("Chọn yêu cầu mẫu để thử nghiệm:", list(sample_requests.keys()))
    request_text = st.text_area(
        "Nhập yêu cầu của khách du lịch (Tiếng Anh):",
        value=sample_requests[selected_req],
        height=110,
        placeholder="Ví dụ: I want to book a hotel room in Nha Trang for my family...",
    )

    if st.button("🚀 Phân tích Yêu cầu", type="primary", use_container_width=True):
        if not request_text.strip():
            st.warning("Vui lòng nhập nội dung yêu cầu trước khi phân tích.")
        else:
            with st.spinner("Đang nhận diện ý định và trích xuất thực thể..."):
                req_data = analyzer.analyze_user_request(request_text)

            st.divider()
            col_left, col_right = st.columns([1, 1])

            with col_left:
                st.subheader("1. Phân loại Ý định (Intent Classification)")
                top_intent = req_data["top_intent"]
                st.metric(
                    label="Ý định chính (Primary Intent)",
                    value=top_intent["Ý định (Intent)"].upper(),
                    delta=f"Độ tin cậy: {top_intent['Độ tin cậy (Score)']*100:.1f}%",
                )

                df_intents = pd.DataFrame(req_data["all_intents"])
                df_intents["Độ tin cậy (Score)"] = df_intents["Độ tin cậy (Score)"].apply(
                    lambda x: f"{x*100:.1f}%"
                )
                st.dataframe(df_intents, use_container_width=True, hide_index=True)

            with col_right:
                st.subheader("2. Trích xuất Thực thể (Entity Extraction - NER)")
                entities = req_data["entities"]
                if entities:
                    df_entities = pd.DataFrame(entities)
                    df_entities["Độ tin cậy (Score)"] = df_entities["Độ tin cậy (Score)"].apply(
                        lambda x: f"{x*100:.1f}%"
                    )
                    st.dataframe(df_entities, use_container_width=True, hide_index=True)
                else:
                    st.info("Không phát hiện thực thể (tên riêng, địa danh, tổ chức) trong câu này.")