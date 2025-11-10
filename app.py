import streamlit as st
import altair as alt
import plotly.express as px
import pandas as pd
import numpy as np
from datetime import datetime
import joblib
# Assuming track_utils.py is in the same directory and has the DB functions and IST timezone
from track_utils import create_page_visited_table, add_page_visited_details, view_all_page_visited_details, add_prediction_details, view_all_prediction_details, create_emotionclf_table, IST

# Load Model
# Use a try-except block for better error handling on model load
try:
    pipe_lr = joblib.load(open("./models/emotion_classifier_pipe_lr.pkl", "rb"))
except FileNotFoundError:
    st.error("Model file not found. Please make sure 'emotion_classifier_pipe_lr.pkl' is in the 'models' folder.")
    st.stop()

# --- Functions ---

def predict_emotions(docx):
    """Predicts the emotion from a given text."""
    results = pipe_lr.predict([docx])
    return results[0]

def get_prediction_proba(docx):
    """Gets the prediction probabilities for a given text."""
    results = pipe_lr.predict_proba([docx])
    return results

# --- App Configuration ---

emotions_emoji_dict = {
    "anger": "😠",
    "disgust": "🤮",
    "fear": "😨", # Simplified
    "happy": "🤗",
    "joy": "😂",
    "neutral": "😐",
    "sad": "😔",
    "sadness": "😔", # Merged
    "shame": "😳",
    "surprise": "😮"
}

# --- Main Application ---

def main():
    # Set page config - This should be the first Streamlit command
    st.set_page_config(
        page_title="Emotion Classifier",
        page_icon="🎭",
        layout="wide"
    )

    st.sidebar.title("Navigation")
    
    # Define the menu options WITH emojis
    menu = ["🏠 Home", "📊 Monitor", "ℹ️ About"]
    
    # Pass 'menu' as the options. Do NOT pass the 'options=' keyword argument.
    choice = st.sidebar.radio("Go to", menu, key="menu_choice")

    # Initialize database tables
    create_page_visited_table()
    create_emotionclf_table()

    # --- Home Page ---
    if choice == "🏠 Home":
        add_page_visited_details("Home", datetime.now(IST))
        st.title("🎭 Emotion Classifier App")
        st.subheader("Detect emotions from your text in real-time.")

        with st.form(key='emotion_clf_form'):
            raw_text = st.text_area("Type your text here", height=150, placeholder="I am feeling amazing today!")
            submit_text = st.form_submit_button(label='Analyze Emotion', use_container_width=True)

        if submit_text and raw_text:
            prediction = predict_emotions(raw_text)
            probability = get_prediction_proba(raw_text)
            confidence = np.max(probability)
            
            # Save prediction to DB
            add_prediction_details(raw_text, prediction, confidence, datetime.now(IST))
            
            emoji_icon = emotions_emoji_dict.get(prediction, "😐") # Use .get for safety

            st.subheader("Analysis Results")
            with st.container(border=True):
                col1, col2 = st.columns([1, 2]) # Give more space to the chart

                with col1:
                    st.markdown("#### Top Emotion")
                    # Use a custom, large display for the result
                    st.markdown(f"""
                        <div style="text-align: left;">
                            <span style="font-size: 3rem; font-weight: bold; margin-right: 10px;">{prediction.title()}</span>
                            <span style="font-size: 3rem;">{emoji_icon}</span>
                        </div>
                    """, unsafe_allow_html=True)
                    
                    st.metric(label="Confidence", value=f"{confidence:.2%}")
                    st.info(f"**Your Text:**\n\n{raw_text}")


                with col2:
                    st.markdown("#### Probability Breakdown")
                    proba_df = pd.DataFrame(probability, columns=pipe_lr.classes_)
                    proba_df_clean = proba_df.T.reset_index()
                    proba_df_clean.columns = ["emotions", "probability"]

                    fig = alt.Chart(proba_df_clean).mark_bar().encode(
                        x=alt.X('emotions', title='Emotion'),
                        y=alt.Y('probability', title='Probability'),
                        color=alt.Color('emotions', legend=None),
                        tooltip=['emotions', 'probability']
                    ).properties(
                        title="Probability Distribution for Each Emotion"
                    )
                    st.altair_chart(fig, use_container_width=True)

        elif submit_text and not raw_text:
            st.warning("Please enter some text to analyze.")

    # --- Monitor Page ---
    elif choice == "📊 Monitor":
        add_page_visited_details("Monitor", datetime.now(IST))
        st.title("📊 Application Monitor")
        st.subheader("Usage metrics and prediction analytics.")

        with st.expander("📈 Page Visit Metrics", expanded=True):
            page_visited_details = pd.DataFrame(view_all_page_visited_details(), columns=['Page Name', 'Time of Visit'])
            
            if not page_visited_details.empty:
                pg_count = page_visited_details['Page Name'].value_counts().rename_axis('Page Name').reset_index(name='Counts')
                
                # Top-level metrics
                col1, col2 = st.columns(2)
                col1.metric("Total Page Visits", page_visited_details.shape[0])
                col2.metric("Most Visited Page", pg_count.iloc[0]['Page Name'])
                
                # Charts
                c1, c2 = st.columns(2)
                with c1:
                    st.markdown("#### Page Visit Counts (Bar)")
                    p = px.bar(pg_count, x='Page Name', y='Counts', color='Page Name', title="Page Visits")
                    st.plotly_chart(p, use_container_width=True)
                with c2:
                    st.markdown("#### Page Visit Distribution (Pie)")
                    p_pie = px.pie(pg_count, values='Counts', names='Page Name', title="Page Visit Distribution")
                    st.plotly_chart(p_pie, use_container_width=True)
                
                st.dataframe(page_visited_details, use_container_width=True)
            else:
                st.info("No page visit data recorded yet.")

        with st.expander("🤖 Emotion Classifier Metrics", expanded=True):
            df_emotions = pd.DataFrame(view_all_prediction_details(), columns=['Rawtext', 'Prediction', 'Probability', 'Time_of_Visit'])
            
            if not df_emotions.empty:
                prediction_count = df_emotions['Prediction'].value_counts().rename_axis('Prediction').reset_index(name='Counts')
                
                # Top-level metrics
                col1, col2 = st.columns(2)
                col1.metric("Total Predictions Made", df_emotions.shape[0])
                col2.metric("Most Common Emotion", prediction_count.iloc[0]['Prediction'].title())

                st.markdown("#### Prediction Counts")
                pc = alt.Chart(prediction_count).mark_bar().encode(
                    x=alt.X('Prediction', title='Emotion'),
                    y=alt.Y('Counts', title='Count'),
                    color='Prediction',
                    tooltip=['Prediction', 'Counts']
                ).properties(
                    title="Count of Each Predicted Emotion"
                )
                st.altair_chart(pc, use_container_width=True)
                
                st.dataframe(df_emotions, use_container_width=True)
            else:
                st.info("No prediction data recorded yet.")

    # --- About Page ---
    else:
        add_page_visited_details("About", datetime.now(IST))
        st.title("ℹ️ About This App")
        
        st.info("**Mission:** To provide a user-friendly tool for understanding the emotional content hidden within text using machine learning.")
        
        with st.container(border=True):
            st.subheader("How It Works")
            st.write("""
            When you input text, our app uses a pre-trained **Natural Language Processing (NLP)** model to analyze it.
            
            1.  **Input:** You provide a piece of text.
            2.  **Processing:** The text is vectorized (turned into numbers) so the model can understand it.
            3.  **Prediction:** A **Logistic Regression** classifier, trained on a large dataset of emotional texts, predicts the most likely emotion.
            4.  **Output:** The app displays the top emotion, its confidence score, and a full breakdown of probabilities for all emotions.
            """)

        st.subheader("Key Features")
        col1, col2, col3 = st.columns(3)
        with col1:
            with st.container(border=True):
                st.markdown("#### ⏱️ Real-time Detection")
                st.write("Instantly analyze emotions as you type. No waiting, no delays.")
        with col2:
            with st.container(border=True):
                st.markdown("#### 📈 Confidence Score")
                st.write("See how certain the model is about its prediction, giving you a clear idea of reliability.")
        with col3:
            with st.container(border=True):
                st.markdown("#### 📊 Usage Analytics")
                st.write("The 'Monitor' page provides insights into app usage and common emotions detected.")

        st.subheader("🚀 Potential Applications")
        st.markdown("""
        * **Social Media:** Analyze sentiment and emotional tone of posts and comments.
        * **Customer Feedback:** Quickly gauge customer happiness or frustration from reviews and support tickets.
        * **Market Research:** Understand consumer attitudes towards products or brands.
        * **Content Creation:** Tailor content to evoke specific emotional responses.
        """)

if __name__ == '__main__':
    main()