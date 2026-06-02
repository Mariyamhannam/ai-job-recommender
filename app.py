import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from groq import Groq
from dotenv import load_dotenv
import os
import PyPDF2

# Load API key
load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

# Load datasets
@st.cache_data
def load_data():
    jobs = pd.read_csv("datasets/postings.csv", nrows=10000)
    courses = pd.read_csv("datasets/coursera.csv")
    return jobs, courses


def extract_skills_from_resume(pdf_text):
    prompt = f"""
    Extract all technical and professional skills from this resume text.
    Return ONLY a comma separated list of skills.
    No explanation, no extra text, just skills.
    
    Resume text: {pdf_text}
    """
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}]
    )
    return response.choices[0].message.content


def recommend_jobs(user_skills, jobs_df):
    jobs_df = jobs_df.dropna(subset=["description"])
    vectorizer = TfidfVectorizer(stop_words="english")
    job_vectors = vectorizer.fit_transform(jobs_df["description"])
    user_vector = vectorizer.transform([user_skills])
    similarities = cosine_similarity(user_vector, job_vectors).flatten()
    top_indices = similarities.argsort()[-5:][::-1]
    return jobs_df.iloc[top_indices]


def recommend_courses(user_skills, courses_df):
    courses_df = courses_df.dropna(subset=["Course Name"])
    vectorizer = TfidfVectorizer(stop_words="english")
    course_vectors = vectorizer.fit_transform(courses_df["Course Name"])
    user_vector = vectorizer.transform([user_skills])
    similarities = cosine_similarity(user_vector, course_vectors).flatten()
    top_indices = similarities.argsort()[-5:][::-1]
    return courses_df.iloc[top_indices]


def get_ai_insights(user_skills, job_titles):
    prompt = f"""
    User skills: {user_skills}
    Recommended jobs: {job_titles}
    
    Give a brief career advice in 3-4 lines and mention 
    what skills they should improve to get these jobs.
    Keep it simple and encouraging.
    """
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}]
    )
    return response.choices[0].message.content


def get_skill_gap(user_skills, job_titles):
    prompt = f"""
    User current skills: {user_skills}
    Jobs they want: {job_titles}
    
    Analyze the skill gap and respond in this exact format:
    
    MISSING SKILLS:
    - skill 1
    - skill 2
    - skill 3
    
    SKILLS TO IMPROVE:
    - skill 1
    - skill 2
    
    LEARNING PRIORITY:
    - First learn: skill name (reason in 5 words)
    - Then learn: skill name (reason in 5 words)
    - Finally learn: skill name (reason in 5 words)
    
    Keep it short and practical.
    """
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}]
    )
    return response.choices[0].message.content


def get_career_roadmap(user_skills, job_titles):
    prompt = f"""
    User current skills: {user_skills}
    Target jobs: {job_titles}
    
    Create a 3 month career roadmap in this exact format:
    
    MONTH 1:
    - Task 1
    - Task 2
    - Task 3
    
    MONTH 2:
    - Task 1
    - Task 2
    - Task 3
    
    MONTH 3:
    - Task 1
    - Task 2
    - Task 3
    
    EXPECTED OUTCOME:
    - One line about what they can achieve in 3 months
    
    Keep it practical and beginner friendly.
    """
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}]
    )
    return response.choices[0].message.content


# ─── Streamlit UI ──────────────────────────

st.set_page_config(page_title="AI Job Recommender", page_icon="💼", layout="wide")
st.title("💼 AI Job Recommendation System")
st.markdown("Enter your skills and get personalized job and course recommendations!")


if "user_skills" not in st.session_state:
    st.session_state.user_skills = ""
if "last_uploaded" not in st.session_state:
    st.session_state.last_uploaded = None
if "skills_extracted" not in st.session_state:
    st.session_state.skills_extracted = False

st.subheader("What are you looking for?")
option = st.radio("", ["💼 Job Recommendations", "📚 Course Recommendations"])

# ─── Job Recommendations ────────────────────────────────────────────────────
if option == "💼 Job Recommendations":
    st.subheader("How would you like to proceed?")
    input_method = st.radio("", ["✍️ Enter Skills Manually", "📄 Upload Resume"])

    if input_method == "📄 Upload Resume":
        uploaded_file = st.file_uploader("Upload your CV/Resume", type=["pdf"])

        if uploaded_file is not None:
            
            if st.session_state.last_uploaded != uploaded_file.name:
                pdf_reader = PyPDF2.PdfReader(uploaded_file)
                pdf_text = ""
                for page in pdf_reader.pages:
                    pdf_text += page.extract_text()

                with st.spinner("⏳ Resume se skills extract ho rahi hain..."):
                    extracted = extract_skills_from_resume(pdf_text)

                st.session_state.user_skills = extracted
                st.session_state.last_uploaded = uploaded_file.name
                st.session_state.skills_extracted = True
                

            
            if st.session_state.skills_extracted:
                st.success("✅ Resume successfully process ho gaya!")
                st.session_state.user_skills = st.text_area(
                    "Extracted Skills (zaroorat ho to edit karo):",
                    value=st.session_state.user_skills,
                    height=120,
                    key="resume_skills_area"
                )

    else:
    
        if st.session_state.skills_extracted:
            st.session_state.skills_extracted = False
            st.session_state.last_uploaded = None
            st.session_state.user_skills = ""

        st.session_state.user_skills = st.text_input(
            "Enter your skills (comma separated):",
            placeholder="e.g. Python, Machine Learning, SQL",
            value=st.session_state.user_skills,
            key="manual_skills_input"
        )

# ─── Course Recommendations ────────────────────────
elif option == "📚 Course Recommendations":
    st.session_state.user_skills = st.text_input(
        "Enter your skills (comma separated):",
        placeholder="e.g. Python, Machine Learning, SQL",
        value=st.session_state.user_skills,
        key="course_skills_input"
    )

# ─── Find Recommendations Button ─────────────────────
if st.button("Find Recommendations 🔍"):
    user_skills = st.session_state.get("user_skills", "").strip()

    if user_skills:
        try:
            jobs_df, courses_df = load_data()

            if option == "💼 Job Recommendations":
                st.subheader("🎯 Top 5 Recommended Jobs")
                recommended_jobs = recommend_jobs(user_skills, jobs_df)

                for i, (_, job) in enumerate(recommended_jobs.iterrows(), 1):
                    with st.expander(f"{i}. {job.get('title', 'Job Title')}"):
                        st.write(f"**Company:** {job.get('company_name', 'N/A')}")
                        st.write(f"**Location:** {job.get('location', 'N/A')}")
                        st.write(f"**Description:** {str(job.get('description', 'N/A'))[:300]}...")

                st.subheader("🤖 AI Career Insights")
                job_titles = ", ".join(
                    recommended_jobs["title"].tolist()
                    if "title" in recommended_jobs.columns else ["Various Jobs"]
                )
                insights = get_ai_insights(user_skills, job_titles)
                st.info(insights)

                st.subheader("🔍 Skill Gap Analysis")
                skill_gap = get_skill_gap(user_skills, job_titles)
                st.warning(skill_gap)

                st.subheader("🗺️ Career Roadmap")
                roadmap = get_career_roadmap(user_skills, job_titles)
                st.success(roadmap)

            elif option == "📚 Course Recommendations":
                st.subheader("📚 Top 5 Recommended Courses")
                recommended_courses = recommend_courses(user_skills, courses_df)

                for i, (_, course) in enumerate(recommended_courses.iterrows(), 1):
                    with st.expander(f"{i}. {course.get('Course Name', 'Course')}"):
                        st.write(f"**University:** {course.get('University', 'N/A')}")
                        st.write(f"**Difficulty:** {course.get('Difficulty Level', 'N/A')}")
                        st.write(f"**Rating:** {course.get('Course Rating', 'N/A')}")

                st.subheader("🤖 AI Course Insights")
                course_titles = ", ".join(
                    recommended_courses["Course Name"].tolist()
                    if "Course Name" in recommended_courses.columns else ["Various Courses"]
                )
                insights = get_ai_insights(user_skills, course_titles)
                st.info(insights)

        except Exception as e:
            st.error(f"Error: {str(e)}")
    else:
        st.warning("⚠️  First enter skills or upload resume!")