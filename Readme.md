# 💼 AI Job Recommendation System

An intelligent career guidance platform that recommends jobs and courses based on your skills — powered by **Groq (LLaMA 3.3)** and **Streamlit**.

---

## ✨ Features

- 📄 **Resume Upload** — Upload your PDF resume and skills are auto-extracted using AI
- ✍️ **Manual Skill Entry** — Type your skills directly for instant recommendations
- 🎯 **Job Recommendations** — Top 5 matching jobs using TF-IDF & Cosine Similarity
- 📚 **Course Recommendations** — Top 5 Coursera courses matched to your skills
- 🤖 **AI Career Insights** — Personalized career advice from LLaMA 3.3
- 🔍 **Skill Gap Analysis** — Know exactly what skills you are missing
- 🗺️ **3-Month Career Roadmap** — Step-by-step learning plan to land your dream job

---

## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| Streamlit | Web UI |
| Groq (LLaMA 3.3 70B) | AI insights & skill extraction |
| scikit-learn | TF-IDF & Cosine Similarity |
| PyPDF2 | Resume PDF parsing |
| Pandas | Data handling |

---

## 📁 Project Structure

```
ai-job-recommender/
│
├── app.py                  # Main Streamlit application
├── requirements.txt        # Python dependencies
├── .env                    # API keys (never upload this!)
├── .gitignore
│
└── datasets/
    ├── postings.csv        # Job listings dataset
    └── coursera.csv        # Coursera courses dataset
```

---

## ⚙️ Setup & Installation

### 1. Clone the Repository
```bash
git clone https://github.com/your-username/ai-job-recommender.git
cd ai-job-recommender
```

### 2. Create a Virtual Environment
```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Mac/Linux
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Create a `.env` File
```
GROQ_API_KEY=your_groq_api_key_here
```

> 🔑 Get your free API key at: [console.groq.com](https://console.groq.com)

### 5. Run the App
```bash
streamlit run app.py
```

---

## 📦 requirements.txt

```
streamlit
pandas
scikit-learn
groq
python-dotenv
PyPDF2
```

---

## 🚀 How to Use

1. Open the app at `localhost:8501`
2. Choose between **Job** or **Course** recommendations
3. Either **enter your skills manually** or **upload your PDF resume**
4. Click **"Find Recommendations"**
5. View your results, AI insights, skill gap analysis, and career roadmap!

---

## ⚠️ Important Notes

- Never upload your `.env` file to GitHub — it contains your secret API key
- Add the `datasets/` folder to `.gitignore` as the files are large
- Groq free tier has daily API usage limits

---

## Datasets

This project uses publicly available datasets for training and recommendation:

- Coursera dataset: contains course information and skills mapping  
- Job postings dataset: used for job-role matching and recommendations  

Note: The datasets are not included in this repository due to large file size.  
You may use similar datasets or contact the author for access.

---

## 🤝 Contributing

Pull requests are welcome! Feel free to open an issue to suggest a new feature or report a bug.

---

## 📄 License

MIT License — Free to use and modify.