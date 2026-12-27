# 📩 Email/SMS Spam Classifier

An NLP and Machine Learning-based application that detects whether a text message is **Spam** or **Not Spam**. The project uses text preprocessing, TF-IDF vectorization, and machine learning classification to identify potentially unwanted messages.

## 🚀 Project Overview

Spam messages are a common problem in digital communication. This project aims to automatically classify messages using Natural Language Processing (NLP) and machine learning techniques.

Users can enter a message into the Streamlit web application and receive an instant prediction.

## ✨ Key Features

- Text preprocessing using NLTK.
- Tokenization and stopword removal.
- Stemming using Porter Stemmer.
- Text feature extraction using TF-IDF.
- Machine learning classification using a Voting Classifier.
- Interactive web interface built with Streamlit.
- Real-time Spam / Not Spam prediction.

## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Data manipulation |
| NumPy | Numerical operations |
| NLTK | Natural Language Processing |
| Scikit-learn | Machine Learning |
| TF-IDF | Text feature extraction |
| Streamlit | Web application |
| Pickle | Model and vectorizer serialization |

## ⚙️ Project Workflow

1. Data Collection
2. Data Cleaning and Preprocessing
3. Exploratory Data Analysis (EDA)
4. Text Transformation
5. Tokenization
6. Stopword Removal
7. Stemming
8. TF-IDF Vectorization
9. Model Training and Evaluation
10. Model Saving
11. Streamlit Application Development
12. Spam Prediction

## 🧠 Machine Learning Approach

### TF-IDF Vectorization

TF-IDF (Term Frequency–Inverse Document Frequency) converts text messages into numerical feature vectors that machine learning algorithms can understand.

### Voting Classifier

The project uses a Voting Classifier to combine predictions from multiple machine learning algorithms and improve classification performance.

## 📂 Project Structure

```text
Email-spam-classifier/
│
├── app.py
├── sms-spam-detection.ipynb
├── model.pkl
├── vectorizer.pkl
├── requirements.txt
└── README.md
```

## 💻 Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/sunilsoam80/Email-spam-classifier.git
```

### 2. Navigate to the project directory

```bash
cd Email-spam-classifier
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Download required NLTK resources

```python
import nltk

nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('stopwords')
```

### 5. Run the Streamlit application

```bash
streamlit run app.py
```

## 📊 Model Prediction

The application accepts a text message and classifies it into one of two categories:

- **Spam:** The message is classified as unwanted or promotional.
- **Not Spam:** The message is classified as non-spam.

## 🎯 Learning Outcomes

Through this project, I gained practical experience in:

- Natural Language Processing.
- Text preprocessing and feature engineering.
- TF-IDF vectorization.
- Machine learning model training and evaluation.
- Ensemble learning using Voting Classifier.
- Model serialization using Pickle.
- Building interactive ML applications with Streamlit.

## 👨‍💻 Author

**Sunil Thakur**

B.Tech – Computer Science and Engineering (Data Science)

Interested in Artificial Intelligence, Machine Learning, Deep Learning, and Generative AI.

- GitHub: [sunilsoam80](https://github.com/sunilsoam80)
- LinkedIn: [Connect with me](https://www.linkedin.com/in/sunilthakur18/)

---

⭐ If you find this project useful, consider giving it a star!
