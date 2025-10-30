import streamlit as st
import PyPDF2
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_ollama import OllamaLLM
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
import json
import os
from typing import List, Dict, Tuple
import re

# Configuration
MAX_PDF_SIZE_MB = 10
MODEL_NAME = "llama3.2"
TIMEOUT = 300


class LanguageDetector:
    """Détecte la langue du texte"""

    FRENCH_WORDS = {
        "le",
        "la",
        "les",
        "un",
        "une",
        "des",
        "et",
        "est",
        "dans",
        "pour",
        "que",
        "qui",
        "avec",
        "par",
        "sur",
        "ce",
        "cette",
        "ces",
        "être",
        "avoir",
        "mais",
        "ou",
        "donc",
        "car",
        "nous",
        "vous",
        "ils",
        "elles",
        "sont",
        "était",
        "ont",
        "été",
        "faire",
        "tout",
        "peut",
        "plus",
    }

    ENGLISH_WORDS = {
        "the",
        "be",
        "to",
        "of",
        "and",
        "a",
        "in",
        "that",
        "have",
        "i",
        "it",
        "for",
        "not",
        "on",
        "with",
        "he",
        "as",
        "you",
        "do",
        "at",
        "this",
        "but",
        "his",
        "by",
        "from",
        "they",
        "we",
        "say",
        "her",
        "she",
        "or",
        "an",
        "will",
        "my",
        "one",
        "all",
        "would",
        "there",
        "their",
        "what",
    }

    @staticmethod
    def detect_language(text: str) -> Tuple[str, float]:
        """Détecte la langue du texte."""
        words = re.findall(r"\b[a-zàâäéèêëïîôùûüÿæœç]+\b", text.lower())

        if len(words) < 50:
            return "en", 0.5

        french_count = sum(1 for w in words if w in LanguageDetector.FRENCH_WORDS)
        english_count = sum(1 for w in words if w in LanguageDetector.ENGLISH_WORDS)

        total_checked = french_count + english_count
        if total_checked == 0:
            return "en", 0.5

        french_ratio = french_count / total_checked
        return ("fr", french_ratio) if french_ratio > 0.6 else ("en", 1 - french_ratio)


class OllamaChecker:
    """Vérifie la disponibilité d'Ollama"""

    @staticmethod
    def check_ollama() -> tuple[bool, str]:
        """Vérifie si Ollama est accessible"""
        try:
            # LangChain va faire la vérification lors de l'initialisation
            llm = OllamaLLM(model=MODEL_NAME, timeout=5)
            # Test simple
            llm.invoke("test")
            return True, f"✅ Ollama actif - Modèle {MODEL_NAME} disponible"
        except Exception as e:
            if "connection" in str(e).lower():
                return False, "❌ Ollama n'est pas lancé. Exécute: `ollama serve`"
            return False, f"❌ Erreur: {str(e)}"


class PDFValidator:
    """Valide et extrait le texte du PDF"""

    @staticmethod
    def validate_pdf(file) -> tuple[bool, str, str]:
        """Valide le PDF et retourne (is_valid, message, text)"""
        file.seek(0, 2)
        size_mb = file.tell() / (1024 * 1024)
        file.seek(0)

        if size_mb > MAX_PDF_SIZE_MB:
            return (
                False,
                f"❌ PDF trop volumineux ({size_mb:.2f} MB). Maximum: {MAX_PDF_SIZE_MB} MB",
                "",
            )

        try:
            pdf_reader = PyPDF2.PdfReader(file)
            text = ""

            for page in pdf_reader.pages:
                text += page.extract_text() + "\n"

            text = text.strip()
            if len(text) < 100:
                return False, "❌ PDF invalide : pas assez de texte extractible", ""

            return (
                True,
                f"✅ PDF valide ({size_mb:.2f} MB, {len(pdf_reader.pages)} pages, {len(text)} caractères)",
                text,
            )

        except Exception as e:
            return False, f"❌ Erreur lors de la lecture du PDF : {str(e)}", ""


class RAGSystemLangChain:
    """Système RAG utilisant LangChain"""

    def __init__(self):
        # Embeddings avec HuggingFace
        self.embeddings = HuggingFaceEmbeddings(
            model_name="all-MiniLM-L6-v2", model_kwargs={"device": "cpu"}
        )

        # Text splitter pour découper intelligemment
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=50,
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

        # LLM Ollama
        self.llm = OllamaLLM(
            model=MODEL_NAME, temperature=0.3, timeout=TIMEOUT, num_predict=2048
        )

        self.vectorstore = None
        self.qa_chain = None

    def create_vector_store(self, text: str):
        """Crée le vector store avec LangChain"""
        # Nettoyer le texte
        text = self._clean_text(text)

        # Découper en chunks
        chunks = self.text_splitter.split_text(text)

        # Créer le vectorstore avec Chroma
        self.vectorstore = Chroma.from_texts(
            texts=chunks, embedding=self.embeddings, collection_name="pdf_content"
        )

        return len(chunks)

    def _clean_text(self, text: str) -> str:
        """Nettoie le texte pour exclure les références"""
        ref_patterns = [
            r"\nReferences\n.*",
            r"\n\[\d+\]\s+[A-Z].*?\..*?(?=\n\[\d+\]|\Z)",
        ]
        for pattern in ref_patterns:
            text = re.sub(pattern, "", text, flags=re.DOTALL | re.MULTILINE)
        return text

    def get_relevant_context(self, query: str, k: int = 5) -> str:
        """Récupère le contexte pertinent"""
        if not self.vectorstore:
            return ""

        # Recherche de similarité
        docs = self.vectorstore.similarity_search(query, k=k)

        # Filtrer et combiner
        filtered_docs = []
        seen_content = set()

        for doc in docs:
            content = doc.page_content
            if len(content.split()) < 50:
                continue

            doc_start = content[:100]
            if doc_start not in seen_content:
                filtered_docs.append(content)
                seen_content.add(doc_start)

        return "\n\n".join(filtered_docs)


class QCMGeneratorLangChain:
    """Génère des QCM avec LangChain"""

    @staticmethod
    def create_prompt_template(
        num_questions: int, language: str = "en"
    ) -> PromptTemplate:
        """Crée le template de prompt selon la langue"""

        if language == "fr":
            template = """Tu es un expert en création de QCM éducatifs.

À partir du contexte suivant, crée {num_questions} questions de QCM EN FRANÇAIS.

CONTEXTE:
{context}

RÈGLES STRICTES:
1. Questions sur les CONCEPTS CLÉS et informations importantes du contexte
2. Chaque question a EXACTEMENT 4 options distinctes (A, B, C, D)
3. UNE SEULE réponse correcte par question
4. TOUJOURS fournir une explication détaillée (minimum 1-2 phrases)
5. Base tes réponses UNIQUEMENT sur le contexte fourni

FORMAT JSON OBLIGATOIRE (réponds UNIQUEMENT avec le JSON, rien d'autre):
[
  {{
    "question": "Question claire sur un concept principal?",
    "options": {{"A": "option1", "B": "option2", "C": "option3", "D": "option4"}},
    "correct_answer": "A",
    "explanation": "Explication détaillée basée sur le contexte."
  }}
]

Génère exactement {num_questions} questions EN FRANÇAIS. Réponds UNIQUEMENT avec le tableau JSON, sans commentaire."""

        else:
            template = """You are an expert at creating educational multiple choice questions.

Based on the following context, create {num_questions} multiple choice questions IN ENGLISH.

CONTEXT:
{context}

STRICT RULES:
1. Focus on KEY CONCEPTS and important information from the context
2. Each question must have EXACTLY 4 distinct options (A, B, C, D)
3. Only ONE correct answer per question
4. ALWAYS provide a detailed explanation (minimum 1-2 sentences)
5. Base your answers ONLY on the provided context

REQUIRED JSON FORMAT (respond ONLY with JSON, nothing else):
[
  {{
    "question": "Clear question about main concept?",
    "options": {{"A": "option1", "B": "option2", "C": "option3", "D": "option4"}},
    "correct_answer": "A",
    "explanation": "Detailed explanation based on the context."
  }}
]

Generate exactly {num_questions} questions IN ENGLISH. Respond ONLY with the JSON array, no commentary."""

        return PromptTemplate(
            template=template, input_variables=["context", "num_questions"]
        )

    @staticmethod
    def clean_json_response(text: str) -> str:
        """Nettoie la réponse pour extraire le JSON"""
        text = text.replace("```json", "").replace("```", "").strip()

        start = text.find("[")
        end = text.rfind("]")

        if start != -1 and end != -1:
            return text[start : end + 1]

        if start != -1 and end == -1:
            last_complete = text.rfind("}")
            if last_complete != -1:
                return text[start : last_complete + 1] + "\n]"

        return text

    @staticmethod
    def generate_qcm_with_langchain(
        rag_system: RAGSystemLangChain, num_questions: int, language: str = "en"
    ) -> List[Dict]:
        """Génère les questions avec LangChain"""

        try:
            # Créer le prompt
            prompt_template = QCMGeneratorLangChain.create_prompt_template(
                num_questions, language
            )

            # Query pour récupérer le contexte
            query = (
                "Génère des questions sur tous les aspects du document"
                if language == "fr"
                else "Generate questions about all aspects of the document"
            )

            # Obtenir le contexte pertinent
            context = rag_system.get_relevant_context(query, k=5)

            if not context:
                st.error("❌ Impossible de récupérer le contexte du document")
                return []

            # Limiter la taille du contexte
            if len(context) > 2000:
                context = context[:2000]

            # Générer le prompt complet
            full_prompt = prompt_template.format(
                context=context, num_questions=num_questions
            )

            # Afficher progression
            progress_placeholder = st.empty()
            lang_display = "français" if language == "fr" else "anglais"
            progress_placeholder.info(
                f"⏳ Génération en {lang_display}... (timeout: {TIMEOUT}s)"
            )

            # Invoquer le LLM
            response = rag_system.llm.invoke(full_prompt)

            progress_placeholder.empty()

            # Debug
            with st.expander("🔍 Debug - Réponse LLM"):
                st.code(response[:1000], language="text")

            # Nettoyer et parser le JSON
            cleaned_json = QCMGeneratorLangChain.clean_json_response(response)

            with st.expander("🧹 JSON nettoyé"):
                st.code(cleaned_json[:500], language="json")

            qcm_data = json.loads(cleaned_json)

            if not isinstance(qcm_data, list):
                st.error("❌ La réponse n'est pas un tableau JSON")
                return []

            # Validation
            valid_questions = []
            for idx, q in enumerate(qcm_data[:num_questions]):
                if not all(k in q for k in ["question", "options", "correct_answer"]):
                    st.warning(f"⚠️ Question {idx+1} : champs manquants, ignorée")
                    continue

                if "explanation" not in q or not q["explanation"].strip():
                    q["explanation"] = "Réponse basée sur le contenu du document."

                if not isinstance(q["options"], dict) or len(q["options"]) < 4:
                    st.warning(f"⚠️ Question {idx+1} : options invalides, ignorée")
                    continue

                if q["correct_answer"] not in q["options"]:
                    st.warning(
                        f"⚠️ Question {idx+1} : réponse correcte invalide, ignorée"
                    )
                    continue

                valid_questions.append(q)

            if len(valid_questions) == 0:
                st.error("❌ Aucune question valide générée")
            elif len(valid_questions) < num_questions:
                st.warning(
                    f"⚠️ Seulement {len(valid_questions)}/{num_questions} questions valides"
                )

            return valid_questions

        except json.JSONDecodeError as e:
            st.error(f"❌ Erreur de parsing JSON : {e}")
            return []

        except Exception as e:
            st.error(f"❌ Erreur: {str(e)}")
            import traceback

            with st.expander("🐛 Stack trace complète"):
                st.code(traceback.format_exc(), language="text")
            return []


def main():
    st.set_page_config(
        page_title="Générateur QCM - LangChain", page_icon="📝", layout="centered"
    )

    # Style CSS
    st.markdown(
        """
        <style>
        .stApp {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        }
        .main .block-container {
            background-color: white;
            padding: 2rem;
            border-radius: 20px;
            box-shadow: 0 10px 40px rgba(0,0,0,0.1);
        }
        h1 {
            color: #667eea !important;
            text-align: center;
            font-weight: 700;
        }
        .stButton > button {
            border-radius: 10px;
            font-weight: 600;
            transition: all 0.3s ease;
        }
        .stButton > button[kind="primary"] {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            border: none;
        }
        .stButton > button:hover {
            transform: translateY(-2px);
            box-shadow: 0 5px 15px rgba(102, 126, 234, 0.4);
        }
        </style>
    """,
        unsafe_allow_html=True,
    )

    # Header
    st.title("📝 Générateur de QCM")
    st.markdown("*Avec LangChain + RAG + Ollama*")

    # Vérification Ollama
    is_ok, message = OllamaChecker.check_ollama()
    if is_ok:
        st.success(message)
    else:
        st.warning(message)

    # Upload PDF
    st.header("1️⃣ Upload du PDF")
    uploaded_file = st.file_uploader("Choisis ton document PDF", type=["pdf"])

    if uploaded_file:
        with st.spinner("🔍 Validation du PDF..."):
            is_valid, message, text = PDFValidator.validate_pdf(uploaded_file)

        st.markdown(message)

        if is_valid:
            st.session_state["pdf_text"] = text

            # Détection de langue
            lang, confidence = LanguageDetector.detect_language(text)
            st.session_state["detected_language"] = lang
            lang_display = "🇫🇷 Français" if lang == "fr" else "🇬🇧 Anglais"
            st.info(f"📖 Langue détectée: {lang_display} (confiance: {confidence:.0%})")

            # Configuration
            st.header("2️⃣ Configuration du QCM")
            col1, col2 = st.columns(2)

            with col1:
                num_questions = st.slider(
                    "Nombre de questions", min_value=1, max_value=7, value=4
                )

            with col2:
                st.metric("Caractères", len(text))
                st.metric("Timeout", f"{TIMEOUT}s")

            # Génération
            if st.button("🚀 Générer le QCM", type="primary"):
                with st.spinner("⚙️ Initialisation RAG avec LangChain..."):
                    rag = RAGSystemLangChain()
                    num_chunks = rag.create_vector_store(text)
                    st.success(f"✅ {num_chunks} segments créés")

                with st.spinner("🧠 Génération des questions..."):
                    qcm_data = QCMGeneratorLangChain.generate_qcm_with_langchain(
                        rag, num_questions, language=lang
                    )

                    if qcm_data:
                        st.session_state["qcm_data"] = qcm_data
                        st.balloons()
                        st.success(f"✅ {len(qcm_data)} questions générées !")

            # Affichage
            if "qcm_data" in st.session_state and st.session_state["qcm_data"]:
                st.header("3️⃣ Questions Générées")

                qcm_data = st.session_state["qcm_data"]

                for idx, question in enumerate(qcm_data, 1):
                    with st.expander(f"❓ Question {idx}", expanded=True):
                        st.markdown(f"**{question['question']}**")

                        for key, value in question["options"].items():
                            icon = "✅" if key == question["correct_answer"] else "⭕"
                            st.markdown(f"{icon} **{key}.** {value}")

                        st.info(f"💡 {question['explanation']}")

                # Export
                st.header("4️⃣ Export")
                col1, col2 = st.columns(2)

                with col1:
                    json_data = json.dumps(qcm_data, ensure_ascii=False, indent=2)
                    st.download_button(
                        "📥 Télécharger JSON",
                        data=json_data,
                        file_name="qcm_generated.json",
                        mime="application/json",
                    )

                with col2:
                    text_export = ""
                    for idx, q in enumerate(qcm_data, 1):
                        text_export += f"Question {idx}: {q['question']}\n"
                        for k, v in q["options"].items():
                            text_export += f"  {k}. {v}\n"
                        text_export += f"Réponse: {q['correct_answer']}\n"
                        text_export += f"Explication: {q['explanation']}\n\n"

                    st.download_button(
                        "📥 Télécharger TXT",
                        data=text_export,
                        file_name="qcm_generated.txt",
                        mime="text/plain",
                    )


if __name__ == "__main__":
    main()
