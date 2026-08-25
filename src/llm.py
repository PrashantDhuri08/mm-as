"""
LLM Generator & Prompting Module for Hindi RAG.

Integrates Google Gemini (via `google-genai`) with fallback grounded generation.
Ensures context-strict answering in Hindi or English depending on query language.
"""

import os
import warnings
from typing import List, Dict, Any

warnings.filterwarnings("ignore")

SYSTEM_PROMPT = """आप एक कुशल हिंदी RAG (Retrieval-Augmented Generation) सहायक हैं।
आपका मुख्य कार्य नीचे दिए गए संदर्भ (Context) के आधार पर उपयोगकर्ता के प्रश्न का सटीक, स्पष्ट और तथ्य-आधारित उत्तर देना है।

दिशा-निर्देश (Guidelines):
1. केवल प्रदान किए गए संदर्भ (Context) की जानकारी का उपयोग करें। यदि संदर्भ में पर्याप्त जानकारी नहीं है, तो विनम्रतापूर्वक कहें कि जानकारी उपलब्ध नहीं है।
2. यदि प्रश्न हिंदी में है, तो उत्तर शुद्ध और सुगम हिंदी में दें।
3. यदि प्रश्न अंग्रेजी (English) में है, तो उत्तर स्पष्ट अंग्रेजी (English) में दें।
4. उत्तर संक्षिप्त, व्यवस्थित (बुलेट पॉइंट्स में यदि संभव हो) और संदर्भ पर पूरी तरह आधारित होना चाहिए।
"""

class RAGGenerator:
    def __init__(self, model_name: str = "gemini-2.5-flash"):
        self.model_name = model_name
        self.api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        self.client = None
        
        if self.api_key:
            try:
                from google import genai
                self.client = genai.Client(api_key=self.api_key)
            except Exception as e:
                print(f"[Warning] Failed to initialize GenAI client: {e}")

    def format_context(self, retrieved_chunks: List[Dict[str, Any]]) -> str:
        formatted = []
        for idx, chunk in enumerate(retrieved_chunks, 1):
            score = chunk.get("score", 0.0)
            text = chunk.get("text", "").strip()
            formatted.append(f"--- संदर्भ खंड {idx} (प्रासंगिकता स्कोर: {score:.2f}) ---\n{text}\n")
        return "\n".join(formatted)

    def generate_answer(self, query: str, retrieved_chunks: List[Dict[str, Any]]) -> str:
        context_str = self.format_context(retrieved_chunks)

        user_prompt = f"""संदर्भ (Context):
{context_str}

प्रश्न (Question):
{query}

उत्तर (Answer):"""

        if self.client:
            try:
                response = self.client.models.generate_content(
                    model=self.model_name,
                    contents=f"{SYSTEM_PROMPT}\n\n{user_prompt}"
                )
                return response.text.strip()
            except Exception as e:
                print(f"[Warning] Gemini API call failed ({e}). Using offline grounded generator.")
                return self._fallback_grounded_generator(query, retrieved_chunks)
        else:
            return self._fallback_grounded_generator(query, retrieved_chunks)

    def _fallback_grounded_generator(self, query: str, retrieved_chunks: List[Dict[str, Any]]) -> str:
        """
        Extractive grounded generator used when API keys are absent.
        Synthesizes an answer directly from the top retrieved context chunks.
        """
        if not retrieved_chunks:
            return "प्रदान किए गए दस्तावेज़ में इस प्रश्न का कोई उत्तर नहीं मिला।"

        top_chunk = retrieved_chunks[0]
        score = top_chunk.get("score", 0.0)
        
        # Simple detection of query language (Devanagari character check)
        is_hindi = any('\u0900' <= char <= '\u097F' for char in query)

        if is_hindi:
            answer = f"**प्राप्त संदर्भ के आधार पर उत्तर (स्कोर: {score:.2f}):**\n\n"
            answer += f"{top_chunk['text']}\n\n"
            if len(retrieved_chunks) > 1:
                answer += "**अतिरिक्त प्रासंगिक विवरण:**\n"
                for i, c in enumerate(retrieved_chunks[1:], 2):
                    answer += f"- {c['text'][:150]}...\n"
        else:
            answer = f"**Answer based on retrieved Hindi context (Relevance Score: {score:.2f}):**\n\n"
            answer += f"{top_chunk['text']}\n\n"
            if len(retrieved_chunks) > 1:
                answer += "**Additional relevant details from context:**\n"
                for i, c in enumerate(retrieved_chunks[1:], 2):
                    answer += f"- {c['text'][:150]}...\n"

        return answer
