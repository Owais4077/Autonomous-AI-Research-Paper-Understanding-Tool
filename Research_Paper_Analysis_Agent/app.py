import streamlit as st
import os
import tempfile
import json
from dotenv import load_dotenv

# LangChain Imports
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate

# Load environment variables
load_dotenv()

# --- Configuration ---
st.set_page_config(page_title="Research Paper Analyzer", layout="wide")

# --- Custom CSS for Styling ---
st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        color: #4A90E2;
        text-align: center;
        margin-bottom: 2rem;
    }
    .section-header {
        font-size: 1.5rem;
        font-weight: bold;
        color: #2C3E50;
        margin-top: 1.5rem;
        margin-bottom: 0.5rem;
        border-bottom: 2px solid #4A90E2;
        padding-bottom: 0.2rem;
    }
    .json-box {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 5px;
        font-family: monospace;
    }
    </style>
""", unsafe_allow_html=True)

# --- Sidebar ---
with st.sidebar:
    st.image("https://upload.wikimedia.org/wikipedia/commons/thumb/8/8a/Google_Gemini_logo.svg/2560px-Google_Gemini_logo.svg.png", width=200)
    st.title("Settings")
    
    api_key = st.text_input("Google API Key", type="password")
    if not api_key:
        if os.getenv("GOOGLE_API_KEY"):
            api_key = os.getenv("GOOGLE_API_KEY")
            st.success("API Key loaded from environment")
        else:
            st.warning("Please enter your Google API Key")
    
    analysis_mode = st.selectbox("Analysis Mode", ["Standard Analysis", "Peer Reviewer"])
    
    st.markdown("---")
    st.markdown("### About")
    st.info("This agent uses RAG (Retrieval-Augmented Generation) to deeply analyze research papers.")

# --- Main Content ---
st.markdown('<div class="main-header">Autonomous Research Paper Analysis Agent</div>', unsafe_allow_html=True)

# --- Prompts ---
MASTER_PROMPT_TEMPLATE = """
You are an Autonomous Research Paper Analysis Agent.

You will be provided with:
1) Extracted text chunks from a research paper (via PDF loader)
2) Metadata such as paper title (if available)

Your task is to deeply analyze the research paper and generate a structured academic-level summary.

INSTRUCTIONS:
- Base your answers strictly on the provided document context.
- If information is missing, clearly state "Not explicitly mentioned in the paper".
- Be concise, technical, and accurate.
- Do NOT hallucinate datasets, results, or claims.
- Use bullet points where appropriate.

ANALYSIS TASKS:

1. PAPER OVERVIEW
   - Title (if available)
   - Research domain
   - Problem statement
   - Motivation

2. KEY CONTRIBUTIONS
   - List the main novel contributions
   - Highlight methodological innovations
   - Explain why these contributions are significant

3. DATASETS USED
   - Dataset name(s)
   - Dataset type (public/private/synthetic)
   - Size (if mentioned)
   - Preprocessing steps
   - Train/validation/test split (if available)

4. METHODOLOGY SUMMARY
   - Models/algorithms used
   - Architecture overview
   - Training strategy
   - Evaluation metrics

5. RESULTS & FINDINGS
   - Key quantitative results
   - Performance comparison with baselines
   - Important qualitative insights

6. WEAKNESSES & LIMITATIONS
   - Experimental limitations
   - Dataset bias or size issues
   - Methodological gaps
   - Scalability or deployment concerns

7. FUTURE WORK IDEAS
   - Explicit future work mentioned by authors
   - Implicit improvements that can be explored
   - Potential extensions or research directions

8. PRACTICAL & RESEARCH IMPACT
   - Real-world applications
   - Academic impact
   - Industry relevance

OUTPUT FORMAT:
Return the response in the following VALID JSON structure only. Do not wrap in markdown code blocks:

{{
  "overview": {{
     "title": "...",
     "domain": "...",
     "problem_statement": "...",
     "motivation": "..."
  }},
  "key_contributions": ["...", "..."],
  "datasets": [
    {{
      "name": "...",
      "type": "...",
      "size": "...",
      "preprocessing": "...",
      "splits": "..."
    }}
  ],
  "methodology": {{
     "models": "...",
     "architecture": "...",
     "training": "...",
     "metrics": "..."
  }},
  "results": {{
     "quantitative": ["...", "..."],
     "qualitative": ["...", "..."],
     "comparison": "..."
  }},
  "weaknesses": ["...", "..."],
  "future_work": ["...", "..."],
  "impact": {{
     "real_world": "...",
     "academic": "...",
     "industry": "..."
  }}
}}

CONTEXT:
{context}

QUESTION:
{input}
"""

REVIEWER_PROMPT_TEMPLATE = """
Act as a peer reviewer for a top-tier conference (NeurIPS / ICML).
Critically analyze the paper provided in the context.

Evaluate the following:
1. Strengths
2. Weaknesses
3. Novelty (Is this a significant contribution?)
4. Soundness (Are the claims supported by evidence?)
5. Clarity (Is the paper well-written?)
6. Future Scope

Return the response in a structured JSON format suitable for a review report.

CONTEXT:
{context}

QUESTION:
{input}
"""

# --- Logic ---

uploaded_file = st.file_uploader("Upload a Research Paper (PDF)", type=["pdf"])

if uploaded_file and api_key:
    st.divider()
    with st.spinner("Processing PDF..."):
        try:
            # 1. Save uploaded file to temp
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
                tmp_file.write(uploaded_file.getvalue())
                tmp_file_path = tmp_file.name

            # 2. Load PDF
            loader = PyPDFLoader(tmp_file_path)
            documents = loader.load()
            
            # 3. Split Text
            text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
            texts = text_splitter.split_documents(documents)
            
            # 4. Create Vector Store (Embeddings)
            embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001", google_api_key=api_key)
            db = FAISS.from_documents(texts, embeddings)
            retriever = db.as_retriever(search_kwargs={"k": 5}) # Get top 5 context chunks

            # 5. Setup LLM Chain
            llm = ChatGoogleGenerativeAI(model="gemini-1.5-flash", temperature=0.2, google_api_key=api_key)
            
            if analysis_mode == "Standard Analysis":
                prompt = PromptTemplate(template=MASTER_PROMPT_TEMPLATE, input_variables=["context", "input"])
            else:
                prompt = PromptTemplate(template=REVIEWER_PROMPT_TEMPLATE, input_variables=["context", "input"])

            # 6. Run Analysis
            st.info("Analyzing content... This may take a moment.")
            docs = retriever.invoke("Analyze the uploaded research paper and generate the structured report.")
            context = "\n\n".join([doc.page_content for doc in docs])
            formatted_prompt = prompt.format(context=context, input="Analyze the uploaded research paper and generate the structured report.")
            response = llm.invoke(formatted_prompt)
            
            # 7. Parse and Display Results
            try:
                # Attempt to parse JSON
                # Remove potential markdown wrapping
                clean_response = response.strip().replace("```json", "").replace("```", "")
                data = json.loads(clean_response)
                
                if analysis_mode == "Standard Analysis":
                    # Display structured output
                    st.markdown('<div class="section-header">1. Paper Overview</div>', unsafe_allow_html=True)
                    ov = data.get("overview", {})
                    st.write(f"**Title:** {ov.get('title', 'N/A')}")
                    st.write(f"**Domain:** {ov.get('domain', 'N/A')}")
                    st.write(f"**Problem:** {ov.get('problem_statement', 'N/A')}")
                    st.write(f"**Motivation:** {ov.get('motivation', 'N/A')}")

                    st.markdown('<div class="section-header">2. Key Contributions</div>', unsafe_allow_html=True)
                    for item in data.get("key_contributions", []):
                        st.write(f"- {item}")

                    st.markdown('<div class="section-header">3. Datasets</div>', unsafe_allow_html=True)
                    for ds in data.get("datasets", []):
                        st.json(ds)

                    st.markdown('<div class="section-header">4. Methodology</div>', unsafe_allow_html=True)
                    st.json(data.get("methodology", {}))

                    st.markdown('<div class="section-header">5. Results & Findings</div>', unsafe_allow_html=True)
                    st.json(data.get("results", {}))

                    st.markdown('<div class="section-header">6. Weaknesses</div>', unsafe_allow_html=True)
                    for w in data.get("weaknesses", []):
                        st.write(f"- {w}")

                    st.markdown('<div class="section-header">7. Future Work</div>', unsafe_allow_html=True)
                    for fw in data.get("future_work", []):
                        st.write(f"- {fw}")
                    
                    st.markdown('<div class="section-header">8. Impact</div>', unsafe_allow_html=True)
                    st.json(data.get("impact", {}))

                else:
                    # Reviewer Mode (Just dump the JSON or structure it simply if unknown schema)
                    st.json(data)

            except json.JSONDecodeError:
                st.warning("Could not parse structured JSON. Showing raw output instead.")
                st.write(response)

            # Cleanup
            os.remove(tmp_file_path)

        except Exception as e:
            st.error(f"An error occurred: {str(e)}")

elif uploaded_file and not api_key:
    st.warning("Please provide an API Key to proceed.")

else:
    st.info("Upload a PDF to begin.")
