import streamlit as st
import boto3
import fitz  # PyMuPDF
import pandas as pd
import json
import re

# -------- AWS BEDROCK CLIENT --------
bedrock = boto3.client(
    service_name="bedrock-runtime",
    region_name="ap-south-1"
)


# -------- TEXT EXTRACTION (PyMuPDF) --------
def extract_text_from_pdf(pdf_bytes):
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    full_text = ""

    for page in doc:
        full_text += page.get_text() + "\n"

    return full_text


# -------- CLEAN JSON RESPONSE --------
def clean_json_output(text):
    try:
        # Remove markdown-style code blocks if present
        text = re.sub(r"```json|```", "", text).strip()
        return json.loads(text)
    except:
        return []


# -------- GENAI KV EXTRACTION --------
def extract_kv_with_genai(text):
    prompt = f"""
    Extract key-value pairs from the following document.

    Instructions:
    - Return ONLY valid JSON
    - Structure:
      [
        {{
          "Key": "...",
          "Value": "..."
        }}
      ]
    - Maintain document order
    - Do not add explanatory text
    - If no value exists, leave empty

    Document:
    {text[:12000]}
    """

    body = {
        "anthropic_version": "bedrock-2023-05-31",
        "max_tokens": 1500,
        "temperature": 0,
        "messages": [
            {
                "role": "user",
                "content": prompt
            }
        ]
    }

    response = bedrock.invoke_model(
        modelId="anthropic.claude-3-sonnet-20240229-v1:0",
        body=json.dumps(body)
    )

    response_body = json.loads(response["body"].read())
    output_text = response_body["content"][0]["text"]

    return clean_json_output(output_text)


# -------- STREAMLIT UI --------
st.set_page_config(page_title="GenAI KV Extractor", layout="wide")

st.title("🤖 GenAI Document Key–Value Extractor (AWS Bedrock)")

uploaded_file = st.file_uploader("Upload a PDF", type=["pdf"])

if uploaded_file:
    st.success("✅ File uploaded successfully")

    if st.button("Extract using GenAI"):
        with st.spinner("🔄 Extracting text from PDF..."):
            pdf_bytes = uploaded_file.read()
            text = extract_text_from_pdf(pdf_bytes)

        st.subheader("📄 Extracted Text Preview")
        st.text_area("Document Text", text[:2000], height=200)

        with st.spinner("🤖 Extracting Key-Value pairs using GenAI..."):
            kv_data = extract_kv_with_genai(text)

        st.subheader("📌 Extracted Key-Value Pairs")

        if kv_data and isinstance(kv_data, list):
            df = pd.DataFrame(kv_data)
            st.dataframe(df, use_container_width=True)
        else:
            st.warning("⚠️ No structured data returned or JSON parsing failed.")
