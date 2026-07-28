import streamlit as st
import boto3
import fitz  # PyMuPDF
import pandas as pd
import json
import re

# -------- AWS CLIENTS --------
textract = boto3.client("textract", region_name="ap-south-1")

bedrock = boto3.client(
    service_name="bedrock-runtime",
    region_name="us-east-1"   # ⚠️ Claude supported region
)


# -------- OCR USING TEXTRACT --------
def extract_text_with_textract(pdf_bytes):
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    full_text = ""

    for page in doc:
        pix = page.get_pixmap(matrix=fitz.Matrix(2, 2))
        img_bytes = pix.tobytes("png")

        response = textract.detect_document_text(
            Document={'Bytes': img_bytes}
        )

        for block in response['Blocks']:
            if block['BlockType'] == 'LINE':
                full_text += block['Text'] + "\n"

    return full_text


# -------- TEXT EXTRACTION (HYBRID) --------
def extract_text_from_pdf(pdf_bytes):
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    full_text = ""

    for page in doc:
        page_text = page.get_text().strip()

        if page_text:
            # ✅ Text PDF
            full_text += page_text + "\n"
        else:
            # ✅ Scanned PDF → OCR fallback
            pix = page.get_pixmap(matrix=fitz.Matrix(2, 2))
            img_bytes = pix.tobytes("png")

            response = textract.detect_document_text(
                Document={'Bytes': img_bytes}
            )

            for block in response['Blocks']:
                if block['BlockType'] == 'LINE':
                    full_text += block['Text'] + "\n"

    return full_text


# -------- CLEAN JSON RESPONSE --------
def clean_json_output(text):
    try:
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
- Do not add explanations
- Keep values accurate (no guessing)

Document:
{text[:12000]}
"""

    body = {
        "anthropic_version": "bedrock-2023-05-31",
        "max_tokens": 1500,
        "temperature": 0,
        "messages": [
            {"role": "user", "content": prompt}
        ]
    }

    response = bedrock.invoke_model(
        modelId = "amazon.nova-lite-v1:0",
        body=json.dumps(body)
    )

    response_body = json.loads(response["body"].read())
    output_text = response_body["content"][0]["text"]

    return clean_json_output(output_text)


# -------- STREAMLIT UI --------
st.set_page_config(page_title="GenAI KV Extractor (Scanned PDFs)", layout="wide")

st.title("🤖 GenAI Key–Value Extractor (Scanned + Text PDFs)")

uploaded_file = st.file_uploader("Upload a PDF", type=["pdf"])

if uploaded_file:
    st.success("✅ File uploaded successfully")

    if st.button("Extract using GenAI"):
        with st.spinner("🔄 Extracting text (OCR if needed)..."):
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
