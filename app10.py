#Updated propmpt for picking the checked values from the checkboxes

import streamlit as st
import boto3
import fitz  # PyMuPDF
import pandas as pd
import json
import re

import logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)


# -------- AWS CLIENTS --------
textract = boto3.client("textract", region_name="ap-south-1")

bedrock = boto3.client(
    service_name="bedrock-runtime",
    region_name="us-east-1"   # Nova supported
)


# -------- TEXT EXTRACTION (HYBRID OCR) --------
def extract_text_from_pdf(pdf_bytes):
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    full_text = ""

    for page in doc:
        page_text = page.get_text().strip()

        if page_text:
            full_text += page_text + "\n"
        else:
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



def extract_kv_with_genai(text):
    prompt = f"""
You are extracting structured data from a form.

IMPORTANT BEHAVIOR:
- This is a form with multiple options for each field.
- ONLY extract the SELECTED / CHECKED values.
- DO NOT return all options.
- DO NOT pick the first item blindly.

HOW TO IDENTIFY SELECTED VALUES:
- Look for indicators like:
  ✔ check marks
  Yes / No markers
  Words like "Selected", "Chosen"
- If multiple values are selected → return all of them
- If nothing is selected → leave value empty

CRITICAL:
- Ignore list-type options
- Extract only TRUE responses / marked answers
- Preserve original document language exactly

OUTPUT FORMAT:
[
  {{
    "Key": "...",
    "Value": "..."
  }}
]

SPECIAL NOTE:
- At the bottom of the document there may be a **summary section** that contains actual selected values → prefer those over earlier sections.

DOCUMENT:
{text[:15000]}
"""

    logging.info("=== Bedrock Request Start ===")
    logging.info(f"Input text length: {len(text)}")

    body = {
        "messages": [
            {
                "role": "user",
                "content": [
                    {"text": prompt}
                ]
            }
        ],
        "inferenceConfig": {
            "max_new_tokens": 1000,
            "temperature": 0.0
        }
    }

    logging.info(f"Request payload: {json.dumps(body)[:500]}")

    response = bedrock.invoke_model(
        modelId="amazon.nova-lite-v1:0",
        body=json.dumps(body)
    )

    response_body = json.loads(response["body"].read())

    logging.info("Raw response received")
    logging.info(f"Response: {json.dumps(response_body)[:500]}")

    output_text = response_body["output"]["message"]["content"][0]["text"]

    logging.info(f"Model output snippet: {output_text[:300]}")
    logging.info("=== Bedrock Request End ===")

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

        # ✅ Replace text preview with PDF preview (better UX)
        st.subheader("📄 PDF Preview")
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")

        for i, page in enumerate(doc):
            pix = page.get_pixmap(matrix=fitz.Matrix(1.5, 1.5))
            img_bytes = pix.tobytes("png")
            st.image(img_bytes, caption=f"Page {i+1}", use_container_width=True)

        with st.spinner("🤖 Extracting Key-Value pairs using GenAI..."):
            kv_data = extract_kv_with_genai(text)

        st.subheader("📌 Extracted Key-Value Pairs")

        if kv_data and isinstance(kv_data, list):
            df = pd.DataFrame(kv_data)
            st.dataframe(df, use_container_width=True)
        else:
            st.warning("⚠️ No structured data returned or JSON parsing failed.")

