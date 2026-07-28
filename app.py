
import streamlit as st
import boto3
import fitz  # PyMuPDF
import io
from PIL import Image

# -------- AWS CONFIG --------
textract_client = boto3.client("textract", region_name="ap-south-1")


# -------- TEXTRACT: EXTRACT KEY-VALUE PAIRS --------
def extract_kv_from_image(image_bytes):
    response = textract_client.analyze_document(
        Document={'Bytes': image_bytes},
        FeatureTypes=["FORMS"]
    )

    blocks = response['Blocks']

    key_map = {}
    value_map = {}
    block_map = {}

    # Build block map
    for block in blocks:
        block_id = block['Id']
        block_map[block_id] = block

        if block['BlockType'] == "KEY_VALUE_SET":
            if "KEY" in block['EntityTypes']:
                key_map[block_id] = block
            else:
                value_map[block_id] = block

    # Helper to get text
    def get_text(block):
        text = ""
        if 'Relationships' in block:
            for rel in block['Relationships']:
                if rel['Type'] == 'CHILD':
                    for child_id in rel['Ids']:
                        word = block_map[child_id]
                        if word['BlockType'] == 'WORD':
                            text += word['Text'] + " "
                        if word['BlockType'] == 'SELECTION_ELEMENT':
                            if word['SelectionStatus'] == "SELECTED":
                                text += "✔ "
        return text.strip()

    # Extract key-value pairs
    kv_pairs = {}

    for key_id, key_block in key_map.items():
        key_text = get_text(key_block)

        value_text = ""

        if 'Relationships' in key_block:
            for rel in key_block['Relationships']:
                if rel['Type'] == 'VALUE':
                    for value_id in rel['Ids']:
                        value_block = value_map[value_id]
                        value_text = get_text(value_block)

        kv_pairs[key_text] = value_text

    return kv_pairs


# -------- PDF PROCESSING --------
def extract_kv_from_pdf(pdf_bytes):
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    all_kv = {}

    for i, page in enumerate(doc):
        pix = page.get_pixmap(matrix=fitz.Matrix(2, 2))
        img_bytes = pix.tobytes("png")

        page_kv = extract_kv_from_image(img_bytes)

        # Store page-wise keys
        for k, v in page_kv.items():
            all_kv[f"Page {i+1} - {k}"] = v

    return all_kv


# -------- STREAMLIT UI --------
st.set_page_config(page_title="AWS Textract Key-Value Extractor")

st.title("📄 Extract Key-Value Pairs from PDF (AWS Textract)")

uploaded_file = st.file_uploader("Upload a PDF", type=["pdf"])

if uploaded_file:
    st.success("✅ File uploaded successfully")

    if st.button("Extract Key-Value Pairs"):
        with st.spinner("🔄 Processing document with AWS Textract..."):
            pdf_bytes = uploaded_file.read()
            kv_data = extract_kv_from_pdf(pdf_bytes)

        st.subheader("📌 Extracted Key-Value Pairs")

        if kv_data:
            for key, value in kv_data.items():
                st.write(f"**{key}** : {value}")
        else:
            st.warning("No key-value pairs found.")

