import streamlit as st
import boto3
import fitz  # PyMuPDF
import pandas as pd

# -------- AWS CONFIG --------
# Uses IAM role automatically if running on EC2
textract_client = boto3.client("textract", region_name="ap-south-1")


# -------- TEXTRACT: EXTRACT KEY-VALUE PAIRS --------
def extract_kv_from_image(image_bytes):
    response = textract_client.analyze_document(
        Document={"Bytes": image_bytes},
        FeatureTypes=["FORMS"],
    )

    blocks = response["Blocks"]

    key_map = {}
    value_map = {}
    block_map = {}

    # Build maps
    for block in blocks:
        block_map[block["Id"]] = block

        if block["BlockType"] == "KEY_VALUE_SET":
            if "KEY" in block["EntityTypes"]:
                key_map[block["Id"]] = block
            else:
                value_map[block["Id"]] = block

    # Helper to extract text
    def get_text(block):
        text = ""
        if "Relationships" in block:
            for rel in block["Relationships"]:
                if rel["Type"] == "CHILD":
                    for child_id in rel["Ids"]:
                        word = block_map[child_id]
                        if word["BlockType"] == "WORD":
                            text += word["Text"] + " "
                        elif word["BlockType"] == "SELECTION_ELEMENT":
                            if word["SelectionStatus"] == "SELECTED":
                                text += "✔ "
        return text.strip()

    kv_pairs = []

    for key_id, key_block in key_map.items():
        key_text = get_text(key_block)
        key_conf = round(key_block.get("Confidence", 0), 2)

        # Capture position for ordering
        bbox = key_block["Geometry"]["BoundingBox"]
        top = round(bbox["Top"], 4)
        left = round(bbox["Left"], 4)

        value_text = ""
        value_conf = 0

        if "Relationships" in key_block:
            for rel in key_block["Relationships"]:
                if rel["Type"] == "VALUE":
                    for value_id in rel["Ids"]:
                        value_block = value_map[value_id]
                        value_text = get_text(value_block)
                        value_conf = round(value_block.get("Confidence", 0), 2)

        kv_pairs.append(
            {
                "Key": key_text,
                "Value": value_text,
                "Key Confidence": key_conf,
                "Value Confidence": value_conf,
                "Top": top,
                "Left": left,
            }
        )

    # Sort by visual reading order
    kv_pairs = sorted(kv_pairs, key=lambda x: (x["Top"], x["Left"]))

    return kv_pairs


# -------- PDF PROCESSING --------
def extract_kv_from_pdf(pdf_bytes):
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    all_kv = []

    for i, page in enumerate(doc):
        pix = page.get_pixmap(matrix=fitz.Matrix(2, 2))
        img_bytes = pix.tobytes("png")

        page_kv = extract_kv_from_image(img_bytes)

        for item in page_kv:
            item["Page"] = i + 1
            all_kv.append(item)

    # Sort across pages
    all_kv = sorted(all_kv, key=lambda x: (x["Page"], x["Top"], x["Left"]))

    return all_kv


# -------- STREAMLIT UI --------
st.set_page_config(page_title="AWS Textract KV Extractor", layout="wide")

st.title("📄 AWS Textract Key–Value Extractor")

uploaded_file = st.file_uploader("Upload a PDF", type=["pdf"])

if uploaded_file:
    st.success("✅ File uploaded successfully")

    if st.button("Extract Key-Value Pairs"):
        with st.spinner("🔄 Processing document with AWS Textract..."):
            pdf_bytes = uploaded_file.read()
            kv_data = extract_kv_from_pdf(pdf_bytes)

        st.subheader("📌 Extracted Key-Value Pairs")

        if kv_data:
            df = pd.DataFrame(kv_data)

            # Display only relevant columns
            df_display = df[
                ["Page", "Key", "Value", "Key Confidence", "Value Confidence"]
            ]

            # Highlight confidence
            def highlight_conf(val):
                return "color: green" if val >= 80 else "color: red"

            st.dataframe(
                df_display.style.applymap(
                    highlight_conf,
                    subset=["Key Confidence", "Value Confidence"],
                ),
                use_container_width=True,
            )

        else:
            st.warning("⚠️ No key-value pairs found.")
