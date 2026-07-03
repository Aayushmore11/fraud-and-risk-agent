import json
import requests
import streamlit as st

with open("test_cases.json", "r") as f:
    TEST_CASES = json.load(f)

st.set_page_config(
    page_title="Negative List Screening Agent",
    page_icon="🛡️",
    layout="wide"
)

API_URL = "https://fraud-and-risk-agent-1.onrender.com/screen/negative-list"

st.title("🛡️ Negative List Screening Agent")
st.caption("Internal Blacklist + RBI Blacklist Screening")

# ---------------- SIDEBAR ---------------- #

with st.sidebar:

    st.header("Input")

    input_method = st.radio(
        "Input Method",
        [
            "Select Test Fixture",
            "Paste JSON",
            "Upload JSON"
        ]
    )

    json_text = ""

    if input_method == "Select Test Fixture":

        selected = st.selectbox(
            "Choose a test fixture",
            list(TEST_CASES.keys())
        )

        json_text = json.dumps(
            TEST_CASES[selected],
            indent=4
        )

        json_text = st.text_area(
            "JSON Preview",
            value=json_text,
            height=500
        )

    elif input_method == "Paste JSON":

        json_text = st.text_area(
            "Paste JSON",
            height=500
        )

    else:

        uploaded = st.file_uploader(
            "Paste JSON",
            "Upload JSON",
            type=["json"]
        )

        if uploaded:
            json_text = uploaded.read().decode()

            json_text = st.text_area(
                "Uploaded JSON",
                value=json_text,
                height=500
            )

    run = st.button(
        "🚀 Run Screening",
        use_container_width=True
    )

# ---------------- MAIN PANEL ---------------- #

if run:

    if not json_text.strip():
        st.warning("Please select, paste or upload a JSON file.")
        st.stop()

    try:
        payload = json.loads(json_text)

    except Exception as e:
        st.error("Invalid JSON")
        st.code(str(e))
        st.stop()

    try:
        response = requests.post(
            API_URL,
            json=payload,
            timeout=60
        )

        response.raise_for_status()

        result = response.json()

    except requests.exceptions.RequestException as e:
        st.error(f"Request failed: {e}")
        st.stop()

    except ValueError:
        st.error("Response is not valid JSON.")
        st.code(response.text)
        st.stop()

    st.success("Analysis Complete")

    c1, c2, c3 = st.columns(3)

    verdict = result["verdict"]

    if verdict == "hit":
        verdict = "🔴 HIT"
    elif verdict == "clear":
        verdict = "🟢 CLEAR"
    else:
        verdict = "🟡 REVIEW"

    c1.metric("Verdict", verdict)
    c2.metric("Risk Score", f"{result['risk_score']}/100")
    c3.metric("Matched Fields", len(result["matched_on"]))

    st.divider()

    if result["verdict"] == "hit":
        st.error("⚠ Applicant exists in negative list")

    elif result["verdict"] == "needs_review":
        st.warning("⚠ Manual Review Required")

    else:
        st.success("✅ Applicant Cleared")

    st.divider()

    st.subheader("Matched Fields")

    if result["matched_on"]:
        st.write(", ".join(result["matched_on"]))
    else:
        st.write("None")

    if result["matched_name_on_record"]:
        st.info(
            f"Matched Name: {result['matched_name_on_record']}"
        )

    if result["internal_hit"]:

        st.subheader("Internal Blacklist")

        st.json(result["internal_hit"])

    if result["external_hit"]:

        st.subheader("RBI Regulatory Hit")

        st.json(result["external_hit"])

    if result["notes"]:

        st.subheader("Notes")

        st.warning(result["notes"])

    st.subheader("REASONING")

    st.info(
        result.get(
            "reason",
            "No AI reasoning available."
        )
    )

    st.subheader("Recommended Action")

    st.success(
        result.get(
            "next_action",
            "No recommended action available."
        )
    )

    with st.expander("Raw API Response"):
        st.json(result)